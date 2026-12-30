<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 42 de 542 · reading edition, part 42 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 52.058 a 53.409 do um.py; bytes [2997249, 3067776) da fonte (o original exato desta faixa: `curl -L -r 2997249-3067775 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0041.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0043.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0042.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 52058      (7/48)*B≤ell*B-(9/4)*B2-
 52059        eta*((2*ell*B/eta)^2/12-s^2/6) := by
 52060    have hell : 0≤ell := by linarith
 52061    have hEB : 0≤eta*B := mul_nonneg heta.le hB
 52062    have hellsq : ell^2≤ell := by
 52063      nlinarith [mul_nonneg hell (sub_nonneg.mpr hell_upper)]
 52064    have hBB : B^2≤eta*B := by
 52065      nlinarith [mul_nonneg hB (sub_nonneg.mpr hBeta)]
 52066    have hterm : ell^2*B^2≤ell*(eta*B) :=
 52067      (mul_le_mul_of_nonneg_left hBB (sq_nonneg ell)).trans
 52068        (mul_le_mul_of_nonneg_right hellsq hEB)
 52069    have hB2scaled := mul_le_mul_of_nonneg_left hB2 heta.le
 52070    have hellscaled := mul_le_mul_of_nonneg_right hell_lower hEB
 52071    have hsnonnegative := mul_nonneg (sq_nonneg eta) (sq_nonneg s)
 52072    have hproduct :
 52073        eta*(ell*B-(9/4)*B2-eta*((2*ell*B/eta)^2/12-s^2/6))=
 52074          eta*ell*B-(9/4)*eta*B2-ell^2*B^2/3+eta^2*s^2/6 := by
 52075      field_simp [ne_of_gt heta]
 52076      ring
 52077    apply (mul_le_mul_iff_right₀ heta).mp
 52078    rw [hproduct]
 52079    nlinarith
 52080  
 52081  theorem quartic_matching_coefficient_lower_bound (b : SummableAmplitude)
 52082      (eta s : ℝ) (heta : 0<eta) (hsmall : amplitudeMass b≤eta) :
 52083      (7/48)*amplitudeMass b≤quarticMatchingCoefficient b eta s := by
 52084    obtain ⟨hlower,hupper⟩ := quartic_log_two_bounds
 52085    exact quartic_coefficient_lower_bound_algebra
 52086      (Real.log 2) (amplitudeMass b) (amplitudeSquareMass b) eta s
 52087      hlower hupper (amplitude_mass_nonnegative b) hsmall
 52088      (amplitude_square_mass_le_mass_twelfth b) heta
 52089  
 52090  theorem quartic_matching_coefficient_positive (b : SummableAmplitude)
 52091      (eta s : ℝ) (heta : 0<eta) (hB : 0<amplitudeMass b)
 52092      (hsmall : amplitudeMass b≤eta) :
 52093      0<quarticMatchingCoefficient b eta s := by
 52094    have h := quartic_matching_coefficient_lower_bound b eta s heta hsmall
 52095    linarith
 52096  
 52097  /-- This excludes an additional quartic matching in the fixed clock; it does not
 52098      contradict the earlier second-order relation. -/
 52099  theorem quartic_state_area_small_amplitude_no_go (b : SummableAmplitude)
 52100      (eta s : ℝ) (heta : 0<eta) (hB : 0<amplitudeMass b)
 52101      (hsmall : amplitudeMass b≤eta) (hs : |s|<quarticMatchedRicci b eta/2) :
 52102      ¬Tendsto (fun t : ℝ => quarticStateAreaDefect b eta s t/t^4)
 52103        (𝓝[≠] 0) (𝓝 0) := by
 52104    intro hz
 52105    have he : quarticMatchingCoefficient b eta s=0 :=
 52106      tendsto_nhds_unique
 52107        (quartic_state_area_defect_limit b eta s (ne_of_gt heta) hs) hz
 52108    have hp := quartic_matching_coefficient_positive b eta s heta hB hsmall
 52109    linarith
 52110  
 52111  theorem quartic_matching_square_criterion (C eta r s : ℝ) (heta : eta≠0) :
 52112      C=eta*(r^2/12-s^2/6) ↔ s^2=r^2/2-6*C/eta := by
 52113    constructor
 52114    · intro hm
 52115      rw [hm]
 52116      field_simp [heta]; ring
 52117    · intro he
 52118      rw [he]
 52119      field_simp [heta]; ring
 52120  
 52121  theorem quartic_optical_coefficient_admissible_bounds (eta r s : ℝ)
 52122      (heta : 0<eta) (hs : |s|<r/2) :
 52123      eta*r^2/24<eta*(r^2/12-s^2/6) ∧
 52124        eta*(r^2/12-s^2/6)≤eta*r^2/12 := by
 52125    have hr : 0<r/2 := lt_of_le_of_lt (abs_nonneg s) hs
 52126    have hplus : 0<r/2+|s| := add_pos_of_pos_of_nonneg hr (abs_nonneg s)
 52127    have hproduct := mul_pos (sub_pos.mpr hs) hplus
 52128    have hsquare : s^2<r^2/4 := by nlinarith [sq_abs s]
 52129    have hscaled := mul_lt_mul_of_pos_left hsquare heta
 52130    have hnonnegative := mul_nonneg heta.le (sq_nonneg s)
 52131    constructor <;> nlinarith
 52132  
 52133  #print axioms quarticMatchedRicci
 52134  #print axioms entropyQuarticCoefficient
 52135  #print axioms quarticMatchingCoefficient
 52136  #print axioms quarticStateAreaDefect
 52137  #print axioms quartic_matched_ricci_cancellation
 52138  #print axioms quartic_state_area_defect_identity
 52139  #print axioms quartic_state_area_defect_limit
 52140  #print axioms quartic_state_area_matching_iff
 52141  #print axioms quartic_log_two_bounds
 52142  #print axioms quartic_coefficient_lower_bound_algebra
 52143  #print axioms quartic_matching_coefficient_lower_bound
 52144  #print axioms quartic_matching_coefficient_positive
 52145  #print axioms quartic_state_area_small_amplitude_no_go
 52146  #print axioms quartic_matching_square_criterion
 52147  #print axioms quartic_optical_coefficient_admissible_bounds
 52148  
 52149  end
 52150  
 52151  end ChatgptAudit.Quartic037
 52152  ''',
 52153      "TGLExt/QuarticMatchingClockControls.lean":
 52154  r'''-- ---------------------------------------------------------------------
 52155  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 52156  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 52157  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 52158  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 52159  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 52160  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 52161  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 52162  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 52163  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 52164  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 52165  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 52166  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 52167  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 52168  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 52169  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 52170  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 52171  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 52172  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 52173  -- ---------------------------------------------------------------------
 52174  import TGLExt.QuarticClockTransport
 52175  import TGLExt.FourthOrderMatchingControls
 52176  import TGLExt.LikelihoodCocycleControls
 52177  
 52178  set_option autoImplicit false
 52179  set_option maxHeartbeats 1800000
 52180  
 52181  namespace ChatgptAudit.Quartic037
 52182  open Filter ChatgptAudit.Response028 ChatgptAudit.Optical036
 52183  open scoped Topology
 52184  noncomputable section
 52185  
 52186  /-- The new quartic coefficient reads the same L already constructed in 030. -/
 52187  theorem likelihood_reading_quartic_limit (b : SummableAmplitude) :
 52188      Tendsto (fun t : ℝ =>
 52189        (amplitudeState b t (ChatgptAudit.Cocycle030.likelihoodGenerator b t)).re / t^4)
 52190        (𝓝[≠] 0) (𝓝 ((9/4) * amplitudeSquareMass b)) := by
 52191    simpa only [ChatgptAudit.Cocycle030.likelihood_generator_entropy, Complex.ofReal_re] using
 52192      amplitude_relative_quartic_limit b
 52193  
 52194  /-- A change of the state parameter, with the optical parameter held fixed. -/
 52195  def retimedQuarticStateAreaDefect (b : SummableAmplitude) (eta s lam t : ℝ) : ℝ :=
 52196    amplitudeEntropyIncrement b (cubicClock lam t) -
 52197      eta * (geometricJacobiArea
 52198        (quarticMatchedRicci b eta / 2 + s) (quarticMatchedRicci b eta / 2 - s) t - 1)
 52199  
 52200  def cancellingStateClock (b : SummableAmplitude) (eta s : ℝ) : ℝ :=
 52201    quarticMatchingCoefficient b eta s / (2 * Real.log 2 * amplitudeMass b)
 52202  
 52203  theorem retimed_entropy_quartic_limit (b : SummableAmplitude) (lam : ℝ) :
 52204      Tendsto (fun t : ℝ => (amplitudeEntropyIncrement b (cubicClock lam t) +
 52205          Real.log 2 * amplitudeMass b * t^2) / t^4)
 52206        (𝓝[≠] 0)
 52207        (𝓝 (entropyQuarticCoefficient b - 2 * lam * Real.log 2 * amplitudeMass b)) := by
 52208    have hf : Tendsto
 52209        (fun t : ℝ => (amplitudeEntropyIncrement b t -
 52210          (-(Real.log 2 * amplitudeMass b)) * t^2) / t^4)
 52211        (𝓝[≠] 0) (𝓝 (entropyQuarticCoefficient b)) := by
 52212      simpa only [neg_mul, sub_neg_eq_add, entropyQuarticCoefficient] using
 52213        amplitude_entropy_quartic_limit b
 52214    have h := quartic_remainder_clock_transport (amplitudeEntropyIncrement b)
 52215      (-(Real.log 2 * amplitudeMass b)) (entropyQuarticCoefficient b) lam hf
 52216    have hv : entropyQuarticCoefficient b +
 52217        2 * (-(Real.log 2 * amplitudeMass b)) * lam =
 52218          entropyQuarticCoefficient b - 2 * lam * Real.log 2 * amplitudeMass b := by ring
 52219    rw [hv] at h
 52220    simpa only [neg_mul, sub_neg_eq_add] using h
 52221  
 52222  theorem retimed_quartic_defect_identity (b : SummableAmplitude) (eta s lam t : ℝ)
 52223      (heta : eta ≠ 0) :
 52224      (amplitudeEntropyIncrement b (cubicClock lam t) +
 52225          Real.log 2 * amplitudeMass b * t^2) / t^4 -
 52226        eta * ((geometricJacobiArea
 52227          (quarticMatchedRicci b eta / 2 + s) (quarticMatchedRicci b eta / 2 - s) t -
 52228            1 + quarticMatchedRicci b eta * t^2 / 2) / t^4) =
 52229        retimedQuarticStateAreaDefect b eta s lam t / t^4 := by
 52230    unfold retimedQuarticStateAreaDefect
 52231    rw [← mul_div_assoc, ← sub_div]
 52232    congr 1
 52233    rw [← quartic_matched_ricci_cancellation b eta heta]
 52234    ring
 52235  
 52236  theorem retimed_quartic_state_area_defect_limit (b : SummableAmplitude) (eta s lam : ℝ)
 52237      (heta : eta ≠ 0) (hs : |s| < quarticMatchedRicci b eta / 2) :
 52238      Tendsto (fun t : ℝ => retimedQuarticStateAreaDefect b eta s lam t / t^4)
 52239        (𝓝[≠] 0)
 52240        (𝓝 (quarticMatchingCoefficient b eta s -
 52241          2 * lam * Real.log 2 * amplitudeMass b)) := by
 52242    have h := (retimed_entropy_quartic_limit b lam).sub
 52243      ((geometric_jacobi_area_rs_quartic_limit (quarticMatchedRicci b eta) s hs).const_mul eta)
 52244    have hvalue :
 52245        (entropyQuarticCoefficient b - 2 * lam * Real.log 2 * amplitudeMass b) -
 52246            eta * ((quarticMatchedRicci b eta)^2 / 12 - s^2 / 6) =
 52247          quarticMatchingCoefficient b eta s - 2 * lam * Real.log 2 * amplitudeMass b := by
 52248      unfold quarticMatchingCoefficient
 52249      ring
 52250    rw [hvalue] at h
 52251    apply h.congr'
 52252    exact Filter.Eventually.of_forall (fun t => retimed_quartic_defect_identity b eta s lam t heta)
 52253  
 52254  theorem cancelling_state_clock_identity (b : SummableAmplitude) (eta s : ℝ)
 52255      (hB : 0 < amplitudeMass b) :
 52256      quarticMatchingCoefficient b eta s -
 52257        2 * cancellingStateClock b eta s * Real.log 2 * amplitudeMass b = 0 := by
 52258    have hlog : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
 52259    unfold cancellingStateClock
 52260    field_simp [hlog, ne_of_gt hB]
 52261    simp only [sub_self, mul_zero]
 52262  
 52263  /-- This is a mathematical control of the still unselected relative clock.
 52264      It is not a derivation of the physical relation between state and beam time. -/
 52265  theorem retimed_quartic_matching (b : SummableAmplitude) (eta s : ℝ)
 52266      (heta : eta ≠ 0) (hB : 0 < amplitudeMass b)
 52267      (hs : |s| < quarticMatchedRicci b eta / 2) :
 52268      Tendsto
 52269        (fun t : ℝ => retimedQuarticStateAreaDefect b eta s
 52270          (cancellingStateClock b eta s) t / t^4)
 52271        (𝓝[≠] 0) (𝓝 0) := by
 52272    have h := retimed_quartic_state_area_defect_limit b eta s
 52273      (cancellingStateClock b eta s) heta hs
 52274    simpa only [cancelling_state_clock_identity b eta s hB] using h
 52275  
 52276  theorem cancelling_clock_same_initial_calibration (b : SummableAmplitude) (eta s : ℝ) :
 52277      cubicClock (cancellingStateClock b eta s) 0 = 0 ∧
 52278        HasDerivAt (cubicClock (cancellingStateClock b eta s)) 1 0 :=
 52279    ⟨cubic_clock_zero _, cubic_clock_hasDerivAt_zero _⟩
 52280  
 52281  theorem common_state_area_clock_limit (b : SummableAmplitude) (eta s lam : ℝ)
 52282      (heta : eta ≠ 0) (hs : |s| < quarticMatchedRicci b eta / 2) :
 52283      Tendsto (fun t : ℝ => quarticStateAreaDefect b eta s (cubicClock lam t) / t^4)
 52284        (𝓝[≠] 0) (𝓝 (quarticMatchingCoefficient b eta s)) :=
 52285    quartic_coefficient_clock_invariant (quarticStateAreaDefect b eta s)
 52286      (quarticMatchingCoefficient b eta s) lam
 52287      (quartic_state_area_defect_limit b eta s heta hs)
 52288  
 52289  theorem common_clock_small_amplitude_no_go (b : SummableAmplitude) (eta s lam : ℝ)
 52290      (heta : 0 < eta) (hB : 0 < amplitudeMass b) (hsmall : amplitudeMass b ≤ eta)
 52291      (hs : |s| < quarticMatchedRicci b eta / 2) :
 52292      ¬ Tendsto (fun t : ℝ => quarticStateAreaDefect b eta s (cubicClock lam t) / t^4)
 52293        (𝓝[≠] 0) (𝓝 0) := by
 52294    intro hz
 52295    have he := tendsto_nhds_unique (common_state_area_clock_limit b eta s lam
 52296      (ne_of_gt heta) hs) hz
 52297    have hp := quartic_matching_coefficient_positive b eta s heta hB hsmall
 52298    linarith
 52299  
 52300  /-- A nonzero, finitely supported member of the already defined global-state family. -/
 52301  def smallSingleAmplitude (eta : ℝ) (heta : 0 < eta) : SummableAmplitude where
 52302    value n := if n = 0 then min (1/24) (eta/2) else 0
 52303    nonnegative n := by
 52304      split_ifs
 52305      · exact le_of_lt (lt_min_iff.mpr ⟨by norm_num, by positivity⟩)
 52306      · exact le_rfl
 52307    bound n := by
 52308      split_ifs
 52309      · exact (min_le_left _ _).trans (by norm_num)
 52310      · norm_num
 52311    summable := (hasSum_ite_eq (0 : ℕ) (min (1/24 : ℝ) (eta/2))).summable
 52312  
 52313  theorem small_single_amplitude_mass (eta : ℝ) (heta : 0 < eta) :
 52314      amplitudeMass (smallSingleAmplitude eta heta) = min (1/24) (eta/2) := by
 52315    simp [amplitudeMass, smallSingleAmplitude]
 52316  
 52317  theorem small_single_amplitude_square_mass (eta : ℝ) (heta : 0 < eta) :
 52318      amplitudeSquareMass (smallSingleAmplitude eta heta) = (min (1/24) (eta/2))^2 := by
 52319    simp [amplitudeSquareMass, smallSingleAmplitude, ite_pow]
 52320  
 52321  theorem small_single_amplitude_bounds (eta : ℝ) (heta : 0 < eta) :
 52322      0 < amplitudeMass (smallSingleAmplitude eta heta) ∧
 52323        amplitudeMass (smallSingleAmplitude eta heta) ≤ eta := by
 52324    rw [small_single_amplitude_mass]
 52325    constructor
 52326    · exact lt_min_iff.mpr ⟨by norm_num, by positivity⟩
 52327    · exact (min_le_right _ _).trans (by linarith)
 52328  
 52329  theorem quartic_matched_ricci_positive (b : SummableAmplitude) (eta : ℝ)
 52330      (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 52331      0 < quarticMatchedRicci b eta := by
 52332    unfold quarticMatchedRicci
 52333    exact div_pos (mul_pos (mul_pos (by norm_num) (Real.log_pos (by norm_num))) hB) heta
 52334  
 52335  /-- Every positive area conversion admits an actual nonzero state and optical
 52336      screen for which fixed-clock quartic matching fails but a relative retiming
 52337      matches. This does not contradict the established quadratic matching. -/
 52338  theorem nonvacuous_quartic_clock_control (eta : ℝ) (heta : 0 < eta) :
 52339      let b := smallSingleAmplitude eta heta
 52340      (¬ Tendsto (fun t : ℝ => quarticStateAreaDefect b eta 0 t / t^4)
 52341          (𝓝[≠] 0) (𝓝 0)) ∧
 52342        Tendsto (fun t : ℝ => retimedQuarticStateAreaDefect b eta 0
 52343            (cancellingStateClock b eta 0) t / t^4)
 52344          (𝓝[≠] 0) (𝓝 0) := by
 52345    dsimp only
 52346    obtain ⟨hB, hsmall⟩ := small_single_amplitude_bounds eta heta
 52347    have hr := quartic_matched_ricci_positive (smallSingleAmplitude eta heta) eta heta hB
 52348    have hs : |(0 : ℝ)| < quarticMatchedRicci (smallSingleAmplitude eta heta) eta / 2 := by
 52349      rw [abs_zero]
 52350      linarith
 52351    exact ⟨quartic_state_area_small_amplitude_no_go _ eta 0 heta hB hsmall hs,
 52352      retimed_quartic_matching _ eta 0 (ne_of_gt heta) hB hs⟩
 52353  
 52354  #print axioms likelihood_reading_quartic_limit
 52355  #print axioms retimedQuarticStateAreaDefect
 52356  #print axioms cancellingStateClock
 52357  #print axioms retimed_entropy_quartic_limit
 52358  #print axioms retimed_quartic_defect_identity
 52359  #print axioms retimed_quartic_state_area_defect_limit
 52360  #print axioms cancelling_state_clock_identity
 52361  #print axioms retimed_quartic_matching
 52362  #print axioms cancelling_clock_same_initial_calibration
 52363  #print axioms common_state_area_clock_limit
 52364  #print axioms common_clock_small_amplitude_no_go
 52365  #print axioms smallSingleAmplitude
 52366  #print axioms small_single_amplitude_mass
 52367  #print axioms small_single_amplitude_square_mass
 52368  #print axioms small_single_amplitude_bounds
 52369  #print axioms quartic_matched_ricci_positive
 52370  #print axioms nonvacuous_quartic_clock_control
 52371  end
 52372  end ChatgptAudit.Quartic037
 52373  ''',
 52374      # ===== v325: ENTREGA 034 DA BANCADA CHATGPT (06/09/2026) — 4 pedras =====
 52375      # 034: AREA ANGULAR DE DOIS SITIOS — orbita de fase do centralizador, covariancia de fase por sitio, metrica
 52376      # angular da tela e observabilidade da area angular (teste operacional). [REAL/DERIVED/INPUT/OPEN]: dois
 52377      # sitios na familia especificada; selecao fisica, escala, dinamica e lei geral de area seguem INPUT/OPEN.
 52378      # Auditoria: hashes 100%; auditor exit 0; recompilacao independente 4/4 trio (regra 3); guarda.
 52379      "TGLExt/AngularAreaObservability.lean":
 52380  r'''-- ---------------------------------------------------------------------
 52381  -- PEDRA DA BANCADA CHATGPT — ENTREGA_034 (06/09/2026), transposta em 06/09/2026
 52382  -- Lote 034: AREA ANGULAR DE DOIS SITIOS e teste operacional — orbita de fase do centralizador
 52383  --   (CentralizerPhaseOrbit), covariancia de fase por sitio (SitePhaseCovariance), metrica angular da tela
 52384  --   (AngularScreenMetric) e a OBSERVABILIDADE da area angular (AngularAreaObservability). Estatuto
 52385  --   [REAL / DERIVED / INPUT / OPEN]: construcao de dois sitios na familia especificada; a selecao fisica,
 52386  --   escala, dinamica e a lei geral de area seguem INPUT/OPEN (ver a propria entrega).
 52387  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12; manifesto 278/278; auditor exit 0;
 52388  --   recompilacao INDEPENDENTE 4/4 (apos a regra 3, contra o kernel com a 033), axiomas no trio; guarda de
 52389  --   colisao; enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. + regra 3 (instancias locais nomeadas).
 52390  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 52391  -- ---------------------------------------------------------------------
 52392  import TGLExt.CentralizerPhaseOrbit
 52393  import TGLExt.AngularScreenMetric
 52394  
 52395  set_option autoImplicit false
 52396  set_option maxHeartbeats 1000000
 52397  namespace ChatgptAudit.Angular034
 52398  open Matrix TGLExt ChatgptAudit ChatgptAudit.Cocycle030 ChatgptAudit.Thermal025
 52399  noncomputable section
 52400  
 52401  theorem first_horizontal_tangent (P : SiteProfile) (n m : ℕ) :
 52402      horizontalComponent P (deriv (fun s : ℝ => twoPhaseVector P n m s 0) 0)=
 52403        phaseSiteVector P n := by
 52404    rw [(two_phase_first_derivative P n m).deriv,horizontal_phase_derivative,site_zero_state]
 52405    rfl
 52406  
 52407  theorem second_horizontal_tangent (P : SiteProfile) (n m : ℕ) :
 52408      horizontalComponent P (deriv (fun t : ℝ => twoPhaseVector P n m 0 t) 0)=
 52409        phaseSiteVector P m := by
 52410    rw [(two_phase_second_derivative P n m).deriv,horizontal_phase_derivative,site_zero_state]
 52411    rfl
 52412  
 52413  theorem phase_vector_state_form (P : SiteProfile) (n m : ℕ) (s t : ℝ)
 52414      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 52415      inner ℂ (twoPhaseVector P n m s t) (A (twoPhaseVector P n m s t))=
 52416        omegaState P (star (twoPhaseOrbit P n m s t)*A*twoPhaseOrbit P n m s t) := by
 52417    rw [mul_assoc,omega_product_inner,star_star]
 52418    rfl
 52419  
 52420  def phaseRestrictedState (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52421      (theFactorObject P) → ℂ :=
 52422    fun A => inner ℂ (twoPhaseVector P n m s t) ((A : TowerHilbert P →L[ℂ] TowerHilbert P)
 52423      (twoPhaseVector P n m s t))
 52424  
 52425  theorem phase_restricted_state_eq (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52426      phaseRestrictedState P n m s t=
 52427        (fun A : theFactorObject P => omegaState P (A : TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 52428    funext A
 52429    exact (phase_vector_state_form P n m s t A.val).trans
 52430      (two_phase_state_invariant P n m s t A.val A.property)
 52431  
 52432  def phaseReading (P : SiteProfile) (n m : ℕ) (A : theFactorObject P) (s t : ℝ) : ℝ :=
 52433    (phaseRestrictedState P n m s t A).re
 52434  
 52435  theorem phase_reading_constant (P : SiteProfile) (n m : ℕ) (A : theFactorObject P) (s t : ℝ) :
 52436      phaseReading P n m A s t=(omegaState P A.val).re := by
 52437    exact congrArg Complex.re (congrFun (phase_restricted_state_eq P n m s t) A)
 52438  
 52439  theorem phase_reading_first_derivative (P : SiteProfile) (n m : ℕ)
 52440      (A : theFactorObject P) (s t : ℝ) :
 52441      HasDerivAt (fun r : ℝ => phaseReading P n m A r t) 0 s := by
 52442    have hf : (fun r : ℝ => phaseReading P n m A r t)=fun _ => (omegaState P A.val).re :=
 52443      funext (fun r => phase_reading_constant P n m A r t)
 52444    rw [hf]
 52445    exact hasDerivAt_const s _
 52446  
 52447  theorem phase_reading_second_derivative (P : SiteProfile) (n m : ℕ)
 52448      (A : theFactorObject P) (s t : ℝ) :
 52449      HasDerivAt (fun r : ℝ => phaseReading P n m A s r) 0 t := by
 52450    have hf : (fun r : ℝ => phaseReading P n m A s r)=fun _ => (omegaState P A.val).re :=
 52451      funext (fun r => phase_reading_constant P n m A s r)
 52452    rw [hf]
 52453    exact hasDerivAt_const t _
 52454  
 52455  def observablePhaseJacobian (P : SiteProfile) (n m : ℕ) {k : ℕ}
 52456      (A : Fin k → theFactorObject P) (s t : ℝ) : Matrix (Fin k) (Fin 2) ℝ :=
 52457    fun i j => if j=0 then deriv (fun r : ℝ => phaseReading P n m (A i) r t) s
 52458      else deriv (fun r : ℝ => phaseReading P n m (A i) s r) t
 52459  
 52460  theorem observable_phase_jacobian_zero (P : SiteProfile) (n m : ℕ) {k : ℕ}
 52461      (A : Fin k → theFactorObject P) (s t : ℝ) :
 52462      observablePhaseJacobian P n m A s t=0 := by
 52463    ext i j
 52464    dsimp [observablePhaseJacobian]
 52465    split
 52466    · exact (phase_reading_first_derivative P n m (A i) s t).deriv
 52467    · exact (phase_reading_second_derivative P n m (A i) s t).deriv
 52468  
 52469  def observablePhaseGram (P : SiteProfile) (n m : ℕ) {k : ℕ}
 52470      (A : Fin k → theFactorObject P) (G : Matrix (Fin k) (Fin k) ℝ) (s t : ℝ) : ScreenMatrix :=
 52471    (observablePhaseJacobian P n m A s t)ᵀ*G*observablePhaseJacobian P n m A s t
 52472  
 52473  theorem observable_phase_gram_zero (P : SiteProfile) (n m : ℕ) {k : ℕ}
 52474      (A : Fin k → theFactorObject P) (G : Matrix (Fin k) (Fin k) ℝ) (s t : ℝ) :
 52475      observablePhaseGram P n m A G s t=0 := by
 52476    simp only [observablePhaseGram,observable_phase_jacobian_zero,Matrix.transpose_zero,
 52477      Matrix.zero_mul,Matrix.mul_zero]
 52478  
 52479  theorem observable_phase_area_zero (P : SiteProfile) (n m : ℕ) {k : ℕ}
 52480      (A : Fin k → theFactorObject P) (G : Matrix (Fin k) (Fin k) ℝ) (s t : ℝ) :
 52481      screenArea (observablePhaseGram P n m A G s t)=0 := by
 52482    rw [observable_phase_gram_zero,screenArea,Matrix.det_fin_two]
 52483    norm_num
 52484  
 52485  theorem observable_phase_area_not_angular (P : SiteProfile) {n m : ℕ} (h : n≠m) {k : ℕ}
 52486      (A : Fin k → theFactorObject P) (G : Matrix (Fin k) (Fin k) ℝ) :
 52487      screenArea (observablePhaseGram P n m A G 0 0)≠angularScreenArea P n m := by
 52488    rw [observable_phase_area_zero]
 52489    exact ne_of_lt (angular_screen_area_positive P h)
 52490  
 52491  theorem observable_phase_gram_not_angular (P : SiteProfile) {n m : ℕ} (h : n≠m) {k : ℕ}
 52492      (A : Fin k → theFactorObject P) (G : Matrix (Fin k) (Fin k) ℝ) :
 52493      observablePhaseGram P n m A G 0 0≠angularScreenGram P n m := by
 52494    intro he
 52495    exact observable_phase_area_not_angular P h A G (congrArg screenArea he)
 52496  
 52497  theorem reference_phase_area_split {k : ℕ} (A : Fin k → theFactorObject thirdThermalReference)
 52498      (G : Matrix (Fin k) (Fin k) ℝ) :
 52499      angularScreenArea thirdThermalReference 0 1=2/9 ∧
 52500      angularScreenArea thirdThermalReference 0 0=0 ∧
 52501      screenArea (observablePhaseGram thirdThermalReference 0 1 A G 0 0)=0 :=
 52502    ⟨reference_angular_screen_area,reference_repeated_angular_screen_area,
 52503      observable_phase_area_zero thirdThermalReference 0 1 A G 0 0⟩
 52504  
 52505  #print axioms first_horizontal_tangent
 52506  #print axioms second_horizontal_tangent
 52507  #print axioms phase_vector_state_form
 52508  #print axioms phaseRestrictedState
 52509  #print axioms phase_restricted_state_eq
 52510  #print axioms phaseReading
 52511  #print axioms phase_reading_constant
 52512  #print axioms phase_reading_first_derivative
 52513  #print axioms phase_reading_second_derivative
 52514  #print axioms observablePhaseJacobian
 52515  #print axioms observable_phase_jacobian_zero
 52516  #print axioms observablePhaseGram
 52517  #print axioms observable_phase_gram_zero
 52518  #print axioms observable_phase_area_zero
 52519  #print axioms observable_phase_area_not_angular
 52520  #print axioms observable_phase_gram_not_angular
 52521  #print axioms reference_phase_area_split
 52522  end
 52523  end ChatgptAudit.Angular034
 52524  ''',
 52525      "TGLExt/AngularScreenMetric.lean":
 52526  r'''-- ---------------------------------------------------------------------
 52527  -- PEDRA DA BANCADA CHATGPT — ENTREGA_034 (06/09/2026), transposta em 06/09/2026
 52528  -- Lote 034: AREA ANGULAR DE DOIS SITIOS e teste operacional — orbita de fase do centralizador
 52529  --   (CentralizerPhaseOrbit), covariancia de fase por sitio (SitePhaseCovariance), metrica angular da tela
 52530  --   (AngularScreenMetric) e a OBSERVABILIDADE da area angular (AngularAreaObservability). Estatuto
 52531  --   [REAL / DERIVED / INPUT / OPEN]: construcao de dois sitios na familia especificada; a selecao fisica,
 52532  --   escala, dinamica e a lei geral de area seguem INPUT/OPEN (ver a propria entrega).
 52533  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12; manifesto 278/278; auditor exit 0;
 52534  --   recompilacao INDEPENDENTE 4/4 (apos a regra 3, contra o kernel com a 033), axiomas no trio; guarda de
 52535  --   colisao; enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. + regra 3 (instancias locais nomeadas).
 52536  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 52537  -- ---------------------------------------------------------------------
 52538  import TGLExt.SitePhaseCovariance
 52539  import TGLExt.ScreenAreaCalculus
 52540  
 52541  set_option autoImplicit false
 52542  set_option maxHeartbeats 800000
 52543  
 52544  namespace ChatgptAudit.Angular034
 52545  open Matrix TGLExt ChatgptAudit ChatgptAudit.Thermal025
 52546  noncomputable section
 52547  
 52548  /-- The centered phase direction in the GNS Hilbert space. -/
 52549  def phaseSiteVector (P : SiteProfile) (n : ℕ) : TowerHilbert P :=
 52550    Complex.I • centeredSiteVector P n
 52551  
 52552  /-- Real Gram matrix of two centered phase directions; no spacetime identification. -/
 52553  def angularScreenGram (P : SiteProfile) (n m : ℕ) : ScreenMatrix :=
 52554    !![(inner ℂ (phaseSiteVector P n) (phaseSiteVector P n)).re,
 52555        (inner ℂ (phaseSiteVector P n) (phaseSiteVector P m)).re;
 52556       (inner ℂ (phaseSiteVector P m) (phaseSiteVector P n)).re,
 52557        (inner ℂ (phaseSiteVector P m) (phaseSiteVector P m)).re]
 52558  
 52559  /-- The area density of the specified pair of GNS phase directions. -/
 52560  def angularScreenArea (P : SiteProfile) (n m : ℕ) : ℝ :=
 52561    screenArea (angularScreenGram P n m)
 52562  
 52563  theorem phase_site_inner (P : SiteProfile) (n m : ℕ) :
 52564      inner ℂ (phaseSiteVector P n) (phaseSiteVector P m)=
 52565        inner ℂ (centeredSiteVector P n) (centeredSiteVector P m) := by
 52566    simp [phaseSiteVector,inner_smul_left,inner_smul_right,←mul_assoc]
 52567  
 52568  theorem phase_site_omega_inner (P : SiteProfile) (n : ℕ) :
 52569      inner ℂ (hOmega P) (phaseSiteVector P n)=0 := by
 52570    simp only [phaseSiteVector,inner_smul_right,centered_site_omega_inner,mul_zero]
 52571  
 52572  theorem angular_screen_gram_distinct (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 52573      angularScreenGram P n m=
 52574        !![P.w n*(1-P.w n),0;0,P.w m*(1-P.w m)] := by
 52575    simp only [angularScreenGram,phase_site_inner,centered_site_inner_self,
 52576      centered_site_inner_distinct P h,centered_site_inner_distinct P h.symm,
 52577      Complex.ofReal_re,Complex.zero_re]
 52578  
 52579  theorem angular_screen_determinant (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 52580      (angularScreenGram P n m).det=
 52581        (P.w n*(1-P.w n))*(P.w m*(1-P.w m)) := by
 52582    rw [angular_screen_gram_distinct P h,Matrix.det_fin_two]
 52583    simp
 52584  
 52585  theorem angular_screen_determinant_positive (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 52586      0<(angularScreenGram P n m).det := by
 52587    rw [angular_screen_determinant P h]
 52588    exact mul_pos (centered_site_variance_pos P n) (centered_site_variance_pos P m)
 52589  
 52590  theorem angular_screen_area_positive (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 52591      0<angularScreenArea P n m :=
 52592    screen_area_positive _ (angular_screen_determinant_positive P h)
 52593  
 52594  theorem angular_screen_gram_repeated (P : SiteProfile) (n : ℕ) :
 52595      angularScreenGram P n n=
 52596        !![P.w n*(1-P.w n),P.w n*(1-P.w n);
 52597           P.w n*(1-P.w n),P.w n*(1-P.w n)] := by
 52598    simp only [angularScreenGram,phase_site_inner,centered_site_inner_self,Complex.ofReal_re]
 52599  
 52600  theorem angular_screen_determinant_repeated (P : SiteProfile) (n : ℕ) :
 52601      (angularScreenGram P n n).det=0 := by
 52602    rw [angular_screen_gram_repeated,Matrix.det_fin_two]
 52603    simp
 52604  
 52605  theorem angular_screen_area_repeated (P : SiteProfile) (n : ℕ) :
 52606      angularScreenArea P n n=0 := by
 52607    simp only [angularScreenArea,screenArea,angular_screen_determinant_repeated,Real.sqrt_zero]
 52608  
 52609  theorem reference_angular_screen_area :
 52610      angularScreenArea thirdThermalReference 0 1=2/9 := by
 52611    rw [angularScreenArea,screenArea,angular_screen_determinant thirdThermalReference (by decide)]
 52612    norm_num [thirdThermalReference,Real.sqrt_div]
 52613  
 52614  theorem reference_repeated_angular_screen_area :
 52615      angularScreenArea thirdThermalReference 0 0=0 :=
 52616    angular_screen_area_repeated thirdThermalReference 0
 52617  
 52618  #print axioms phaseSiteVector
 52619  #print axioms angularScreenGram
 52620  #print axioms angularScreenArea
 52621  #print axioms phase_site_inner
 52622  #print axioms phase_site_omega_inner
 52623  #print axioms angular_screen_gram_distinct
 52624  #print axioms angular_screen_determinant
 52625  #print axioms angular_screen_determinant_positive
 52626  #print axioms angular_screen_area_positive
 52627  #print axioms angular_screen_gram_repeated
 52628  #print axioms angular_screen_determinant_repeated
 52629  #print axioms angular_screen_area_repeated
 52630  #print axioms reference_angular_screen_area
 52631  #print axioms reference_repeated_angular_screen_area
 52632  
 52633  end
 52634  end ChatgptAudit.Angular034
 52635  ''',
 52636      "TGLExt/CentralizerPhaseOrbit.lean":
 52637  r'''-- ---------------------------------------------------------------------
 52638  -- PEDRA DA BANCADA CHATGPT — ENTREGA_034 (06/09/2026), transposta em 06/09/2026
 52639  -- Lote 034: AREA ANGULAR DE DOIS SITIOS e teste operacional — orbita de fase do centralizador
 52640  --   (CentralizerPhaseOrbit), covariancia de fase por sitio (SitePhaseCovariance), metrica angular da tela
 52641  --   (AngularScreenMetric) e a OBSERVABILIDADE da area angular (AngularAreaObservability). Estatuto
 52642  --   [REAL / DERIVED / INPUT / OPEN]: construcao de dois sitios na familia especificada; a selecao fisica,
 52643  --   escala, dinamica e a lei geral de area seguem INPUT/OPEN (ver a propria entrega).
 52644  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12; manifesto 278/278; auditor exit 0;
 52645  --   recompilacao INDEPENDENTE 4/4 (apos a regra 3, contra o kernel com a 033), axiomas no trio; guarda de
 52646  --   colisao; enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. + regra 3 (instancias locais nomeadas).
 52647  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 52648  -- ---------------------------------------------------------------------
 52649  import TGLExt.DensityStateUniqueness
 52650  import Mathlib.Analysis.Calculus.Deriv.Mul
 52651  import Mathlib.Analysis.Calculus.Deriv.Comp
 52652  import Mathlib.Analysis.Normed.Operator.Bilinear
 52653  
 52654  set_option autoImplicit false
 52655  set_option maxHeartbeats 1200000
 52656  namespace ChatgptAudit.Angular034
 52657  open Filter Topology Set TGLExt ChatgptAudit.Cocycle030 ChatgptAudit.Density033
 52658  noncomputable section
 52659  
 52660  local instance inst_CentralizerPhaseOrbit_1 (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 52661    NormedAlgebra.restrictScalars ℚ ℂ _
 52662  
 52663  def boundedPhase (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P) (s : ℝ) :
 52664      TowerHilbert P →L[ℂ] TowerHilbert P :=
 52665    NormedSpace.exp (((s : ℂ)*Complex.I) • A)
 52666  
 52667  theorem bounded_phase_zero (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 52668      boundedPhase P A 0=1 := by simp [boundedPhase]
 52669  
 52670  theorem bounded_phase_unitary (P : SiteProfile)
 52671      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) (s : ℝ) :
 52672      boundedPhase P A s∈unitary _ :=
 52673    NormedSpace.exp_mem_unitary_of_mem_skewAdjoint
 52674      (hA.smul_mem_skewAdjoint
 52675        (by simp : star ((s : ℂ)*Complex.I)= -((s : ℂ)*Complex.I)))
 52676  
 52677  theorem bounded_phase_centralizer (P : SiteProfile)
 52678      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈omegaCentralizer P) (s : ℝ) :
 52679      boundedPhase P A s∈omegaCentralizer P :=
 52680    omega_centralizer_exp_mem P (omega_centralizer_smul P ((s : ℂ)*Complex.I) hA)
 52681  
 52682  theorem centralizer_unitary_preserves_state (P : SiteProfile)
 52683      (U : TowerHilbert P →L[ℂ] TowerHilbert P) (hU : U∈omegaCentralizer P)
 52684      (hu : U∈unitary _) (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 52685      (hA : A∈theFactorObject P) :
 52686      omegaState P (star U*A*U)=omegaState P A := by
 52687    have hm : U∈(theFactorObject P).toStarSubalgebra := hU.1
 52688    have hs : star U∈(theFactorObject P).toStarSubalgebra := star_mem hm
 52689    calc
 52690      omegaState P (star U*A*U)=omegaState P (U*(star U*A)) :=
 52691        (hU.2 (star U*A) ((theFactorObject P).mul_mem hs hA)).symm
 52692      _=omegaState P A := by
 52693        rw [←mul_assoc,(Unitary.mem_iff.mp hu).2,one_mul]
 52694  
 52695  theorem bounded_phase_derivative_zero (P : SiteProfile)
 52696      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 52697      HasDerivAt (boundedPhase P A) (Complex.I • A) 0 := by
 52698    have h := hasDerivAt_exp_smul_const (Complex.I • A) (0 : ℝ)
 52699    have he : (fun s : ℝ => NormedSpace.exp (s • (Complex.I • A)))=boundedPhase P A := by
 52700      funext s
 52701      rw [←smul_assoc,Complex.real_smul]
 52702      rfl
 52703    rw [he] at h
 52704    simpa only [zero_smul,NormedSpace.exp_zero,one_mul] using h
 52705  
 52706  theorem bounded_phase_derivative (P : SiteProfile)
 52707      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (s : ℝ) :
 52708      HasDerivAt (boundedPhase P A) (boundedPhase P A s*(Complex.I • A)) s := by
 52709    have h := hasDerivAt_exp_smul_const (Complex.I • A) s
 52710    have he : (fun r : ℝ => NormedSpace.exp (r • (Complex.I • A)))=boundedPhase P A := by
 52711      funext r
 52712      rw [←smul_assoc,Complex.real_smul]
 52713      rfl
 52714    rw [he] at h
 52715    have hv : NormedSpace.exp (s • (Complex.I • A))=boundedPhase P A s := congrFun he s
 52716    simpa only [hv] using h
 52717  
 52718  theorem bounded_phase_differentiable (P : SiteProfile)
 52719      (A : TowerHilbert P →L[ℂ] TowerHilbert P) : Differentiable ℝ (boundedPhase P A) :=
 52720    fun s => (bounded_phase_derivative P A s).differentiableAt
 52721  
 52722  theorem bounded_phase_vector_derivative_zero (P : SiteProfile)
 52723      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (x : TowerHilbert P) :
 52724      HasDerivAt (fun s : ℝ => boundedPhase P A s x) (Complex.I • A x) 0 := by
 52725    exact ((ContinuousLinearMap.apply ℂ (TowerHilbert P) x).restrictScalars ℝ).hasFDerivAt.comp_hasDerivAt
 52726      0 (bounded_phase_derivative_zero P A)
 52727  
 52728  def horizontalComponent (P : SiteProfile) (v : TowerHilbert P) : TowerHilbert P :=
 52729    v-(inner ℂ (hOmega P) v) • hOmega P
 52730  
 52731  theorem horizontal_component_orthogonal (P : SiteProfile) (v : TowerHilbert P) :
 52732      inner ℂ (hOmega P) (horizontalComponent P v)=0 := by
 52733    simp only [horizontalComponent,inner_sub_right,inner_smul_right,hOmega_inner_self,mul_one,sub_self]
 52734  
 52735  theorem horizontal_phase_derivative (P : SiteProfile)
 52736      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 52737      horizontalComponent P (Complex.I • A (hOmega P))=
 52738        Complex.I • (A (hOmega P)-omegaState P A • hOmega P) := by
 52739    simp only [horizontalComponent,inner_smul_right,smul_sub,smul_smul,omegaState]
 52740  
 52741  def twoPhaseOrbit (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52742      TowerHilbert P →L[ℂ] TowerHilbert P :=
 52743    boundedPhase P (siteZeroProjection P n) s * boundedPhase P (siteZeroProjection P m) t
 52744  
 52745  def twoPhaseVector (P : SiteProfile) (n m : ℕ) (s t : ℝ) : TowerHilbert P :=
 52746    twoPhaseOrbit P n m s t (hOmega P)
 52747  
 52748  theorem two_phase_unitary (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52749      twoPhaseOrbit P n m s t∈unitary _ :=
 52750    mul_mem
 52751      (bounded_phase_unitary P _ (site_zero_projection P n).isSelfAdjoint s)
 52752      (bounded_phase_unitary P _ (site_zero_projection P m).isSelfAdjoint t)
 52753  
 52754  theorem two_phase_centralizer (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52755      twoPhaseOrbit P n m s t∈omegaCentralizer P :=
 52756    omega_centralizer_mul P
 52757      (bounded_phase_centralizer P _ (site_zero_mem_centralizer P n) s)
 52758      (bounded_phase_centralizer P _ (site_zero_mem_centralizer P m) t)
 52759  
 52760  theorem two_phase_state_invariant (P : SiteProfile) (n m : ℕ) (s t : ℝ)
 52761      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P) :
 52762      omegaState P (star (twoPhaseOrbit P n m s t)*A*twoPhaseOrbit P n m s t)=omegaState P A :=
 52763    centralizer_unitary_preserves_state P _ (two_phase_centralizer P n m s t)
 52764      (two_phase_unitary P n m s t) A hA
 52765  
 52766  theorem two_phase_vector_origin (P : SiteProfile) (n m : ℕ) :
 52767      twoPhaseVector P n m 0 0=hOmega P := by
 52768    simp [twoPhaseVector,twoPhaseOrbit,bounded_phase_zero]
 52769  
 52770  theorem two_phase_vector_norm (P : SiteProfile) (n m : ℕ) (s t : ℝ) :
 52771      ‖twoPhaseVector P n m s t‖=1 := by
 52772    rw [twoPhaseVector,ContinuousLinearMap.norm_map_of_mem_unitary (two_phase_unitary P n m s t)]
 52773    exact hOmega_norm
 52774  
 52775  theorem two_phase_distance_preserved (P : SiteProfile) (n m : ℕ) (s t : ℝ)
 52776      (x y : TowerHilbert P) :
 52777      ‖twoPhaseOrbit P n m s t x-twoPhaseOrbit P n m s t y‖=‖x-y‖ := by
 52778    rw [←map_sub]
 52779    exact ContinuousLinearMap.norm_map_of_mem_unitary (two_phase_unitary P n m s t) (x-y)
 52780  
 52781  theorem two_phase_first_derivative (P : SiteProfile) (n m : ℕ) :
 52782      HasDerivAt (fun s : ℝ => twoPhaseVector P n m s 0)
 52783        (Complex.I • siteZeroProjection P n (hOmega P)) 0 := by
 52784    simpa only [twoPhaseVector,twoPhaseOrbit,bounded_phase_zero,mul_one] using
 52785      bounded_phase_vector_derivative_zero P (siteZeroProjection P n) (hOmega P)
 52786  
 52787  theorem two_phase_second_derivative (P : SiteProfile) (n m : ℕ) :
 52788      HasDerivAt (fun t : ℝ => twoPhaseVector P n m 0 t)
 52789        (Complex.I • siteZeroProjection P m (hOmega P)) 0 := by
 52790    simpa only [twoPhaseVector,twoPhaseOrbit,bounded_phase_zero,one_mul] using
 52791      bounded_phase_vector_derivative_zero P (siteZeroProjection P m) (hOmega P)
 52792  
 52793  theorem two_phase_vector_differentiable (P : SiteProfile) (n m : ℕ) :
 52794      Differentiable ℝ (fun q : ℝ×ℝ => twoPhaseVector P n m q.1 q.2) := by
 52795    exact ((ContinuousLinearMap.apply ℂ (TowerHilbert P) (hOmega P)).restrictScalars ℝ).differentiable.comp
 52796      (((bounded_phase_differentiable P (siteZeroProjection P n)).comp differentiable_fst).mul
 52797        ((bounded_phase_differentiable P (siteZeroProjection P m)).comp differentiable_snd))
 52798  
 52799  #print axioms boundedPhase
 52800  #print axioms bounded_phase_zero
 52801  #print axioms bounded_phase_unitary
 52802  #print axioms bounded_phase_centralizer
 52803  #print axioms centralizer_unitary_preserves_state
 52804  #print axioms bounded_phase_derivative_zero
 52805  #print axioms bounded_phase_derivative
 52806  #print axioms bounded_phase_differentiable
 52807  #print axioms bounded_phase_vector_derivative_zero
 52808  #print axioms horizontalComponent
 52809  #print axioms horizontal_component_orthogonal
 52810  #print axioms horizontal_phase_derivative
 52811  #print axioms twoPhaseOrbit
 52812  #print axioms twoPhaseVector
 52813  #print axioms two_phase_unitary
 52814  #print axioms two_phase_centralizer
 52815  #print axioms two_phase_state_invariant
 52816  #print axioms two_phase_vector_origin
 52817  #print axioms two_phase_vector_norm
 52818  #print axioms two_phase_distance_preserved
 52819  #print axioms two_phase_first_derivative
 52820  #print axioms two_phase_second_derivative
 52821  #print axioms two_phase_vector_differentiable
 52822  end
 52823  end ChatgptAudit.Angular034
 52824  ''',
 52825      "TGLExt/SitePhaseCovariance.lean":
 52826  r'''-- ---------------------------------------------------------------------
 52827  -- PEDRA DA BANCADA CHATGPT — ENTREGA_034 (06/09/2026), transposta em 06/09/2026
 52828  -- Lote 034: AREA ANGULAR DE DOIS SITIOS e teste operacional — orbita de fase do centralizador
 52829  --   (CentralizerPhaseOrbit), covariancia de fase por sitio (SitePhaseCovariance), metrica angular da tela
 52830  --   (AngularScreenMetric) e a OBSERVABILIDADE da area angular (AngularAreaObservability). Estatuto
 52831  --   [REAL / DERIVED / INPUT / OPEN]: construcao de dois sitios na familia especificada; a selecao fisica,
 52832  --   escala, dinamica e a lei geral de area seguem INPUT/OPEN (ver a propria entrega).
 52833  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12; manifesto 278/278; auditor exit 0;
 52834  --   recompilacao INDEPENDENTE 4/4 (apos a regra 3, contra o kernel com a 033), axiomas no trio; guarda de
 52835  --   colisao; enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. + regra 3 (instancias locais nomeadas).
 52836  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 52837  -- ---------------------------------------------------------------------
 52838  import TGLExt.TailNotCyclic
 52839  import TGLExt.CentralizerDensity
 52840  
 52841  set_option autoImplicit false
 52842  set_option maxHeartbeats 1200000
 52843  
 52844  namespace ChatgptAudit.Angular034
 52845  open TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 52846  noncomputable section
 52847  
 52848  theorem site_zero_eq_site_mark (P : SiteProfile) (n : ℕ) :
 52849      siteZeroProjection P n = siteMark P n := rfl
 52850  
 52851  theorem site_zero_state (P : SiteProfile) (n : ℕ) :
 52852      omegaState P (siteZeroProjection P n) = (P.w n : ℂ) := by
 52853    rw [site_zero_eq_site_mark, siteMark_state]
 52854  
 52855  theorem site_mark_mem_tail (P : SiteProfile) (N m : ℕ) (h : N ≤ m) :
 52856      siteMark P m ∈ chainTailClosure P N := by
 52857    have hlocal : siteMark P m ∈ chainLocalAlgebra P (Set.Ici N) := by
 52858      apply StarAlgebra.subset_adjoin
 52859      exact ⟨m, h, Matrix.single (0 : Fin 2) 0 (1 : ℂ), rfl⟩
 52860    change siteMark P m ∈ StarSubalgebra.centralizer ℂ
 52861      ((StarSubalgebra.centralizer ℂ
 52862        (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) :
 52863        Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 52864    rw [StarSubalgebra.mem_centralizer_iff]
 52865    intro A hA
 52866    have hstarA : star A ∈ StarSubalgebra.centralizer ℂ
 52867        (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 52868      star_mem hA
 52869    change A ∈ StarSubalgebra.centralizer ℂ
 52870      (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) at hA
 52871    rw [StarSubalgebra.mem_centralizer_iff] at hA hstarA
 52872    exact ⟨(hA _ hlocal).1.symm, (hstarA _ hlocal).1.symm⟩
 52873  
 52874  theorem site_mark_tail_factorization (P : SiteProfile) (n : ℕ)
 52875      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 52876      (hA : A ∈ chainTailClosure P (n + 1)) :
 52877      omegaState P (siteMark P n * A) = (P.w n : ℂ) * omegaState P A := by
 52878    have he := expectation_bimodular n
 52879      (lastSiteMatrix n (Matrix.single (0 : Fin 2) 0 (1 : ℂ))) 1 A
 52880      (chain_tail_mem_factor _ hA)
 52881    simp only [towerPi_one, mul_one] at he
 52882    change towerExpectation P n (siteMark P n * A) =
 52883      siteMark P n * towerExpectation P n A at he
 52884    rw [← expectation_preserves_state n (siteMark P n * A), he,
 52885      tail_prefix_expectation_scalar n A hA, mul_smul_comm, mul_one]
 52886    change inner ℂ (hOmega P) (omegaState P A • siteMark P n (hOmega P)) = _
 52887    rw [inner_smul_right]
 52888    change omegaState P A * omegaState P (siteMark P n) = _
 52889    rw [siteMark_state, mul_comm]
 52890  
 52891  theorem site_zero_product_state_lt (P : SiteProfile) {n m : ℕ} (h : n < m) :
 52892      omegaState P (siteZeroProjection P n * siteZeroProjection P m) =
 52893        (P.w n : ℂ) * (P.w m : ℂ) := by
 52894    rw [site_zero_eq_site_mark, site_zero_eq_site_mark,
 52895      site_mark_tail_factorization P n (siteMark P m)
 52896        (site_mark_mem_tail P (n + 1) m (Nat.succ_le_of_lt h)), siteMark_state]
 52897  
 52898  theorem site_zero_product_state (P : SiteProfile) {n m : ℕ} (h : n ≠ m) :
 52899      omegaState P (siteZeroProjection P n * siteZeroProjection P m) =
 52900        (P.w n : ℂ) * (P.w m : ℂ) := by
 52901    rcases lt_or_gt_of_ne h with hlt | hgt
 52902    · exact site_zero_product_state_lt P hlt
 52903    · rw [(site_zero_commute P n m).eq, site_zero_product_state_lt P hgt, mul_comm]
 52904  
 52905  def centeredSiteVector (P : SiteProfile) (n : ℕ) : TowerHilbert P :=
 52906    siteZeroProjection P n (hOmega P) - (P.w n : ℂ) • hOmega P
 52907  
 52908  theorem site_zero_omega_inner (P : SiteProfile) (n : ℕ) :
 52909      inner ℂ (siteZeroProjection P n (hOmega P)) (hOmega P) = (P.w n : ℂ) := by
 52910    rw [site_zero_eq_site_mark]
 52911    have h := omega_product_inner (P := P) (siteMark P n) 1
 52912    simp only [mul_one, siteMark_star, one_apply_eq_self] at h
 52913    rw [← h, siteMark_state]
 52914  
 52915  theorem centered_site_omega_inner (P : SiteProfile) (n : ℕ) :
 52916      inner ℂ (hOmega P) (centeredSiteVector P n) = 0 := by
 52917    have he : inner ℂ (hOmega P) (siteZeroProjection P n (hOmega P)) = (P.w n : ℂ) :=
 52918      site_zero_state P n
 52919    simp only [centeredSiteVector, inner_sub_right, inner_smul_right,
 52920      he, hOmega_inner_self, mul_one, sub_self]
 52921  
 52922  theorem centered_site_inner_self (P : SiteProfile) (n : ℕ) :
 52923      inner ℂ (centeredSiteVector P n) (centeredSiteVector P n) =
 52924        ((P.w n * (1 - P.w n) : ℝ) : ℂ) := by
 52925    have hee : inner ℂ (siteZeroProjection P n (hOmega P))
 52926        (siteZeroProjection P n (hOmega P)) = (P.w n : ℂ) := by
 52927      rw [site_zero_eq_site_mark]
 52928      have h := omega_product_inner (P := P) (siteMark P n) (siteMark P n)
 52929      rw [siteMark_square, siteMark_star, siteMark_state] at h
 52930      exact h.symm
 52931    have heo := site_zero_omega_inner P n
 52932    have hoe : inner ℂ (hOmega P) (siteZeroProjection P n (hOmega P)) = (P.w n : ℂ) :=
 52933      site_zero_state P n
 52934    simp only [centeredSiteVector, inner_sub_left, inner_sub_right,
 52935      inner_smul_left, inner_smul_right, Complex.conj_ofReal,
 52936      hee, heo, hoe, hOmega_inner_self]
 52937    push_cast
 52938    ring
 52939  
 52940  theorem centered_site_inner_distinct (P : SiteProfile) {n m : ℕ} (h : n ≠ m) :
 52941      inner ℂ (centeredSiteVector P n) (centeredSiteVector P m) = 0 := by
 52942    have hem : inner ℂ (siteZeroProjection P n (hOmega P))
 52943        (siteZeroProjection P m (hOmega P)) = (P.w n : ℂ) * (P.w m : ℂ) := by
 52944      have hp := omega_product_inner (P := P)
 52945        (siteZeroProjection P n) (siteZeroProjection P m)
 52946      rw [(site_zero_projection P n).isSelfAdjoint.star_eq,
 52947        site_zero_product_state P h] at hp
 52948      exact hp.symm
 52949    have hno := site_zero_omega_inner P n
 52950    have hom : inner ℂ (hOmega P) (siteZeroProjection P m (hOmega P)) = (P.w m : ℂ) :=
 52951      site_zero_state P m
 52952    simp only [centeredSiteVector, inner_sub_left, inner_sub_right,
 52953      inner_smul_left, inner_smul_right, Complex.conj_ofReal,
 52954      hem, hno, hom, hOmega_inner_self]
 52955    ring
 52956  
 52957  theorem centered_site_norm_sq (P : SiteProfile) (n : ℕ) :
 52958      ‖centeredSiteVector P n‖ ^ 2 = P.w n * (1 - P.w n) := by
 52959    rw [norm_sq_eq_re_inner (𝕜 := ℂ), centered_site_inner_self]
 52960    rfl
 52961  
 52962  theorem centered_site_variance_pos (P : SiteProfile) (n : ℕ) :
 52963      0 < P.w n * (1 - P.w n) :=
 52964    mul_pos (P.pos n) (sub_pos.mpr (P.lt_one n))
 52965  
 52966  theorem centered_site_ne_zero (P : SiteProfile) (n : ℕ) :
 52967      centeredSiteVector P n ≠ 0 := by
 52968    intro h
 52969    have hn := centered_site_norm_sq P n
 52970    rw [h, norm_zero, zero_pow (by decide : 2 ≠ 0)] at hn
 52971    have hp := centered_site_variance_pos P n
 52972    linarith
 52973  
 52974  #print axioms site_zero_eq_site_mark
 52975  #print axioms site_zero_state
 52976  #print axioms site_mark_mem_tail
 52977  #print axioms site_mark_tail_factorization
 52978  #print axioms site_zero_product_state_lt
 52979  #print axioms site_zero_product_state
 52980  #print axioms centeredSiteVector
 52981  #print axioms site_zero_omega_inner
 52982  #print axioms centered_site_omega_inner
 52983  #print axioms centered_site_inner_self
 52984  #print axioms centered_site_inner_distinct
 52985  #print axioms centered_site_norm_sq
 52986  #print axioms centered_site_variance_pos
 52987  #print axioms centered_site_ne_zero
 52988  end
 52989  end ChatgptAudit.Angular034
 52990  ''',
 52991      # ===== v324: ENTREGA 033 DA BANCADA CHATGPT (06/09/2026) — 3 pedras =====
 52992      # 033: DENSIDADE CENTRALIZANTE, logaritmo genuino e unico, potencia imaginaria limitada = cociclo, estado da
 52993      # densidade e UNICIDADE no fator; identificacao de Connes = Hiai 9.4(2) [KNOWN/DERIVED], nao teorema novo.
 52994      # REGRA 3 de transposicao: instancias locais anonimas nomeadas (colisao de nome automatico no ROOT).
 52995      # [REAL/INPUT/OPEN]: familia comutante especificada; Pedersen-Takesaki geral, area, gravidade geral NAO pagos.
 52996      # Auditoria: hashes 100%; auditor exit 0; recompilacao independente 3/3 trio (apos regra 3); guarda.
 52997      "TGLExt/CentralizerDensity.lean":
 52998  r'''-- ---------------------------------------------------------------------
 52999  -- PEDRA DA BANCADA CHATGPT — ENTREGA_033 (06/09/2026), transposta em 06/09/2026
 53000  -- Lote 033: DENSIDADE CENTRALIZANTE, logaritmo e cociclo canonico — a algebra do centralizador de omega
 53001  --   definida sem o fluxo (fechada, soma, produto, exponencial); L, R, H e u no centralizador; densidade
 53002  --   positiva, auto-adjunta, invertivel, no fator e NORMALIZADA; logaritmo genuino e unico (CFC.log_exp);
 53003  --   potencia imaginaria limitada = cociclo, unitaria; estado da densidade e UNICIDADE da densidade no fator
 53004  --   (H, K no fator; sem supor positividade das concorrentes); controle da leitura angular (par no tempo;
 53005  --   estado de referencia invariante pelo cociclo). Estatuto [REAL / KNOWN / DERIVED / INPUT / OPEN]:
 53006  --   a identificacao de Connes e especializacao explicita de Hiai 9.4(2) [KNOWN/DERIVED], nao teorema novo
 53007  --   do kernel; Pedersen-Takesaki geral, area, retorno estabilizante e gravidade geral NAO pagos.
 53008  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10; manifesto 265/265; auditor exit 0;
 53009  --   recompilacao INDEPENDENTE 3/3 apos a REGRA 3, axiomas no trio; guarda de colisao; enunciados lidos.
 53010  -- TRANSPOSICAO: cabecalho + prefixo TGLExt. + REGRA 3 (instancias LOCAIS anonimas nomeadas
 53011  --   inst_<Modulo>_<k>): Lean gerava o MESMO nome automatico (Density033.instNormedAlgebraRat...) em
 53012  --   CentralizerDensity e LikelihoodDensityLog e o ROOT nao os importa juntos; so o NOME da declaracao muda,
 53013  --   nenhuma prova. Os oleans da bancada traziam sufixos de arquivo que um compilador limpo nao gera
 53014  --   (ambiente da bancada com oleans reaproveitados) — ORDEM_008 pede instancias NOMEADAS daqui em diante.
 53015  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53016  -- ---------------------------------------------------------------------
 53017  import TGLExt.SummableLikelihoodGenerator
 53018  import TGLExt.LikelihoodCocycle
 53019  
 53020  set_option autoImplicit false
 53021  set_option maxHeartbeats 1400000
 53022  
 53023  namespace ChatgptAudit.Density033
 53024  open Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 53025    ChatgptAudit.Response028 ChatgptAudit.Thermal025
 53026  noncomputable section
 53027  
 53028  local instance inst_CentralizerDensity_1 (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 53029    NormedAlgebra.restrictScalars ℚ ℂ _
 53030  
 53031  local instance inst_CentralizerDensity_2 (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 53032    IsScalarTower.restrictScalars ℚ ℂ _
 53033  
 53034  theorem omega_state_add (P : SiteProfile)
 53035      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 53036      omegaState P (A+B)=omegaState P A+omegaState P B := by
 53037    simp only [omegaState,_root_.add_apply,inner_add_right]
 53038  
 53039  theorem omega_state_smul (P : SiteProfile) (c : ℂ)
 53040      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 53041      omegaState P (c • A)=c*omegaState P A := by
 53042    simp only [omegaState,_root_.smul_apply,inner_smul_right]
 53043  
 53044  theorem omega_centralizer_zero (P : SiteProfile) :
 53045      (0 : TowerHilbert P →L[ℂ] TowerHilbert P)∈omegaCentralizer P := by
 53046    refine ⟨(theFactorObject P).zero_mem,?_⟩
 53047    intro B _
 53048    simp
 53049  
 53050  theorem omega_centralizer_one (P : SiteProfile) :
 53051      (1 : TowerHilbert P →L[ℂ] TowerHilbert P)∈omegaCentralizer P := by
 53052    refine ⟨(theFactorObject P).one_mem,?_⟩
 53053    intro B _
 53054    simp
 53055  
 53056  theorem omega_centralizer_add (P : SiteProfile)
 53057      {A C : TowerHilbert P →L[ℂ] TowerHilbert P}
 53058      (hA : A∈omegaCentralizer P) (hC : C∈omegaCentralizer P) :
 53059      A+C∈omegaCentralizer P := by
 53060    refine ⟨(theFactorObject P).add_mem hA.1 hC.1,?_⟩
 53061    intro B hB
 53062    rw [add_mul,mul_add,omega_state_add,omega_state_add,hA.2 B hB,hC.2 B hB]
 53063  
 53064  theorem omega_centralizer_smul (P : SiteProfile) (c : ℂ)
 53065      {A : TowerHilbert P →L[ℂ] TowerHilbert P} (hA : A∈omegaCentralizer P) :
 53066      c • A∈omegaCentralizer P := by
 53067    refine ⟨(theFactorObject P).toStarSubalgebra.smul_mem hA.1 c,?_⟩
 53068    intro B hB
 53069    rw [smul_mul_assoc,mul_smul_comm,omega_state_smul,omega_state_smul,hA.2 B hB]
 53070  
 53071  theorem omega_centralizer_mul (P : SiteProfile)
 53072      {A C : TowerHilbert P →L[ℂ] TowerHilbert P}
 53073      (hA : A∈omegaCentralizer P) (hC : C∈omegaCentralizer P) :
 53074      A*C∈omegaCentralizer P := by
 53075    refine ⟨(theFactorObject P).mul_mem hA.1 hC.1,?_⟩
 53076    intro B hB
 53077    calc
 53078      omegaState P ((A*C)*B)=omegaState P (A*(C*B)) := by rw [mul_assoc]
 53079      _=omegaState P ((C*B)*A) :=
 53080        hA.2 (C*B) ((theFactorObject P).mul_mem hC.1 hB)
 53081      _=omegaState P (C*(B*A)) := by rw [mul_assoc]
 53082      _=omegaState P ((B*A)*C) :=
 53083        hC.2 (B*A) ((theFactorObject P).mul_mem hB hA.1)
 53084      _=omegaState P (B*(A*C)) := by rw [mul_assoc]
 53085  
 53086  def omegaCentralizerAlgebra (P : SiteProfile) :
 53087      Subalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) where
 53088    carrier := omegaCentralizer P
 53089    zero_mem' := omega_centralizer_zero P
 53090    one_mem' := omega_centralizer_one P
 53091    add_mem' := by
 53092      intro A C hA hC
 53093      exact omega_centralizer_add P hA hC
 53094    mul_mem' := by
 53095      intro A C hA hC
 53096      exact omega_centralizer_mul P hA hC
 53097    algebraMap_mem' := by
 53098      intro c
 53099      rw [Algebra.algebraMap_eq_smul_one]
 53100      exact omega_centralizer_smul P c (omega_centralizer_one P)
 53101  
 53102  theorem omega_centralizer_algebra_membership (P : SiteProfile)
 53103      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 53104      A∈omegaCentralizerAlgebra P ↔
 53105        A∈theFactorObject P ∧ ∀ B∈theFactorObject P, omegaState P (A*B)=omegaState P (B*A) :=
 53106    Iff.rfl
 53107  
 53108  theorem omega_centralizer_algebra_closed (P : SiteProfile) :
 53109      IsClosed (omegaCentralizerAlgebra P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 53110    centralizer_norm_closed P
 53111  
 53112  theorem omega_centralizer_exp_mem (P : SiteProfile)
 53113      {A : TowerHilbert P →L[ℂ] TowerHilbert P} (hA : A∈omegaCentralizer P) :
 53114      NormedSpace.exp A∈omegaCentralizer P :=
 53115    NormedSpace.exp_mem (R := ℂ) (s := omegaCentralizerAlgebra P)
 53116      (omega_centralizer_algebra_closed P) hA
 53117  
 53118  theorem likelihood_term_mem_centralizer (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 53119      likelihoodTerm b t n∈omegaCentralizer thirdThermalReference :=
 53120    site_likelihood_mem_centralizer thirdThermalReference n (b.value n*regularParameter t)
 53121  
 53122  theorem likelihood_prefix_mem_centralizer (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 53123      likelihoodPrefix b t N∈omegaCentralizer thirdThermalReference := by
 53124    change (∑ n∈Finset.range (N+1), likelihoodTerm b t n)∈
 53125      omegaCentralizerAlgebra thirdThermalReference
 53126    exact sum_mem (fun n _ => likelihood_term_mem_centralizer b t n)
 53127  
 53128  theorem likelihood_generator_mem_centralizer (b : SummableAmplitude) (t : ℝ) :
 53129      likelihoodGenerator b t∈omegaCentralizer thirdThermalReference :=
 53130    (centralizer_norm_closed thirdThermalReference).mem_of_tendsto
 53131      (likelihood_prefix_tendsto b t)
 53132      (Filter.Eventually.of_forall (fun N => likelihood_prefix_mem_centralizer b t N))
 53133  
 53134  theorem likelihood_filter_mem_centralizer (b : SummableAmplitude) (t : ℝ) :
 53135      likelihoodFilter b t∈omegaCentralizer thirdThermalReference :=
 53136    omega_centralizer_exp_mem thirdThermalReference
 53137      (omega_centralizer_smul thirdThermalReference (1/2 : ℂ)
 53138        (likelihood_generator_mem_centralizer b t))
 53139  
 53140  theorem likelihood_density_mem_centralizer (b : SummableAmplitude) (t : ℝ) :
 53141      NormedSpace.exp (likelihoodGenerator b t)∈omegaCentralizer thirdThermalReference :=
 53142    omega_centralizer_exp_mem thirdThermalReference (likelihood_generator_mem_centralizer b t)
 53143  
 53144  theorem likelihood_cocycle_mem_centralizer (b : SummableAmplitude) (t s : ℝ) :
 53145      likelihoodCocycle b t s∈omegaCentralizer thirdThermalReference :=
 53146    omega_centralizer_exp_mem thirdThermalReference
 53147      (omega_centralizer_smul thirdThermalReference ((s : ℂ)*Complex.I)
 53148        (likelihood_generator_mem_centralizer b t))
 53149  
 53150  #print axioms omega_state_add
 53151  #print axioms omega_state_smul
 53152  #print axioms omega_centralizer_zero
 53153  #print axioms omega_centralizer_one
 53154  #print axioms omega_centralizer_add
 53155  #print axioms omega_centralizer_smul
 53156  #print axioms omega_centralizer_mul
 53157  #print axioms omegaCentralizerAlgebra
 53158  #print axioms omega_centralizer_algebra_membership
 53159  #print axioms omega_centralizer_algebra_closed
 53160  #print axioms omega_centralizer_exp_mem
 53161  #print axioms likelihood_term_mem_centralizer
 53162  #print axioms likelihood_prefix_mem_centralizer
 53163  #print axioms likelihood_generator_mem_centralizer
 53164  #print axioms likelihood_filter_mem_centralizer
 53165  #print axioms likelihood_density_mem_centralizer
 53166  #print axioms likelihood_cocycle_mem_centralizer
 53167  
 53168  end
 53169  end ChatgptAudit.Density033
 53170  ''',
 53171      "TGLExt/DensityStateUniqueness.lean":
 53172  r'''-- ---------------------------------------------------------------------
 53173  -- PEDRA DA BANCADA CHATGPT — ENTREGA_033 (06/09/2026), transposta em 06/09/2026
 53174  -- Lote 033: DENSIDADE CENTRALIZANTE, logaritmo e cociclo canonico — a algebra do centralizador de omega
 53175  --   definida sem o fluxo (fechada, soma, produto, exponencial); L, R, H e u no centralizador; densidade
 53176  --   positiva, auto-adjunta, invertivel, no fator e NORMALIZADA; logaritmo genuino e unico (CFC.log_exp);
 53177  --   potencia imaginaria limitada = cociclo, unitaria; estado da densidade e UNICIDADE da densidade no fator
 53178  --   (H, K no fator; sem supor positividade das concorrentes); controle da leitura angular (par no tempo;
 53179  --   estado de referencia invariante pelo cociclo). Estatuto [REAL / KNOWN / DERIVED / INPUT / OPEN]:
 53180  --   a identificacao de Connes e especializacao explicita de Hiai 9.4(2) [KNOWN/DERIVED], nao teorema novo
 53181  --   do kernel; Pedersen-Takesaki geral, area, retorno estabilizante e gravidade geral NAO pagos.
 53182  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10; manifesto 265/265; auditor exit 0;
 53183  --   recompilacao INDEPENDENTE 3/3 apos a REGRA 3, axiomas no trio; guarda de colisao; enunciados lidos.
 53184  -- TRANSPOSICAO: cabecalho + prefixo TGLExt. + REGRA 3 (instancias LOCAIS anonimas nomeadas
 53185  --   inst_<Modulo>_<k>): Lean gerava o MESMO nome automatico (Density033.instNormedAlgebraRat...) em
 53186  --   CentralizerDensity e LikelihoodDensityLog e o ROOT nao os importa juntos; so o NOME da declaracao muda,
 53187  --   nenhuma prova. Os oleans da bancada traziam sufixos de arquivo que um compilador limpo nao gera
 53188  --   (ambiente da bancada com oleans reaproveitados) — ORDEM_008 pede instancias NOMEADAS daqui em diante.
 53189  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53190  -- ---------------------------------------------------------------------
 53191  import TGLExt.LikelihoodDensityLog
 53192  import TGLExt.CentralizerDensity
 53193  
 53194  set_option autoImplicit false
 53195  set_option maxHeartbeats 400000
 53196  namespace ChatgptAudit.Density033
 53197  open TGLExt ChatgptAudit ChatgptAudit.Cocycle030 ChatgptAudit.Response028
 53198    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 53199  noncomputable section
 53200  
 53201  /-- A faithful vector state distinguishes all left densities in the factor. -/
 53202  theorem factor_density_state_unique {P : SiteProfile}
 53203      {H K : TowerHilbert P →L[ℂ] TowerHilbert P}
 53204      (hH : H ∈ theFactorObject P) (hK : K ∈ theFactorObject P)
 53205      (heq : ∀ A ∈ theFactorObject P, omegaState P (H*A)=omegaState P (K*A)) :
 53206      H=K := by
 53207    have hD : H-K ∈ theFactorObject P := (theFactorObject P).sub_mem hH hK
 53208    have hDstar : star (H-K) ∈ theFactorObject P :=
 53209      star_mem hD
 53210    have hz : omegaState P ((H-K)*star (H-K))=0 := by
 53211      rw [sub_mul,omegaState_sub,heq _ hDstar,sub_self]
 53212    have hzstar : star (H-K)=0 := omega_definite hDstar (by
 53213      simpa only [star_star] using hz)
 53214    have hzero : H-K=0 := by
 53215      simpa only [star_star,star_zero] using congrArg star hzstar
 53216    exact sub_eq_zero.mp hzero
 53217  
 53218  /-- The prepared state is represented by the left likelihood density. -/
 53219  theorem likelihood_density_state_left (b : SummableAmplitude) (t : ℝ)
 53220      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 53221      (hA : A ∈ theFactorObject thirdThermalReference) :
 53222      amplitudeState b t A=omegaState thirdThermalReference (likelihoodDensity b t*A) := by
 53223    have hR := likelihood_filter_mem_centralizer b t
 53224    rw [likelihood_filter_state b t A]
 53225    change omegaState thirdThermalReference
 53226        (likelihoodFilter b t*A*likelihoodFilter b t)=
 53227      omegaState thirdThermalReference (NormedSpace.exp (likelihoodGenerator b t)*A)
 53228    calc
 53229      omegaState thirdThermalReference (likelihoodFilter b t*A*likelihoodFilter b t)=
 53230          omegaState thirdThermalReference (likelihoodFilter b t*(likelihoodFilter b t*A)) :=
 53231        (hR.2 (likelihoodFilter b t*A)
 53232          ((theFactorObject thirdThermalReference).mul_mem hR.1 hA)).symm
 53233      _ = omegaState thirdThermalReference (NormedSpace.exp (likelihoodGenerator b t)*A) := by
 53234        rw [←mul_assoc,likelihood_filter_square]
 53235  
 53236  /-- Centralization also puts the likelihood density on the right. -/
 53237  theorem likelihood_density_state_right (b : SummableAmplitude) (t : ℝ)
 53238      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 53239      (hA : A ∈ theFactorObject thirdThermalReference) :
 53240      amplitudeState b t A=omegaState thirdThermalReference (A*likelihoodDensity b t) := by
 53241    have hR := likelihood_filter_mem_centralizer b t
 53242    rw [likelihood_filter_state b t A]
 53243    change omegaState thirdThermalReference
 53244        (likelihoodFilter b t*A*likelihoodFilter b t)=
 53245      omegaState thirdThermalReference (A*NormedSpace.exp (likelihoodGenerator b t))
 53246    calc
 53247      omegaState thirdThermalReference (likelihoodFilter b t*A*likelihoodFilter b t)=
 53248          omegaState thirdThermalReference (likelihoodFilter b t*(A*likelihoodFilter b t)) := by
 53249        rw [mul_assoc]
 53250      _ = omegaState thirdThermalReference ((A*likelihoodFilter b t)*likelihoodFilter b t) :=
 53251        hR.2 (A*likelihoodFilter b t)
 53252          ((theFactorObject thirdThermalReference).mul_mem hA hR.1)
 53253      _ = omegaState thirdThermalReference (A*NormedSpace.exp (likelihoodGenerator b t)) := by
 53254        rw [mul_assoc,likelihood_filter_square]
 53255  
 53256  /-- No other factor element represents the prepared state by left multiplication. -/
 53257  theorem likelihood_density_state_unique (b : SummableAmplitude) (t : ℝ)
 53258      (H : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 53259      (hH : H ∈ theFactorObject thirdThermalReference)
 53260      (hstate : ∀ A ∈ theFactorObject thirdThermalReference,
 53261        amplitudeState b t A=omegaState thirdThermalReference (H*A)) :
 53262      H=likelihoodDensity b t := by
 53263    apply factor_density_state_unique hH (likelihood_density_mem_factor b t)
 53264    intro A hA
 53265    exact (hstate A hA).symm.trans (likelihood_density_state_left b t A hA)
 53266  
 53267  /-- A centralizing likelihood cocycle preserves the reference state on the factor. -/
 53268  theorem reference_state_cocycle_invariant (b : SummableAmplitude) (t s : ℝ)
 53269      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 53270      (hA : A ∈ theFactorObject thirdThermalReference) :
 53271      omegaState thirdThermalReference
 53272        (star (likelihoodCocycle b t s)*A*likelihoodCocycle b t s)=
 53273          omegaState thirdThermalReference A := by
 53274    have hU := likelihood_cocycle_mem_centralizer b t s
 53275    have hUstar : star (likelihoodCocycle b t s)∈theFactorObject thirdThermalReference := by
 53276      rw [likelihood_cocycle_star]
 53277      exact likelihood_cocycle_mem_factor b t (-s)
 53278    calc
 53279      omegaState thirdThermalReference
 53280          (star (likelihoodCocycle b t s)*A*likelihoodCocycle b t s)=
 53281        omegaState thirdThermalReference
 53282          (likelihoodCocycle b t s*(star (likelihoodCocycle b t s)*A)) :=
 53283        (hU.2 (star (likelihoodCocycle b t s)*A)
 53284          ((theFactorObject thirdThermalReference).mul_mem
 53285            hUstar hA)).symm
 53286      _ = omegaState thirdThermalReference A := by
 53287        rw [←mul_assoc,likelihood_cocycle_star,likelihood_cocycle_inverse,one_mul]
 53288  
 53289  #print axioms reference_state_cocycle_invariant
 53290  #print axioms factor_density_state_unique
 53291  #print axioms likelihood_density_state_left
 53292  #print axioms likelihood_density_state_right
 53293  #print axioms likelihood_density_state_unique
 53294  
 53295  end
 53296  end ChatgptAudit.Density033
 53297  ''',
 53298      "TGLExt/LikelihoodDensityLog.lean":
 53299  r'''-- ---------------------------------------------------------------------
 53300  -- PEDRA DA BANCADA CHATGPT — ENTREGA_033 (06/09/2026), transposta em 06/09/2026
 53301  -- Lote 033: DENSIDADE CENTRALIZANTE, logaritmo e cociclo canonico — a algebra do centralizador de omega
 53302  --   definida sem o fluxo (fechada, soma, produto, exponencial); L, R, H e u no centralizador; densidade
 53303  --   positiva, auto-adjunta, invertivel, no fator e NORMALIZADA; logaritmo genuino e unico (CFC.log_exp);
 53304  --   potencia imaginaria limitada = cociclo, unitaria; estado da densidade e UNICIDADE da densidade no fator
 53305  --   (H, K no fator; sem supor positividade das concorrentes); controle da leitura angular (par no tempo;
 53306  --   estado de referencia invariante pelo cociclo). Estatuto [REAL / KNOWN / DERIVED / INPUT / OPEN]:
 53307  --   a identificacao de Connes e especializacao explicita de Hiai 9.4(2) [KNOWN/DERIVED], nao teorema novo
 53308  --   do kernel; Pedersen-Takesaki geral, area, retorno estabilizante e gravidade geral NAO pagos.
 53309  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10; manifesto 265/265; auditor exit 0;
 53310  --   recompilacao INDEPENDENTE 3/3 apos a REGRA 3, axiomas no trio; guarda de colisao; enunciados lidos.
 53311  -- TRANSPOSICAO: cabecalho + prefixo TGLExt. + REGRA 3 (instancias LOCAIS anonimas nomeadas
 53312  --   inst_<Modulo>_<k>): Lean gerava o MESMO nome automatico (Density033.instNormedAlgebraRat...) em
 53313  --   CentralizerDensity e LikelihoodDensityLog e o ROOT nao os importa juntos; so o NOME da declaracao muda,
 53314  --   nenhuma prova. Os oleans da bancada traziam sufixos de arquivo que um compilador limpo nao gera
 53315  --   (ambiente da bancada com oleans reaproveitados) — ORDEM_008 pede instancias NOMEADAS daqui em diante.
 53316  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53317  -- ---------------------------------------------------------------------
 53318  import TGLExt.RelativeModularProduct
 53319  import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.ExpLog.Basic
 53320  import Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap
 53321  
 53322  set_option autoImplicit false
 53323  set_option maxHeartbeats 1200000
 53324  namespace ChatgptAudit.Density033
 53325  open Filter Topology Set TGLExt ChatgptAudit.Cocycle030 ChatgptAudit.Response028
 53326    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 53327  noncomputable section
 53328  
 53329  local instance inst_LikelihoodDensityLog_1 (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 53330    NormedAlgebra.restrictScalars ℚ ℂ _
 53331  
 53332  def likelihoodDensity (b : SummableAmplitude) (t : ℝ) :
 53333      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 53334    NormedSpace.exp (likelihoodGenerator b t)
 53335  
 53336  def boundedDensityPower (b : SummableAmplitude) (t s : ℝ) :
 53337      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 53338    NormedSpace.exp (((s : ℂ)*Complex.I) • CFC.log (likelihoodDensity b t))
 53339  
 53340  theorem likelihood_density_square (b : SummableAmplitude) (t : ℝ) :
 53341      likelihoodDensity b t=likelihoodFilter b t*likelihoodFilter b t :=
 53342    (likelihood_filter_square b t).symm
 53343  
 53344  theorem likelihood_density_positive (b : SummableAmplitude) (t : ℝ) :
 53345      (likelihoodDensity b t).IsPositive := by
 53346    rw [likelihood_density_square]
 53347    have h := ContinuousLinearMap.isPositive_adjoint_comp_self (likelihoodFilter b t)
 53348    change (star (likelihoodFilter b t)*likelihoodFilter b t).IsPositive at h
 53349    rwa [(likelihood_filter_selfadjoint b t).star_eq] at h
 53350  
 53351  theorem likelihood_density_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 53352      IsSelfAdjoint (likelihoodDensity b t) := by
 53353    change star (NormedSpace.exp (likelihoodGenerator b t))=_
 53354    rw [NormedSpace.star_exp,(likelihood_generator_selfadjoint b t).star_eq]
 53355    rfl
 53356  
 53357  theorem likelihood_density_invertible (b : SummableAmplitude) (t : ℝ) :
 53358      IsUnit (likelihoodDensity b t) := NormedSpace.isUnit_exp _
 53359  
 53360  theorem likelihood_density_mem_factor (b : SummableAmplitude) (t : ℝ) :
 53361      likelihoodDensity b t∈theFactorObject thirdThermalReference := by
 53362    rw [likelihood_density_square]
 53363    exact (theFactorObject thirdThermalReference).mul_mem
 53364      (likelihood_filter_mem_factor b t) (likelihood_filter_mem_factor b t)
 53365  
 53366  theorem likelihood_density_normalized (b : SummableAmplitude) (t : ℝ) :
 53367      omegaState thirdThermalReference (likelihoodDensity b t)=1 :=
 53368    likelihood_exponential_normalized b t
 53369  
 53370  theorem likelihood_density_log (b : SummableAmplitude) (t : ℝ) :
 53371      CFC.log (likelihoodDensity b t)=likelihoodGenerator b t :=
 53372    CFC.log_exp (likelihoodGenerator b t) (likelihood_generator_selfadjoint b t)
 53373  
 53374  theorem likelihood_filter_log (b : SummableAmplitude) (t : ℝ) :
 53375      CFC.log (likelihoodFilter b t)=(1/2 : ℂ) • likelihoodGenerator b t := by
 53376    apply CFC.log_exp
 53377    change star ((1/2 : ℂ) • likelihoodGenerator b t)=_
 53378    simp [star_smul,(likelihood_generator_selfadjoint b t).star_eq]
 53379  
 53380  theorem likelihood_density_log_unique (b : SummableAmplitude) (t : ℝ)
 53381      (K : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 53382      (hK : IsSelfAdjoint K) (he : NormedSpace.exp K=likelihoodDensity b t) :
 53383      K=likelihoodGenerator b t := by
 53384    calc
 53385      K=CFC.log (NormedSpace.exp K) := (CFC.log_exp K hK).symm
 53386      _=CFC.log (likelihoodDensity b t) := congrArg CFC.log he
 53387      _=likelihoodGenerator b t := likelihood_density_log b t
 53388  
 53389  theorem bounded_density_power_eq_cocycle (b : SummableAmplitude) (t s : ℝ) :
 53390      boundedDensityPower b t s=likelihoodCocycle b t s := by
 53391    simp only [boundedDensityPower,likelihood_density_log,likelihoodCocycle]
 53392  
 53393  theorem bounded_density_power_unitary (b : SummableAmplitude) (t s : ℝ) :
 53394      boundedDensityPower b t s∈unitary _ := by
 53395    rw [bounded_density_power_eq_cocycle]
 53396    exact likelihood_cocycle_unitary b t s
 53397  
 53398  theorem likelihood_density_reference (b : SummableAmplitude) :
 53399      likelihoodDensity b 0=1 := by
 53400    simp [likelihoodDensity,likelihood_generator_zero]
 53401  
 53402  theorem phase_quadratic_time_even (b : SummableAmplitude) (t s : ℝ) :
 53403      phaseQuadratic b t (-s)=phaseQuadratic b t s := by
 53404    simp only [phase_quadratic_formula,likelihood_cocycle_star,neg_neg]
 53405    abel
 53406  
 53407  #print axioms likelihoodDensity
 53408  #print axioms boundedDensityPower
 53409  #print axioms likelihood_density_square
````
