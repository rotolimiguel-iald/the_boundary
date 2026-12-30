<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 31 de 542 · reading edition, part 31 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 36.973 a 38.338 do um.py; bytes [2223363, 2293781) da fonte (o original exato desta faixa: `curl -L -r 2223363-2293780 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0030.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0032.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0031.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 36973  /-- Pointwise Ricci--matter matching retains a curvature variation term. -/
 36974  theorem optical_volterra_balance_matched (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I)
 36975      (h0 : 0 ∈ I) (A theta R F Q : ℝ → ℝ) (K : ℝ)
 36976      (hR : ContinuousOn R I) (hF : ContinuousOn F I)
 36977      (hA : ∀ s ∈ I, HasDerivAt A (A s * theta s) s)
 36978      (htheta : ∀ s ∈ I, HasDerivAt theta (-R s - F s) s)
 36979      (htheta0 : theta 0 = 0)
 36980      (hQ : ∀ s ∈ I, HasDerivAt Q (-K * s * R s * A s) s)
 36981      (hQ0 : Q 0 = 0) (t : ℝ) (ht : t ∈ I) :
 36982      Q t - K * (A t - A 0) =
 36983        K * ∫ s in 0..t, A s * (opticalPrimitive F s + opticalCurvatureDrift R s) := by
 36984    simpa only [opticalCurvatureDrift, add_sub_assoc] using
 36985      optical_volterra_balance I ho hI h0 A theta R F R Q K
 36986        hR hF hR hA htheta htheta0 hQ hQ0 t ht
 36987  
 36988  /-- Constant Ricci matching removes the drift, leaving the independently defined correction. -/
 36989  theorem optical_volterra_balance_constant (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I)
 36990      (h0 : 0 ∈ I) (A theta F Q : ℝ → ℝ) (K r : ℝ)
 36991      (hF : ContinuousOn F I)
 36992      (hA : ∀ s ∈ I, HasDerivAt A (A s * theta s) s)
 36993      (htheta : ∀ s ∈ I, HasDerivAt theta (-r - F s) s)
 36994      (htheta0 : theta 0 = 0)
 36995      (hQ : ∀ s ∈ I, HasDerivAt Q (-K * s * r * A s) s)
 36996      (hQ0 : Q 0 = 0) (t : ℝ) (ht : t ∈ I) :
 36997      Q t - K * (A t - A 0) = K * opticalVolterraCorrection A F t := by
 36998    have h := optical_volterra_balance I ho hI h0 A theta (fun _ => r) F
 36999      (fun _ => r) Q K continuousOn_const hF continuousOn_const
 37000      hA htheta htheta0 hQ hQ0 t ht
 37001    simpa only [optical_primitive_const, add_sub_cancel_right, opticalVolterraCorrection] using h
 37002  
 37003  theorem optical_volterra_correction_zero (A F : ℝ → ℝ) :
 37004      opticalVolterraCorrection A F 0 = 0 := by
 37005    simp [opticalVolterraCorrection]
 37006  
 37007  /-- The double orientation makes the correction nonnegative on both sides of zero. -/
 37008  theorem optical_volterra_correction_nonneg (I : Set ℝ) (hI : Convex ℝ I)
 37009      (h0 : 0 ∈ I) (A F : ℝ → ℝ)
 37010      (hA : ∀ s ∈ I, 0 ≤ A s) (hF : ∀ s ∈ I, 0 ≤ F s)
 37011      (t : ℝ) (ht : t ∈ I) : 0 ≤ opticalVolterraCorrection A F t := by
 37012    by_cases hpos : 0 ≤ t
 37013    · apply intervalIntegral.integral_nonneg hpos
 37014      intro s hs
 37015      have hsI : s ∈ I := hI.ordConnected.uIcc_subset h0 ht
 37016        (by simpa only [uIcc_of_le hpos] using hs)
 37017      apply mul_nonneg (hA s hsI)
 37018      apply intervalIntegral.integral_nonneg hs.1
 37019      intro u hu
 37020      exact hF u (hI.ordConnected.uIcc_subset h0 hsI
 37021        (by simpa only [uIcc_of_le hs.1] using hu))
 37022    · have hneg : t ≤ 0 := le_of_not_ge hpos
 37023      have hinner : ∀ s ∈ Icc t 0, opticalPrimitive F s ≤ 0 := by
 37024        intro s hs
 37025        have hsI : s ∈ I := hI.ordConnected.uIcc_subset ht h0
 37026          (by simpa only [uIcc_of_le hneg] using hs)
 37027        have hp : 0 ≤ ∫ u in s..0, F u := by
 37028          apply intervalIntegral.integral_nonneg hs.2
 37029          intro u hu
 37030          exact hF u (hI.ordConnected.uIcc_subset hsI h0
 37031            (by simpa only [uIcc_of_le hs.2] using hu))
 37032        unfold opticalPrimitive
 37033        rw [intervalIntegral.integral_symm]
 37034        exact neg_nonpos.mpr hp
 37035      have hout : 0 ≤ ∫ s in t..0, -(A s * opticalPrimitive F s) := by
 37036        apply intervalIntegral.integral_nonneg hneg
 37037        intro s hs
 37038        have hsI : s ∈ I := hI.ordConnected.uIcc_subset ht h0
 37039          (by simpa only [uIcc_of_le hneg] using hs)
 37040        exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (hA s hsI) (hinner s hs))
 37041      unfold opticalVolterraCorrection
 37042      rw [intervalIntegral.integral_symm]
 37043      simpa only [intervalIntegral.integral_neg] using hout
 37044  
 37045  theorem optical_scaled_correction_nonneg (I : Set ℝ) (hI : Convex ℝ I)
 37046      (h0 : 0 ∈ I) (A F : ℝ → ℝ)
 37047      (hA : ∀ s ∈ I, 0 ≤ A s) (hF : ∀ s ∈ I, 0 ≤ F s)
 37048      (K : ℝ) (hK : 0 ≤ K) (t : ℝ) (ht : t ∈ I) :
 37049      0 ≤ K * opticalVolterraCorrection A F t :=
 37050    mul_nonneg hK (optical_volterra_correction_nonneg I hI h0 A F hA hF t ht)
 37051  
 37052  #print axioms opticalPrimitive
 37053  #print axioms opticalVolterraCorrection
 37054  #print axioms opticalCurvatureDrift
 37055  #print axioms optical_primitive_zero
 37056  #print axioms optical_primitive_const
 37057  #print axioms optical_primitive_intervalIntegrable
 37058  #print axioms optical_primitive_hasDerivAt
 37059  #print axioms optical_primitive_continuousOn
 37060  #print axioms optical_expansion_integral
 37061  #print axioms optical_volterra_balance
 37062  #print axioms optical_volterra_balance_matched
 37063  #print axioms optical_volterra_balance_constant
 37064  #print axioms optical_volterra_correction_zero
 37065  #print axioms optical_volterra_correction_nonneg
 37066  #print axioms optical_scaled_correction_nonneg
 37067  
 37068  end
 37069  end ChatgptAudit.Optical051
 37070  ''',
 37071      "TGLExt/OpticalRiccatiInvariant.lean":
 37072  r'''-- ---------------------------------------------------------------------
 37073  -- PEDRA DA BANCADA CHATGPT — ENTREGA_051 (06-07/09/2026), transposta em 07/09/2026
 37074  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 37075  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 37076  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 37077  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 37078  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 37079  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 37080  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 37081  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 37082  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 37083  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 37084  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 37085  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 37086  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 37087  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 37088  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 37089  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 37090  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 37091  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 37092  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 37093  --     da area (9/10 vs 1377/1250 no 2o par).
 37094  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 37095  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 37096  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 37097  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 37098  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 37099  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 37100  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 37101  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 37102  -- ---------------------------------------------------------------------
 37103  import Mathlib.Analysis.Calculus.Deriv.Add
 37104  import Mathlib.LinearAlgebra.Matrix.Trace
 37105  import Mathlib.Tactic
 37106  
 37107  set_option autoImplicit false
 37108  
 37109  namespace ChatgptAudit.Optical051
 37110  open Matrix
 37111  noncomputable section
 37112  
 37113  /-- A symmetric optical endomorphism in an orthonormal two-dimensional screen. -/
 37114  def opticalScreenMatrix (x z y : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
 37115    !![x, z; z, y]
 37116  
 37117  def opticalScreenNormSq (x z y : ℝ) : ℝ := x ^ 2 + 2 * z ^ 2 + y ^ 2
 37118  
 37119  /-- Half the squared norm of the trace-free part, in the convention used here. -/
 37120  def opticalShearNormSq (x z y : ℝ) : ℝ := ((x - y) / 2) ^ 2 + z ^ 2
 37121  
 37122  /-- All three independent components of the symmetric matrix Riccati equation. -/
 37123  def opticalRiccatiSystem (x z y rxx rxy ryy : ℝ → ℝ) (t : ℝ) : Prop :=
 37124    HasDerivAt x (-(x t ^ 2 + z t ^ 2) - rxx t) t ∧
 37125    HasDerivAt z (-(x t * z t + z t * y t) - rxy t) t ∧
 37126    HasDerivAt y (-(z t ^ 2 + y t ^ 2) - ryy t) t
 37127  
 37128  theorem optical_screen_matrix_symmetric (x z y : ℝ) :
 37129      (opticalScreenMatrix x z y).transpose = opticalScreenMatrix x z y := by
 37130    ext i j
 37131    fin_cases i <;> fin_cases j <;> rfl
 37132  
 37133  theorem optical_screen_matrix_trace (x z y : ℝ) :
 37134      Matrix.trace (opticalScreenMatrix x z y) = x + y := by
 37135    simp [opticalScreenMatrix, Matrix.trace, Fin.sum_univ_two]
 37136  
 37137  theorem optical_screen_matrix_square_trace (x z y : ℝ) :
 37138      Matrix.trace (opticalScreenMatrix x z y * opticalScreenMatrix x z y) =
 37139        opticalScreenNormSq x z y := by
 37140    simp [opticalScreenMatrix, Matrix.trace, Fin.sum_univ_two,
 37141      opticalScreenNormSq]
 37142    ring
 37143  
 37144  theorem optical_screen_raychaudhuri_decomposition (x z y : ℝ) :
 37145      opticalScreenNormSq x z y = (x + y) ^ 2 / 2 + 2 * opticalShearNormSq x z y := by
 37146    unfold opticalScreenNormSq opticalShearNormSq
 37147    ring
 37148  
 37149  theorem optical_screen_norm_nonneg (x z y : ℝ) : 0 ≤ opticalScreenNormSq x z y := by
 37150    unfold opticalScreenNormSq
 37151    positivity
 37152  
 37153  theorem optical_screen_shear_nonneg (x z y : ℝ) : 0 ≤ opticalShearNormSq x z y := by
 37154    unfold opticalShearNormSq
 37155    positivity
 37156  
 37157  theorem optical_screen_norm_eq_zero (x z y : ℝ) :
 37158      opticalScreenNormSq x z y = 0 ↔ x = 0 ∧ z = 0 ∧ y = 0 := by
 37159    constructor
 37160    · intro h
 37161      unfold opticalScreenNormSq at h
 37162      have hx := sq_nonneg x
 37163      have hz := sq_nonneg z
 37164      have hy := sq_nonneg y
 37165      have hx0 : x ^ 2 = 0 := by nlinarith
 37166      have hz0 : z ^ 2 = 0 := by nlinarith
 37167      have hy0 : y ^ 2 = 0 := by nlinarith
 37168      exact ⟨sq_eq_zero_iff.mp hx0, sq_eq_zero_iff.mp hz0, sq_eq_zero_iff.mp hy0⟩
 37169    · rintro ⟨rfl, rfl, rfl⟩
 37170      norm_num [opticalScreenNormSq]
 37171  
 37172  /-- Trace is unchanged by an orthonormal rotation of screen coordinates. -/
 37173  theorem optical_rotated_trace (x z y c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
 37174      (c ^ 2 * x + 2 * c * s * z + s ^ 2 * y) +
 37175        (s ^ 2 * x - 2 * c * s * z + c ^ 2 * y) = x + y := by
 37176    calc
 37177      _ = (c ^ 2 + s ^ 2) * (x + y) := by ring
 37178      _ = x + y := by rw [hcs, one_mul]
 37179  
 37180  theorem optical_rotated_norm (x z y c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
 37181      opticalScreenNormSq
 37182        (c ^ 2 * x + 2 * c * s * z + s ^ 2 * y)
 37183        (c * s * (y - x) + (c ^ 2 - s ^ 2) * z)
 37184        (s ^ 2 * x - 2 * c * s * z + c ^ 2 * y) =
 37185        opticalScreenNormSq x z y := by
 37186    calc
 37187      _ = (c ^ 2 + s ^ 2) ^ 2 * opticalScreenNormSq x z y := by
 37188        unfold opticalScreenNormSq
 37189        ring
 37190      _ = opticalScreenNormSq x z y := by rw [hcs]; ring
 37191  
 37192  theorem optical_rotated_shear (x z y c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
 37193      opticalShearNormSq
 37194        (c ^ 2 * x + 2 * c * s * z + s ^ 2 * y)
 37195        (c * s * (y - x) + (c ^ 2 - s ^ 2) * z)
 37196        (s ^ 2 * x - 2 * c * s * z + c ^ 2 * y) =
 37197        opticalShearNormSq x z y := by
 37198    have hn := optical_rotated_norm x z y c s hcs
 37199    rw [optical_screen_raychaudhuri_decomposition,
 37200      optical_screen_raychaudhuri_decomposition, optical_rotated_trace x z y c s hcs] at hn
 37201    linarith
 37202  
 37203  /-- Taking the trace of the optical Riccati system yields Raychaudhuri's ODE. -/
 37204  theorem optical_riccati_trace (x z y rxx rxy ryy : ℝ → ℝ) (t : ℝ)
 37205      (h : opticalRiccatiSystem x z y rxx rxy ryy t) :
 37206      HasDerivAt (fun u => x u + y u)
 37207        (-(rxx t + ryy t) - opticalScreenNormSq (x t) (z t) (y t)) t := by
 37208    convert h.1.add h.2.2 using 1
 37209    all_goals first | rfl | (unfold opticalScreenNormSq; ring)
 37210  
 37211  theorem optical_riccati_raychaudhuri (x z y rxx rxy ryy : ℝ → ℝ) (t : ℝ)
 37212      (h : opticalRiccatiSystem x z y rxx rxy ryy t) :
 37213      HasDerivAt (fun u => x u + y u)
 37214        (-(rxx t + ryy t) - (x t + y t) ^ 2 / 2 -
 37215          2 * opticalShearNormSq (x t) (z t) (y t)) t := by
 37216    convert optical_riccati_trace x z y rxx rxy ryy t h using 1
 37217    all_goals first | rfl | (rw [optical_screen_raychaudhuri_decomposition]; ring)
 37218  
 37219  theorem optical_diagonal_distortion (x y : ℝ) :
 37220      opticalScreenNormSq x 0 y = x ^ 2 + y ^ 2 := by
 37221    simp [opticalScreenNormSq]
 37222  
 37223  #print axioms opticalScreenMatrix
 37224  #print axioms opticalScreenNormSq
 37225  #print axioms opticalShearNormSq
 37226  #print axioms opticalRiccatiSystem
 37227  #print axioms optical_screen_matrix_symmetric
 37228  #print axioms optical_screen_matrix_trace
 37229  #print axioms optical_screen_matrix_square_trace
 37230  #print axioms optical_screen_raychaudhuri_decomposition
 37231  #print axioms optical_screen_norm_nonneg
 37232  #print axioms optical_screen_shear_nonneg
 37233  #print axioms optical_screen_norm_eq_zero
 37234  #print axioms optical_rotated_trace
 37235  #print axioms optical_rotated_norm
 37236  #print axioms optical_rotated_shear
 37237  #print axioms optical_riccati_trace
 37238  #print axioms optical_riccati_raychaudhuri
 37239  #print axioms optical_diagonal_distortion
 37240  
 37241  end
 37242  end ChatgptAudit.Optical051
 37243  ''',
 37244      "TGLExt/OpticalFiniteBalance.lean":
 37245  r'''-- ---------------------------------------------------------------------
 37246  -- PEDRA DA BANCADA CHATGPT — ENTREGA_051 (06-07/09/2026), transposta em 07/09/2026
 37247  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 37248  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 37249  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 37250  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 37251  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 37252  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 37253  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 37254  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 37255  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 37256  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 37257  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 37258  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 37259  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 37260  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 37261  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 37262  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 37263  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 37264  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 37265  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 37266  --     da area (9/10 vs 1377/1250 no 2o par).
 37267  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 37268  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 37269  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 37270  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 37271  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 37272  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 37273  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 37274  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 37275  -- ---------------------------------------------------------------------
 37276  import TGLExt.OpticalVolterraBalance
 37277  import TGLExt.JacobiRiccatiProfile
 37278  import TGLExt.OpticalHeatClausius
 37279  import TGLExt.OpticalConstructedHeat
 37280  import Mathlib.Analysis.Calculus.Deriv.Abs
 37281  
 37282  set_option autoImplicit false
 37283  set_option maxHeartbeats 2500000
 37284  
 37285  namespace ChatgptAudit.Optical051
 37286  open Filter Set ChatgptAudit.Optical036 ChatgptAudit.Optical043 ChatgptAudit.Heat041
 37287  open scoped Topology
 37288  noncomputable section
 37289  
 37290  /-- Expansion of the two existing logarithmic Jacobi rates. -/
 37291  def opticalExpansion (a c t : ℝ) : ℝ :=
 37292    jacobiLogDerivative a t + jacobiLogDerivative c t
 37293  
 37294  /-- The quadratic optical distortion, defined without any heat or balance term. -/
 37295  def opticalDistortionSquared (a c t : ℝ) : ℝ :=
 37296    (jacobiLogDerivative a t)^2 + (jacobiLogDerivative c t)^2
 37297  
 37298  /-- A Volterra integral built solely from the geometric Jacobi area and optical rates. -/
 37299  def opticalAccumulatedCorrection (a c : ℝ) : ℝ → ℝ :=
 37300    opticalVolterraCorrection (geometricJacobiArea a c) (opticalDistortionSquared a c)
 37301  
 37302  theorem optical_distortion_nonneg (a c t : ℝ) : 0 ≤ opticalDistortionSquared a c t :=
 37303    add_nonneg (sq_nonneg _) (sq_nonneg _)
 37304  
 37305  theorem optical_expansion_zero (a c : ℝ) : opticalExpansion a c 0 = 0 := by
 37306    simp only [opticalExpansion, jacobi_log_derivative_zero, add_zero]
 37307  
 37308  theorem optical_expansion_derivative (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (t : ℝ)
 37309      (hna : jacobiOscillator a t≠0) (hnc : jacobiOscillator c t≠0) :
 37310      HasDerivAt (opticalExpansion a c)
 37311        (-(a+c)-opticalDistortionSquared a c t) t := by
 37312    have h := (jacobi_log_derivative_hasDerivAt a ha t hna).add
 37313      (jacobi_log_derivative_hasDerivAt c hc t hnc)
 37314    apply h.congr_deriv
 37315    dsimp [opticalDistortionSquared]
 37316    ring
 37317  
 37318  theorem optical_distortion_continuousOn (a c : ℝ) (I : Set ℝ)
 37319      (hn : ∀ t∈I, jacobiOscillator a t≠0 ∧ jacobiOscillator c t≠0) :
 37320      ContinuousOn (opticalDistortionSquared a c) I := by
 37321    intro t ht
 37322    have hA := (jacobi_log_derivative_contDiffAt a t (hn t ht).1).continuousAt
 37323    have hC := (jacobi_log_derivative_contDiffAt c t (hn t ht).2).continuousAt
 37324    exact ((hA.pow 2).add (hC.pow 2)).continuousWithinAt
 37325  
 37326  theorem optical_area_positive (a c t : ℝ)
 37327      (hna : jacobiOscillator a t≠0) (hnc : jacobiOscillator c t≠0) :
 37328      0 < geometricJacobiArea a c t := by
 37329    rw [geometric_jacobi_area_abs, abs_pos]
 37330    exact mul_ne_zero hna hnc
 37331  
 37332  /-- The area derivative is valid for either sign of the oriented Jacobi product. -/
 37333  theorem optical_area_derivative (a c t : ℝ)
 37334      (hna : jacobiOscillator a t≠0) (hnc : jacobiOscillator c t≠0) :
 37335      HasDerivAt (geometricJacobiArea a c)
 37336        (geometricJacobiArea a c t * opticalExpansion a c t) t := by
 37337    have hprod : HasDerivAt (opticalJacobiArea a c)
 37338        (opticalJacobiArea a c t * opticalExpansion a c t) t := by
 37339      have h := (jacobi_oscillator_hasDerivAt a t).mul
 37340        (jacobi_oscillator_hasDerivAt c t)
 37341      apply h.congr_deriv
 37342      change jacobiOscillatorVelocity a t * jacobiOscillator c t +
 37343        jacobiOscillator a t * jacobiOscillatorVelocity c t =
 37344        (jacobiOscillator a t * jacobiOscillator c t) *
 37345          (jacobiLogDerivative a t + jacobiLogDerivative c t)
 37346      rw [← jacobi_log_derivative_mul a t hna, ← jacobi_log_derivative_mul c t hnc]
 37347      ring
 37348    have hn : opticalJacobiArea a c t≠0 := mul_ne_zero hna hnc
 37349    rw [show geometricJacobiArea a c = (fun s => |opticalJacobiArea a c s|) from
 37350      funext (geometric_jacobi_area_abs a c)]
 37351    rcases hn.lt_or_gt with hneg | hpos
 37352    · have h := (hasDerivAt_abs_neg hneg).comp t hprod
 37353      apply h.congr_deriv
 37354      change (-1) * (opticalJacobiArea a c t * opticalExpansion a c t) =
 37355        |opticalJacobiArea a c t| * opticalExpansion a c t
 37356      rw [abs_of_neg hneg]
 37357      ring
 37358    · have h := (hasDerivAt_abs_pos hpos).comp t hprod
 37359      apply h.congr_deriv
 37360      change (1:ℝ) * (opticalJacobiArea a c t * opticalExpansion a c t) =
 37361        |opticalJacobiArea a c t| * opticalExpansion a c t
 37362      rw [abs_of_pos hpos]
 37363      ring
 37364  
 37365  /-- Exact finite identity on a connected interval before any oscillator zero.
 37366  The matter-curvature matching is an explicit hypothesis. -/
 37367  theorem optical_finite_balance (I : Set ℝ) (ho : IsOpen I)
 37368      (hI : Convex ℝ I) (h0 : (0:ℝ)∈I)
 37369      (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 37370      (hn : ∀ t∈I, jacobiOscillator a t≠0 ∧ jacobiOscillator c t≠0)
 37371      (rate mass eta : ℝ) (hmatch : eta*(a+c)=2*Real.pi*mass)
 37372      (t : ℝ) (ht : t∈I) :
 37373      opticalClausiusDefect a c rate mass eta t =
 37374        (rate/(2*Real.pi)*eta)*opticalAccumulatedCorrection a c t := by
 37375    have hk : (rate/(2*Real.pi)*eta)*(a+c)=rate*mass := by
 37376      calc
 37377        _ = rate*(eta*(a+c))/(2*Real.pi) := by ring
 37378        _ = rate*(2*Real.pi*mass)/(2*Real.pi) := by rw [hmatch]
 37379        _ = rate*mass := by field_simp [Real.pi_ne_zero]
 37380    have hQ : ∀ s∈I, HasDerivAt (opticalHeat a c rate mass)
 37381        (-(rate/(2*Real.pi)*eta)*s*(a+c)*geometricJacobiArea a c s) s := by
 37382      intro s _
 37383      apply (optical_heat_derivative a c rate mass s).congr_deriv
 37384      unfold opticalHeatFlux
 37385      calc
 37386        _ = -((rate/(2*Real.pi)*eta)*(a+c))*s*geometricJacobiArea a c s := by
 37387          rw [hk]
 37388          ring
 37389        _ = _ := by ring
 37390    have h := optical_volterra_balance_constant I ho hI h0
 37391      (geometricJacobiArea a c) (opticalExpansion a c)
 37392      (opticalDistortionSquared a c) (opticalHeat a c rate mass)
 37393      (rate/(2*Real.pi)*eta) (a+c)
 37394      (optical_distortion_continuousOn a c I hn)
 37395      (fun s hs => optical_area_derivative a c s (hn s hs).1 (hn s hs).2)
 37396      (fun s hs => optical_expansion_derivative a c ha hc s (hn s hs).1 (hn s hs).2)
 37397      (optical_expansion_zero a c) hQ (optical_heat_zero a c rate mass) t ht
 37398    simpa only [opticalClausiusDefect, geometric_jacobi_area_zero,
 37399      opticalAccumulatedCorrection] using h
 37400  
 37401  /-- Both orientations of the nested integral give a nonnegative optical correction. -/
 37402  theorem optical_correction_nonneg (I : Set ℝ) (hI : Convex ℝ I)
 37403      (h0 : (0:ℝ)∈I) (a c t : ℝ) (ht : t∈I) :
 37404      0 ≤ opticalAccumulatedCorrection a c t := by
 37405    apply optical_volterra_correction_nonneg I hI h0
 37406      (geometricJacobiArea a c) (opticalDistortionSquared a c)
 37407      (fun s _ => ?_) (fun s _ => optical_distortion_nonneg a c s) t ht
 37408    rw [geometric_jacobi_area_abs]
 37409    exact abs_nonneg _
 37410  
 37411  /-- The finite identity holds on an actual neighbourhood, obtained from nonvanishing. -/
 37412  theorem optical_finite_balance_near_zero (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 37413      (rate mass eta : ℝ) (hmatch : eta*(a+c)=2*Real.pi*mass) :
 37414      opticalClausiusDefect a c rate mass eta =ᶠ[𝓝 (0:ℝ)]
 37415        (fun t => (rate/(2*Real.pi)*eta)*opticalAccumulatedCorrection a c t) := by
 37416    have hn : ∀ᶠ t in 𝓝 (0:ℝ),
 37417        jacobiOscillator a t≠0 ∧ jacobiOscillator c t≠0 := by
 37418      filter_upwards [optical_congruence_domain_eventually a c] with t ht
 37419      exact (optical_congruence_domain_central_iff a c t).mp ht
 37420    obtain ⟨eps,heps,hsub⟩ := Metric.mem_nhds_iff.mp hn
 37421    have h0 : (0:ℝ)∈Metric.ball (0:ℝ) eps := by
 37422      simpa only [Metric.mem_ball, dist_self] using heps
 37423    filter_upwards [Metric.ball_mem_nhds (0:ℝ) heps] with t ht
 37424    exact optical_finite_balance (Metric.ball (0:ℝ) eps) Metric.isOpen_ball
 37425      (convex_ball (0:ℝ) eps) h0 a c ha hc (fun s hs => hsub hs)
 37426      rate mass eta hmatch t ht
 37427  
 37428  /-- Only the already proved past germ is asserted for constructedHeat043. -/
 37429  theorem constructed_heat_finite_balance_germ (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 37430      (rate mass eta : ℝ) (hmatch : eta*(a+c)=2*Real.pi*mass) :
 37431      opticalScreenClausiusDefect a c ha hc rate mass eta =ᶠ[𝓝[<] (0:ℝ)]
 37432        (fun t => (rate/(2*Real.pi)*eta)*opticalAccumulatedCorrection a c t) :=
 37433    (optical_screen_clausius_germ a c ha hc rate mass eta).trans
 37434      ((optical_finite_balance_near_zero a c ha hc rate mass eta hmatch).filter_mono
 37435        nhdsWithin_le_nhds)
 37436  
 37437  /-- The fourth-order coefficient follows from the exact identity and the existing041 limit. -/
 37438  theorem optical_correction_quartic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 37439      Tendsto (fun t : ℝ => opticalAccumulatedCorrection a c t/t^4)
 37440        (𝓝[≠] (0:ℝ)) (𝓝 ((a^2+c^2)/12)) := by
 37441    have hm : (1:ℝ)*(a+c)=2*Real.pi*((a+c)/(2*Real.pi)) := by
 37442      field_simp [Real.pi_ne_zero]
 37443    have h := optical_clausius_quartic_limit a c (2*Real.pi)
 37444      ((a+c)/(2*Real.pi)) 1 ha hc hm
 37445    have hfactor : ((2*Real.pi)/(2*Real.pi))*1=(1:ℝ) := by
 37446      field_simp [Real.pi_ne_zero]
 37447    have hcoeff : (2*Real.pi)*1*(a^2+c^2)/(24*Real.pi)=(a^2+c^2)/12 := by
 37448      field_simp [Real.pi_ne_zero]; ring
 37449    rw [hcoeff] at h
 37450    have he : (fun t : ℝ => opticalAccumulatedCorrection a c t/t^4) =ᶠ[𝓝[≠] (0:ℝ)]
 37451        (fun t => opticalClausiusDefect a c (2*Real.pi) ((a+c)/(2*Real.pi)) 1 t/t^4) := by
 37452      filter_upwards [(optical_finite_balance_near_zero a c ha hc (2*Real.pi)
 37453        ((a+c)/(2*Real.pi)) 1 hm).filter_mono
 37454          (show 𝓝[≠] (0:ℝ) ≤ 𝓝 (0:ℝ) from nhdsWithin_le_nhds)] with t ht
 37455      rw [hfactor, one_mul] at ht
 37456      rw [← ht]
 37457    exact (tendsto_congr' he).2 h
 37458  
 37459  #print axioms opticalExpansion
 37460  #print axioms opticalDistortionSquared
 37461  #print axioms opticalAccumulatedCorrection
 37462  #print axioms optical_distortion_nonneg
 37463  #print axioms optical_expansion_zero
 37464  #print axioms optical_expansion_derivative
 37465  #print axioms optical_distortion_continuousOn
 37466  #print axioms optical_area_positive
 37467  #print axioms optical_area_derivative
 37468  #print axioms optical_finite_balance
 37469  #print axioms optical_correction_nonneg
 37470  #print axioms optical_finite_balance_near_zero
 37471  #print axioms constructed_heat_finite_balance_germ
 37472  #print axioms optical_correction_quartic_limit
 37473  
 37474  end
 37475  end ChatgptAudit.Optical051
 37476  ''',
 37477      "TGLExt/OpticalBalanceControls.lean":
 37478  r'''-- ---------------------------------------------------------------------
 37479  -- PEDRA DA BANCADA CHATGPT — ENTREGA_051 (06-07/09/2026), transposta em 07/09/2026
 37480  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 37481  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 37482  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 37483  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 37484  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 37485  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 37486  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 37487  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 37488  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 37489  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 37490  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 37491  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 37492  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 37493  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 37494  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 37495  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 37496  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 37497  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 37498  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 37499  --     da area (9/10 vs 1377/1250 no 2o par).
 37500  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 37501  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 37502  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 37503  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 37504  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 37505  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 37506  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 37507  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 37508  -- ---------------------------------------------------------------------
 37509  import TGLExt.OpticalVolterraBalance
 37510  import TGLExt.OpticalRiccatiInvariant
 37511  import Mathlib.Analysis.Calculus.Deriv.Pow
 37512  
 37513  set_option autoImplicit false
 37514  
 37515  namespace ChatgptAudit.Optical051
 37516  open MeasureTheory Set
 37517  noncomputable section
 37518  
 37519  /-- An exactly integrated variable-curvature control. -/
 37520  theorem optical_affine_curvature_primitive (r v t : ℝ) :
 37521      opticalPrimitive (fun s => r + v * s) t = r * t + v * t ^ 2 / 2 := by
 37522    have hd : ∀ s ∈ uIcc 0 t,
 37523        HasDerivAt (fun u : ℝ => r * u + v * u ^ 2 / 2) (r + v * s) s := by
 37524      intro s _
 37525      convert ((hasDerivAt_id s).const_mul r).add
 37526        ((((hasDerivAt_id s).pow 2).const_mul v).div_const 2) using 1
 37527      all_goals first | rfl | (simp only [id_eq]; ring)
 37528    have hc : Continuous (fun s : ℝ => r + v * s) :=
 37529      continuous_const.add (continuous_const.mul continuous_id)
 37530    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 t)
 37531    simpa [opticalPrimitive] using h
 37532  
 37533  theorem optical_affine_curvature_drift (r v t : ℝ) :
 37534      opticalCurvatureDrift (fun s => r + v * s) t = -v * t ^ 2 / 2 := by
 37535    rw [opticalCurvatureDrift, optical_affine_curvature_primitive]
 37536    ring
 37537  
 37538  theorem optical_affine_drift_negative (r v t : ℝ) (hv : 0 < v) (ht : t ≠ 0) :
 37539      opticalCurvatureDrift (fun s => r + v * s) t < 0 := by
 37540    rw [optical_affine_curvature_drift]
 37541    have hp := sq_pos_of_ne_zero ht
 37542    nlinarith [mul_pos hv hp]
 37543  
 37544  theorem optical_affine_drift_positive (r v t : ℝ) (hv : v < 0) (ht : t ≠ 0) :
 37545      0 < opticalCurvatureDrift (fun s => r + v * s) t := by
 37546    rw [optical_affine_curvature_drift]
 37547    have hp := sq_pos_of_ne_zero ht
 37548    nlinarith [mul_pos (neg_pos.mpr hv) hp]
 37549  
 37550  /-- Riccati data feed the exact balance; optical equations and matching remain hypotheses. -/
 37551  theorem optical_matrix_constant_balance
 37552      (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I) (h0 : 0 ∈ I)
 37553      (A x z y rxx rxy ryy Q : ℝ → ℝ) (K r : ℝ)
 37554      (hB : ∀ s ∈ I, opticalRiccatiSystem x z y rxx rxy ryy s)
 37555      (hR : ∀ s ∈ I, rxx s + ryy s = r)
 37556      (hA : ∀ s ∈ I, HasDerivAt A (A s * (x s + y s)) s)
 37557      (hzero : x 0 + y 0 = 0)
 37558      (hQ : ∀ s ∈ I, HasDerivAt Q (-K * s * r * A s) s)
 37559      (hQ0 : Q 0 = 0) (t : ℝ) (ht : t ∈ I) :
 37560      Q t - K * (A t - A 0) =
 37561        K * opticalVolterraCorrection A (fun s => opticalScreenNormSq (x s) (z s) (y s)) t := by
 37562    have hx : ContinuousOn x I :=
 37563      fun s hs => (hB s hs).1.continuousAt.continuousWithinAt
 37564    have hz : ContinuousOn z I :=
 37565      fun s hs => (hB s hs).2.1.continuousAt.continuousWithinAt
 37566    have hy : ContinuousOn y I :=
 37567      fun s hs => (hB s hs).2.2.continuousAt.continuousWithinAt
 37568    have hF : ContinuousOn (fun s => opticalScreenNormSq (x s) (z s) (y s)) I := by
 37569      unfold opticalScreenNormSq
 37570      exact ((hx.pow 2).add (continuousOn_const.mul (hz.pow 2))).add (hy.pow 2)
 37571    apply optical_volterra_balance_constant I ho hI h0 A (fun s => x s + y s)
 37572      (fun s => opticalScreenNormSq (x s) (z s) (y s)) Q K r hF hA
 37573      _ hzero hQ hQ0 t ht
 37574    intro s hs
 37575    simpa only [hR s hs] using optical_riccati_trace x z y rxx rxy ryy s (hB s hs)
 37576  
 37577  theorem optical_matrix_correction_nonneg
 37578      (I : Set ℝ) (hI : Convex ℝ I) (h0 : 0 ∈ I)
 37579      (A x z y : ℝ → ℝ) (hA : ∀ s ∈ I, 0 ≤ A s) (t : ℝ) (ht : t ∈ I) :
 37580      0 ≤ opticalVolterraCorrection A (fun s => opticalScreenNormSq (x s) (z s) (y s)) t :=
 37581    optical_volterra_correction_nonneg I hI h0 A _ hA
 37582      (fun s _ => optical_screen_norm_nonneg (x s) (z s) (y s)) t ht
 37583  
 37584  /-- Algebraic orientation for a segment from t to zero, with a nonzero thermal factor. -/
 37585  theorem optical_past_entropy_orientation (Q A0 At temperature eta correction : ℝ)
 37586      (hT : temperature ≠ 0)
 37587      (hbalance : Q - temperature * eta * (At - A0) = temperature * eta * correction) :
 37588      eta * (A0 - At) = (-Q) / temperature + eta * correction := by
 37589    field_simp [hT]
 37590    nlinarith [hbalance]
 37591  
 37592  /-- At zero thermal factor, the scalar balance says only that the heat is zero. -/
 37593  theorem optical_zero_temperature_control (Q A0 At eta correction : ℝ) :
 37594      (Q - (0 : ℝ) * eta * (At - A0) = (0 : ℝ) * eta * correction) ↔ Q = 0 := by
 37595    simp
 37596  
 37597  theorem optical_entropy_correction_nonneg (eta correction : ℝ)
 37598      (heta : 0 ≤ eta) (hc : 0 ≤ correction) : 0 ≤ eta * correction :=
 37599    mul_nonneg heta hc
 37600  
 37601  #print axioms optical_affine_curvature_primitive
 37602  #print axioms optical_affine_curvature_drift
 37603  #print axioms optical_affine_drift_negative
 37604  #print axioms optical_affine_drift_positive
 37605  #print axioms optical_matrix_constant_balance
 37606  #print axioms optical_matrix_correction_nonneg
 37607  #print axioms optical_past_entropy_orientation
 37608  #print axioms optical_zero_temperature_control
 37609  #print axioms optical_entropy_correction_nonneg
 37610  
 37611  end
 37612  end ChatgptAudit.Optical051
 37613  ''',
 37614      "TGLExt/LocalHorizontalPauli.lean":
 37615  r'''-- ---------------------------------------------------------------------
 37616  -- PEDRA DA BANCADA CHATGPT — ENTREGA_052 (06-07/09/2026), transposta em 07/09/2026
 37617  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 37618  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 37619  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 37620  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 37621  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 37622  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 37623  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 37624  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 37625  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 37626  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 37627  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 37628  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 37629  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 37630  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 37631  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 37632  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 37633  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 37634  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 37635  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 37636  --     da area (9/10 vs 1377/1250 no 2o par).
 37637  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 37638  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 37639  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 37640  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 37641  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 37642  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 37643  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 37644  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 37645  -- ---------------------------------------------------------------------
 37646  import TGLExt.AperiodicCentralizerExpectation
 37647  import TGLExt.ExpectationAlgebra
 37648  import TGLExt.SitePauliObservables
 37649  import TGLExt.UnitaryStateDerivative
 37650  
 37651  set_option autoImplicit false
 37652  set_option maxHeartbeats 1800000
 37653  
 37654  namespace ChatgptAudit.Orbit052
 37655  
 37656  open TGLExt Matrix ChatgptAudit.Cocycle030 ChatgptAudit.Observable035
 37657    ChatgptAudit.Density033 ChatgptAudit.Aperiodic046 ChatgptAudit.Expectation047
 37658  
 37659  noncomputable section
 37660  
 37661  /-- Real generators in the first-site Pauli plane, inside the existing tower. -/
 37662  def pauliHorizontal (P : SiteProfile) (v : Fin 2 → ℝ) :
 37663      TowerHilbert P →L[ℂ] TowerHilbert P :=
 37664    (v 0 : ℂ) • sitePauliX P 0 + (v 1 : ℂ) • sitePauliY P 0
 37665  
 37666  theorem pauli_horizontal_add (P : SiteProfile) (u v : Fin 2 → ℝ) :
 37667      pauliHorizontal P (u + v) = pauliHorizontal P u + pauliHorizontal P v := by
 37668    simp only [pauliHorizontal, Pi.add_apply, Complex.ofReal_add, add_smul]
 37669    abel
 37670  
 37671  theorem pauli_horizontal_smul (P : SiteProfile) (a : ℝ) (v : Fin 2 → ℝ) :
 37672      pauliHorizontal P (a • v) = (a : ℂ) • pauliHorizontal P v := by
 37673    simp only [pauliHorizontal, Pi.smul_apply, smul_eq_mul, Complex.ofReal_mul,
 37674      smul_add, smul_smul]
 37675  
 37676  theorem pauli_horizontal_basis_x (P : SiteProfile) :
 37677      pauliHorizontal P ![1, 0] = sitePauliX P 0 := by
 37678    simp [pauliHorizontal]
 37679  
 37680  theorem pauli_horizontal_basis_y (P : SiteProfile) :
 37681      pauliHorizontal P ![0, 1] = sitePauliY P 0 := by
 37682    simp [pauliHorizontal]
 37683  
 37684  theorem pauli_horizontal_mem_factor (P : SiteProfile) (v : Fin 2 → ℝ) :
 37685      pauliHorizontal P v ∈ theFactorObject P :=
 37686    add_mem
 37687      ((theFactorObject P).toStarSubalgebra.smul_mem (site_pauli_x_mem_factor P 0) _)
 37688      ((theFactorObject P).toStarSubalgebra.smul_mem (site_pauli_y_mem_factor P 0) _)
 37689  
 37690  theorem pauli_horizontal_selfadjoint (P : SiteProfile) (v : Fin 2 → ℝ) :
 37691      IsSelfAdjoint (pauliHorizontal P v) := by
 37692    change star (pauliHorizontal P v) = pauliHorizontal P v
 37693    simp only [pauliHorizontal, star_add, star_smul, Complex.star_def, Complex.conj_ofReal,
 37694      (site_pauli_x_selfadjoint P 0).star_eq, (site_pauli_y_selfadjoint P 0).star_eq]
 37695  
 37696  theorem pauli_horizontal_state (P : SiteProfile) (v : Fin 2 → ℝ) :
 37697      omegaState P (pauliHorizontal P v) = 0 := by
 37698    simp only [pauliHorizontal, omega_state_add, omega_state_smul,
 37699      site_pauli_x_state, site_pauli_y_state, mul_zero, add_zero]
 37700  
 37701  /-- The already constructed expectation agrees with local pinching by orthogonality. -/
 37702  theorem aperiodic_expectation_local (P : SiteProfile) (N : ℕ)
 37703      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 37704      (aperiodicExpectationInput P).E (towerPi P a) =
 37705        towerPi P (specExpect (towerW P N) a) := by
 37706    apply expectation_eq_of_ortho P (aperiodicExpectationInput P) _ _
 37707      (towerPi_mem_factor a) (pinching_into_global_centralizer N a)
 37708    intro B hB
 37709    exact pinching_global_ortho N a B hB
 37710  
 37711  /-- Pinching is the restriction of the constructed aperiodic expectation. -/
 37712  theorem aperiodic_pauli_x_zero (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 37713      (aperiodicExpectationInput P).E (sitePauliX P 0) = 0 := by
 37714    have h01 : P.w 0 ≠ 1 - P.w 0 := by intro h; apply hp; linarith
 37715    have h10 : 1 - P.w 0 ≠ P.w 0 := Ne.symm h01
 37716    change (aperiodicExpectationInput P).E (towerPi P (N := 0) pauliXMatrix) = 0
 37717    rw [aperiodic_expectation_local]
 37718    have hpin : specExpect (towerW P 0) pauliXMatrix = 0 := by
 37719      ext i j
 37720      fin_cases i <;> fin_cases j <;>
 37721        norm_num [specExpect, towerW, siteW, pauliXMatrix, h01, h10]
 37722    rw [hpin]
 37723    exact (towerPiLinear P 0).map_zero
 37724  
 37725  theorem aperiodic_pauli_y_zero (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 37726      (aperiodicExpectationInput P).E (sitePauliY P 0) = 0 := by
 37727    have h01 : P.w 0 ≠ 1 - P.w 0 := by intro h; apply hp; linarith
 37728    have h10 : 1 - P.w 0 ≠ P.w 0 := Ne.symm h01
 37729    change (aperiodicExpectationInput P).E (towerPi P (N := 0) pauliYMatrix) = 0
 37730    rw [aperiodic_expectation_local]
 37731    have hpin : specExpect (towerW P 0) pauliYMatrix = 0 := by
 37732      ext i j
 37733      fin_cases i <;> fin_cases j <;>
 37734        norm_num [specExpect, towerW, siteW, pauliYMatrix, h01, h10]
 37735    rw [hpin]
 37736    exact (towerPiLinear P 0).map_zero
 37737  
 37738  theorem pauli_horizontal_expectation (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 37739      (v : Fin 2 → ℝ) :
 37740      (aperiodicExpectationInput P).E (pauliHorizontal P v) = 0 := by
 37741    rw [pauliHorizontal, ChatgptAudit.Expectation047.expectation_add P (aperiodicExpectationInput P) _ _
 37742      ((theFactorObject P).toStarSubalgebra.smul_mem (site_pauli_x_mem_factor P 0) _)
 37743      ((theFactorObject P).toStarSubalgebra.smul_mem (site_pauli_y_mem_factor P 0) _),
 37744      ChatgptAudit.Expectation047.expectation_smul P (aperiodicExpectationInput P) _ _ (site_pauli_x_mem_factor P 0),
 37745      ChatgptAudit.Expectation047.expectation_smul P (aperiodicExpectationInput P) _ _ (site_pauli_y_mem_factor P 0),
 37746      aperiodic_pauli_x_zero P hp, aperiodic_pauli_y_zero P hp, smul_zero, smul_zero,
 37747      add_zero]
 37748  
 37749  /-- The full complex pairing retains its alternating imaginary component. -/
 37750  theorem pauli_horizontal_pairing (P : SiteProfile) (u v : Fin 2 → ℝ) :
 37751      omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v) =
 37752        ((u 0 * v 0 + u 1 * v 1 : ℝ) : ℂ) +
 37753          Complex.I * (((2 * P.w 0 - 1) * (u 0 * v 1 - u 1 * v 0) : ℝ) : ℂ) := by
 37754    have h1 : omegaState P (1 : TowerHilbert P →L[ℂ] TowerHilbert P) = 1 := by
 37755      exact hOmega_inner_self
 37756    rw [(pauli_horizontal_selfadjoint P u).star_eq]
 37757    simp only [pauliHorizontal, add_mul, mul_add, smul_mul_assoc, mul_smul_comm,
 37758      smul_smul, omega_state_add, omega_state_smul, site_pauli_x_square,
 37759      site_pauli_y_square, site_pauli_xy, site_pauli_yx, h1, site_pauli_z_state]
 37760    push_cast
 37761    ring
 37762  
 37763  theorem pauli_horizontal_re_pairing (P : SiteProfile) (u v : Fin 2 → ℝ) :
 37764      (omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v)).re =
 37765        u 0 * v 0 + u 1 * v 1 := by
 37766    rw [pauli_horizontal_pairing]
 37767    simp
 37768  
 37769  theorem pauli_horizontal_im_pairing (P : SiteProfile) (u v : Fin 2 → ℝ) :
 37770      (omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v)).im =
 37771        (2 * P.w 0 - 1) * (u 0 * v 1 - u 1 * v 0) := by
 37772    rw [pauli_horizontal_pairing]
 37773    simp
 37774  
 37775  theorem pauli_horizontal_gns_norm_sq (P : SiteProfile) (v : Fin 2 → ℝ) :
 37776      ‖pauliHorizontal P v (hOmega P)‖ ^ 2 = (v 0)^2 + (v 1)^2 := by
 37777    rw [norm_sq_eq_re_inner (𝕜 := ℂ)]
 37778    have h := pauli_horizontal_re_pairing P v v
 37779    rw [omega_product_inner, star_star] at h
 37780    simpa only [RCLike.re_eq_complex_re, pow_two] using h
 37781  
 37782  theorem pauli_x_gns_norm (P : SiteProfile) :
 37783      ‖sitePauliX P 0 (hOmega P)‖ = 1 := by
 37784    have h := pauli_horizontal_gns_norm_sq P ![1, 0]
 37785    rw [pauli_horizontal_basis_x] at h
 37786    norm_num at h
 37787    rcases h with h | h
 37788    · exact h
 37789    · have hn := norm_nonneg (sitePauliX P 0 (hOmega P))
 37790      linarith
 37791  
 37792  theorem pauli_y_gns_norm (P : SiteProfile) :
 37793      ‖sitePauliY P 0 (hOmega P)‖ = 1 := by
 37794    have h := pauli_horizontal_gns_norm_sq P ![0, 1]
 37795    rw [pauli_horizontal_basis_y] at h
 37796    norm_num at h
 37797    rcases h with h | h
 37798    · exact h
 37799    · have hn := norm_nonneg (sitePauliY P 0 (hOmega P))
 37800      linarith
 37801  
 37802  theorem pauli_xy_gns_pairing (P : SiteProfile) :
 37803      inner ℂ (sitePauliX P 0 (hOmega P)) (sitePauliY P 0 (hOmega P)) =
 37804        Complex.I * ((2 * P.w 0 - 1 : ℝ) : ℂ) := by
 37805    have h := pauli_horizontal_pairing P ![1, 0] ![0, 1]
 37806    rw [pauli_horizontal_basis_x, pauli_horizontal_basis_y,
 37807      omega_product_inner, star_star] at h
 37808    simpa using h
 37809  
 37810  /-- The real reading of an existing035 unitary state curve. -/
 37811  def horizontalReading (P : SiteProfile) (v : Fin 2 → ℝ)
 37812      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) : ℝ :=
 37813    (orbitExpectation P (pauliHorizontal P v) 0 B t 0).re
 37814  
 37815  theorem horizontal_x_commutator (P : SiteProfile) (v : Fin 2 → ℝ) :
 37816      Complex.I * omegaState P
 37817        (sitePauliX P 0 * pauliHorizontal P v - pauliHorizontal P v * sitePauliX P 0) =
 37818        ((-2 * (2 * P.w 0 - 1) * v 1 : ℝ) : ℂ) := by
 37819    simp only [pauliHorizontal, mul_add, add_mul, mul_smul_comm, smul_mul_assoc,
 37820      omegaState_sub, omega_state_add, omega_state_smul,
 37821      site_pauli_xy, site_pauli_yx, site_pauli_z_state]
 37822    push_cast
 37823    ring_nf
 37824    simp only [Complex.I_sq]
 37825    ring
 37826  
 37827  theorem horizontal_y_commutator (P : SiteProfile) (v : Fin 2 → ℝ) :
 37828      Complex.I * omegaState P
 37829        (sitePauliY P 0 * pauliHorizontal P v - pauliHorizontal P v * sitePauliY P 0) =
 37830        ((2 * (2 * P.w 0 - 1) * v 0 : ℝ) : ℂ) := by
 37831    simp only [pauliHorizontal, mul_add, add_mul, mul_smul_comm, smul_mul_assoc,
 37832      omegaState_sub, omega_state_add, omega_state_smul,
 37833      site_pauli_xy, site_pauli_yx, site_pauli_z_state]
 37834    push_cast
 37835    ring_nf
 37836    simp only [Complex.I_sq]
 37837    ring
 37838  
 37839  theorem horizontal_x_reading_derivative (P : SiteProfile) (v : Fin 2 → ℝ) :
 37840      HasDerivAt (horizontalReading P v (sitePauliX P 0))
 37841        (-2 * (2 * P.w 0 - 1) * v 1) 0 := by
 37842    have hd := orbit_expectation_first_derivative P (pauliHorizontal P v) 0
 37843      (sitePauliX P 0) (pauli_horizontal_selfadjoint P v)
 37844    rw [horizontal_x_commutator] at hd
 37845    convert (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd) using 1
 37846    all_goals rfl
 37847  
 37848  theorem horizontal_y_reading_derivative (P : SiteProfile) (v : Fin 2 → ℝ) :
 37849      HasDerivAt (horizontalReading P v (sitePauliY P 0))
 37850        (2 * (2 * P.w 0 - 1) * v 0) 0 := by
 37851    have hd := orbit_expectation_first_derivative P (pauliHorizontal P v) 0
 37852      (sitePauliY P 0) (pauli_horizontal_selfadjoint P v)
 37853    rw [horizontal_y_commutator] at hd
 37854    convert (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd) using 1
 37855    all_goals rfl
 37856  
 37857  /-- Both components are actual derivatives, not an assigned response matrix. -/
 37858  def horizontalResponse (P : SiteProfile) (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
 37859    ![deriv (horizontalReading P v (sitePauliX P 0)) 0,
 37860      deriv (horizontalReading P v (sitePauliY P 0)) 0]
 37861  
 37862  theorem horizontal_response_formula (P : SiteProfile) (v : Fin 2 → ℝ) :
 37863      horizontalResponse P v =
 37864        ![-2 * (2 * P.w 0 - 1) * v 1, 2 * (2 * P.w 0 - 1) * v 0] := by
 37865    rw [horizontalResponse, (horizontal_x_reading_derivative P v).deriv,
 37866      (horizontal_y_reading_derivative P v).deriv]
 37867  
 37868  def horizontalResponseMatrix (P : SiteProfile) : Matrix (Fin 2) (Fin 2) ℝ :=
 37869    !![horizontalResponse P ![1, 0] 0, horizontalResponse P ![0, 1] 0;
 37870       horizontalResponse P ![1, 0] 1, horizontalResponse P ![0, 1] 1]
 37871  
 37872  theorem horizontal_response_matrix (P : SiteProfile) :
 37873      horizontalResponseMatrix P =
 37874        !![0, -2 * (2 * P.w 0 - 1); 2 * (2 * P.w 0 - 1), 0] := by
 37875    simp [horizontalResponseMatrix, horizontal_response_formula]
 37876  
 37877  theorem horizontal_response_determinant (P : SiteProfile) :
 37878      (horizontalResponseMatrix P).det = 4 * (2 * P.w 0 - 1)^2 := by
 37879    rw [horizontal_response_matrix, Matrix.det_fin_two]
 37880    simp
 37881    ring
 37882  
 37883  theorem horizontal_response_injective (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 37884      Function.Injective (horizontalResponse P) := by
 37885    intro u v huv
 37886    have h0 := congrFun huv 0
 37887    have h1 := congrFun huv 1
 37888    rw [horizontal_response_formula, horizontal_response_formula] at h0 h1
 37889    norm_num at h0 h1
 37890    have hr : 2 * P.w 0 - 1 ≠ 0 := by intro h; apply hp; linarith
 37891    have hu : u 0 = v 0 := h1.resolve_right hr
 37892    have hv : u 1 = v 1 := h0.resolve_right hr
 37893    funext i
 37894    fin_cases i
 37895    · exact hu
 37896    · exact hv
 37897  
 37898  /-- Equality of all global state readings forces equality of these local orbit tangents. -/
 37899  theorem horizontal_state_tangent_separates (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 37900      (u v : Fin 2 → ℝ)
 37901      (h : ∀ B ∈ theFactorObject P,
 37902        deriv (horizontalReading P u B) 0 = deriv (horizontalReading P v B) 0) :
 37903      u = v := by
 37904    apply horizontal_response_injective P hp
 37905    simp only [horizontalResponse,
 37906      h (sitePauliX P 0) (site_pauli_x_mem_factor P 0),
 37907      h (sitePauliY P 0) (site_pauli_y_mem_factor P 0)]
 37908  
 37909  theorem horizontal_response_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2)
 37910      (v : Fin 2 → ℝ) : horizontalResponse P v = 0 := by
 37911    rw [horizontal_response_formula, hp]
 37912    ext i
 37913    fin_cases i <;> norm_num
 37914  
 37915  theorem aperiodic_pauli_x_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2) :
 37916      (aperiodicExpectationInput P).E (sitePauliX P 0) = sitePauliX P 0 := by
 37917    change (aperiodicExpectationInput P).E (towerPi P (N := 0) pauliXMatrix) =
 37918      towerPi P (N := 0) pauliXMatrix
 37919    rw [aperiodic_expectation_local]
 37920    congr 1
 37921    ext i j
 37922    fin_cases i <;> fin_cases j <;> norm_num [specExpect, towerW, siteW, hp]
 37923  
 37924  theorem aperiodic_pauli_y_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2) :
 37925      (aperiodicExpectationInput P).E (sitePauliY P 0) = sitePauliY P 0 := by
 37926    change (aperiodicExpectationInput P).E (towerPi P (N := 0) pauliYMatrix) =
 37927      towerPi P (N := 0) pauliYMatrix
 37928    rw [aperiodic_expectation_local]
 37929    congr 1
 37930    ext i j
 37931    fin_cases i <;> fin_cases j <;> norm_num [specExpect, towerW, siteW, hp]
 37932  
 37933  #print axioms pauliHorizontal
 37934  #print axioms pauli_horizontal_add
 37935  #print axioms pauli_horizontal_smul
 37936  #print axioms pauli_horizontal_basis_x
 37937  #print axioms pauli_horizontal_basis_y
 37938  #print axioms pauli_horizontal_mem_factor
 37939  #print axioms pauli_horizontal_selfadjoint
 37940  #print axioms pauli_horizontal_state
 37941  #print axioms aperiodic_expectation_local
 37942  #print axioms aperiodic_pauli_x_zero
 37943  #print axioms aperiodic_pauli_y_zero
 37944  #print axioms pauli_horizontal_expectation
 37945  #print axioms pauli_horizontal_pairing
 37946  #print axioms pauli_horizontal_re_pairing
 37947  #print axioms pauli_horizontal_im_pairing
 37948  #print axioms pauli_horizontal_gns_norm_sq
 37949  #print axioms pauli_x_gns_norm
 37950  #print axioms pauli_y_gns_norm
 37951  #print axioms pauli_xy_gns_pairing
 37952  #print axioms horizontalReading
 37953  #print axioms horizontal_x_commutator
 37954  #print axioms horizontal_y_commutator
 37955  #print axioms horizontal_x_reading_derivative
 37956  #print axioms horizontal_y_reading_derivative
 37957  #print axioms horizontalResponse
 37958  #print axioms horizontal_response_formula
 37959  #print axioms horizontalResponseMatrix
 37960  #print axioms horizontal_response_matrix
 37961  #print axioms horizontal_response_determinant
 37962  #print axioms horizontal_response_injective
 37963  #print axioms horizontal_state_tangent_separates
 37964  #print axioms horizontal_response_tracial
 37965  #print axioms aperiodic_pauli_x_tracial
 37966  #print axioms aperiodic_pauli_y_tracial
 37967  
 37968  end
 37969  end ChatgptAudit.Orbit052
 37970  ''',
 37971      "TGLExt/ModularHorizontalRotation.lean":
 37972  r'''-- ---------------------------------------------------------------------
 37973  -- PEDRA DA BANCADA CHATGPT — ENTREGA_052 (06-07/09/2026), transposta em 07/09/2026
 37974  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 37975  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 37976  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 37977  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 37978  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 37979  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 37980  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 37981  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 37982  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 37983  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 37984  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 37985  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 37986  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 37987  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 37988  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 37989  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 37990  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 37991  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 37992  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 37993  --     da area (9/10 vs 1377/1250 no 2o par).
 37994  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 37995  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 37996  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 37997  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 37998  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 37999  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 38000  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 38001  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 38002  -- ---------------------------------------------------------------------
 38003  import TGLExt.SitePauliObservables
 38004  import TGLExt.TheModularFlowIsAHorizon
 38005  import Mathlib.Data.Real.Sign
 38006  import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
 38007  
 38008  set_option autoImplicit false
 38009  set_option maxHeartbeats 800000
 38010  
 38011  namespace ChatgptAudit.Orbit052
 38012  open TGLExt ChatgptAudit ChatgptAudit.Observable035 Matrix
 38013  noncomputable section
 38014  
 38015  def firstSiteModularGap (P : SiteProfile) : ℝ :=
 38016    Real.log (P.w 0) - Real.log (1 - P.w 0)
 38017  
 38018  def modularQuarterTurnTime (P : SiteProfile) : ℝ :=
 38019    -Real.pi / (2 * firstSiteModularGap P)
 38020  
 38021  def modularOrientedQuarterTime (P : SiteProfile) : ℝ :=
 38022    -Real.pi / (2 * |firstSiteModularGap P|)
 38023  
 38024  theorem first_site_modular_gap_ne_zero (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38025      firstSiteModularGap P ≠ 0 := by
 38026    intro h
 38027    have he := Real.log_injOn_pos (P.pos 0)
 38028      (show 0 < 1 - P.w 0 by linarith [P.lt_one 0])
 38029      (sub_eq_zero.mp h)
 38030    apply hp
 38031    linarith
 38032  
 38033  theorem first_site_modular_gap_pos_iff (P : SiteProfile) :
 38034      0 < firstSiteModularGap P ↔ 0 < 2 * P.w 0 - 1 := by
 38035    rw [firstSiteModularGap, sub_pos,
 38036      Real.log_lt_log_iff (show 0 < 1 - P.w 0 by linarith [P.lt_one 0]) (P.pos 0)]
 38037    constructor <;> intro h <;> linarith
 38038  
 38039  theorem first_site_modular_gap_neg_iff (P : SiteProfile) :
 38040      firstSiteModularGap P < 0 ↔ 2 * P.w 0 - 1 < 0 := by
 38041    rw [firstSiteModularGap, sub_neg,
 38042      Real.log_lt_log_iff (P.pos 0) (show 0 < 1 - P.w 0 by linarith [P.lt_one 0])]
 38043    constructor <;> intro h <;> linarith
 38044  
 38045  theorem first_site_modular_gap_sign (P : SiteProfile) :
 38046      Real.sign (firstSiteModularGap P) = Real.sign (2 * P.w 0 - 1) := by
 38047    rcases lt_trichotomy (firstSiteModularGap P) 0 with h | h | h
 38048    · rw [Real.sign_of_neg h,
 38049        Real.sign_of_neg ((first_site_modular_gap_neg_iff P).mp h)]
 38050    · have hr : 2 * P.w 0 - 1 = 0 := by
 38051        by_contra hr
 38052        rcases lt_or_gt_of_ne hr with hn | hp
 38053        · have hg := (first_site_modular_gap_neg_iff P).mpr hn
 38054          linarith
 38055        · have hg := (first_site_modular_gap_pos_iff P).mpr hp
 38056          linarith
 38057      rw [h, hr]
 38058    · rw [Real.sign_of_pos h,
 38059        Real.sign_of_pos ((first_site_modular_gap_pos_iff P).mp h)]
 38060  
 38061  theorem modular_phase_trigonometric (t r : ℝ) :
 38062      modularPhase t r =
 38063        (Real.cos (t * r) : ℂ) + (Real.sin (t * r) : ℂ) * Complex.I := by
 38064    simp only [modularPhase, Complex.exp_mul_I, Complex.ofReal_cos, Complex.ofReal_sin]
 38065  
 38066  theorem first_site_flow_x (P : SiteProfile) (t : ℝ) :
 38067      flowLevel P t 0 pauliXMatrix =
 38068        (Real.cos (t * firstSiteModularGap P) : ℂ) • pauliXMatrix -
 38069        (Real.sin (t * firstSiteModularGap P) : ℂ) • pauliYMatrix := by
 38070    have hgap : Real.log (P.w 0) - Real.log (1 - P.w 0) =
 38071        firstSiteModularGap P := rfl
 38072    have hneg : Real.log (1 - P.w 0) - Real.log (P.w 0) =
 38073        -(firstSiteModularGap P) := by
 38074      unfold firstSiteModularGap
 38075      ring
 38076    ext i j
 38077    fin_cases i <;> fin_cases j <;>
 38078      simp [flowLevel, towerW, siteW, pauliXMatrix, pauliYMatrix,
 38079        modular_phase_trigonometric, hgap, hneg, mul_neg]
 38080    ring
 38081  
 38082  theorem first_site_flow_y (P : SiteProfile) (t : ℝ) :
 38083      flowLevel P t 0 pauliYMatrix =
 38084        (Real.sin (t * firstSiteModularGap P) : ℂ) • pauliXMatrix +
 38085        (Real.cos (t * firstSiteModularGap P) : ℂ) • pauliYMatrix := by
 38086    have hgap : Real.log (P.w 0) - Real.log (1 - P.w 0) =
 38087        firstSiteModularGap P := rfl
 38088    have hneg : Real.log (1 - P.w 0) - Real.log (P.w 0) =
 38089        -(firstSiteModularGap P) := by
 38090      unfold firstSiteModularGap
 38091      ring
 38092    ext i j
 38093    fin_cases i <;> fin_cases j <;>
 38094      simp [flowLevel, towerW, siteW, pauliXMatrix, pauliYMatrix,
 38095        modular_phase_trigonometric, hgap, hneg, mul_neg] <;>
 38096      ring_nf <;> simp [Complex.I_sq]
 38097  
 38098  theorem modular_horizon_pauli_x (P : SiteProfile) (t : ℝ) :
 38099      adT (modularHorizon P t) (sitePauliX P 0) =
 38100        (Real.cos (t * firstSiteModularGap P) : ℂ) • sitePauliX P 0 -
 38101        (Real.sin (t * firstSiteModularGap P) : ℂ) • sitePauliY P 0 := by
 38102    rw [adT_modularHorizon]
 38103    change modularConjugation P t (towerPi P (N := 0) pauliXMatrix) = _
 38104    rw [modularConjugation_local, first_site_flow_x]
 38105    change (towerPiLinear P 0) (_ - _) = _
 38106    rw [map_sub, map_smul, map_smul]
 38107    rfl
 38108  
 38109  theorem modular_horizon_pauli_y (P : SiteProfile) (t : ℝ) :
 38110      adT (modularHorizon P t) (sitePauliY P 0) =
 38111        (Real.sin (t * firstSiteModularGap P) : ℂ) • sitePauliX P 0 +
 38112        (Real.cos (t * firstSiteModularGap P) : ℂ) • sitePauliY P 0 := by
 38113    rw [adT_modularHorizon]
 38114    change modularConjugation P t (towerPi P (N := 0) pauliYMatrix) = _
 38115    rw [modularConjugation_local, first_site_flow_y, towerPi_add, towerPi_smul,
 38116      towerPi_smul]
 38117    rfl
 38118  
 38119  theorem modular_quarter_turn_angle (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38120      modularQuarterTurnTime P * firstSiteModularGap P = -(Real.pi / 2) := by
 38121    unfold modularQuarterTurnTime
 38122    field_simp [first_site_modular_gap_ne_zero P hp]
 38123  
 38124  theorem modular_quarter_horizon_x (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38125      adT (modularHorizon P (modularQuarterTurnTime P)) (sitePauliX P 0) =
 38126        sitePauliY P 0 := by
 38127    rw [modular_horizon_pauli_x, modular_quarter_turn_angle P hp]
 38128    simp
 38129  
 38130  theorem modular_quarter_horizon_y (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38131      adT (modularHorizon P (modularQuarterTurnTime P)) (sitePauliY P 0) =
 38132        -sitePauliX P 0 := by
 38133    rw [modular_horizon_pauli_y, modular_quarter_turn_angle P hp]
 38134    simp
 38135  
 38136  theorem modular_oriented_quarter_time_neg (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38137      modularOrientedQuarterTime P < 0 := by
 38138    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr Real.pi_pos)
 38139      (mul_pos (by norm_num) (abs_pos.mpr (first_site_modular_gap_ne_zero P hp)))
 38140  
 38141  theorem modular_oriented_angle_of_pos (P : SiteProfile)
 38142      (h : 0 < firstSiteModularGap P) :
 38143      modularOrientedQuarterTime P * firstSiteModularGap P = -(Real.pi / 2) := by
 38144    unfold modularOrientedQuarterTime
 38145    rw [abs_of_pos h]
 38146    field_simp [ne_of_gt h]
 38147  
 38148  theorem modular_oriented_angle_of_neg (P : SiteProfile)
 38149      (h : firstSiteModularGap P < 0) :
 38150      modularOrientedQuarterTime P * firstSiteModularGap P = Real.pi / 2 := by
 38151    unfold modularOrientedQuarterTime
 38152    rw [abs_of_neg h]
 38153    field_simp [ne_of_lt h]
 38154  
 38155  theorem modular_oriented_horizon_x (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38156      adT (modularHorizon P (modularOrientedQuarterTime P)) (sitePauliX P 0) =
 38157        (Real.sign (2 * P.w 0 - 1) : ℂ) • sitePauliY P 0 := by
 38158    rw [modular_horizon_pauli_x]
 38159    rcases lt_or_gt_of_ne (first_site_modular_gap_ne_zero P hp) with hn | hp
 38160    · rw [modular_oriented_angle_of_neg P hn,
 38161        Real.sign_of_neg ((first_site_modular_gap_neg_iff P).mp hn)]
 38162      simp
 38163    · rw [modular_oriented_angle_of_pos P hp,
 38164        Real.sign_of_pos ((first_site_modular_gap_pos_iff P).mp hp)]
 38165      simp
 38166  
 38167  theorem modular_oriented_horizon_y (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38168      adT (modularHorizon P (modularOrientedQuarterTime P)) (sitePauliY P 0) =
 38169        (-Real.sign (2 * P.w 0 - 1) : ℂ) • sitePauliX P 0 := by
 38170    rw [modular_horizon_pauli_y]
 38171    rcases lt_or_gt_of_ne (first_site_modular_gap_ne_zero P hp) with hn | hp
 38172    · rw [modular_oriented_angle_of_neg P hn,
 38173        Real.sign_of_neg ((first_site_modular_gap_neg_iff P).mp hn)]
 38174      simp
 38175    · rw [modular_oriented_angle_of_pos P hp,
 38176        Real.sign_of_pos ((first_site_modular_gap_pos_iff P).mp hp)]
 38177      simp
 38178  
 38179  theorem first_site_modular_gap_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2) :
 38180      firstSiteModularGap P = 0 := by
 38181    norm_num [firstSiteModularGap, hp]
 38182  
 38183  theorem modular_horizon_pauli_x_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2)
 38184      (t : ℝ) :
 38185      adT (modularHorizon P t) (sitePauliX P 0) = sitePauliX P 0 := by
 38186    rw [modular_horizon_pauli_x, first_site_modular_gap_tracial P hp]
 38187    simp
 38188  
 38189  theorem modular_horizon_pauli_y_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2)
 38190      (t : ℝ) :
 38191      adT (modularHorizon P t) (sitePauliY P 0) = sitePauliY P 0 := by
 38192    rw [modular_horizon_pauli_y, first_site_modular_gap_tracial P hp]
 38193    simp
 38194  
 38195  #print axioms firstSiteModularGap
 38196  #print axioms modularQuarterTurnTime
 38197  #print axioms modularOrientedQuarterTime
 38198  #print axioms first_site_modular_gap_ne_zero
 38199  #print axioms first_site_modular_gap_pos_iff
 38200  #print axioms first_site_modular_gap_neg_iff
 38201  #print axioms first_site_modular_gap_sign
 38202  #print axioms modular_phase_trigonometric
 38203  #print axioms first_site_flow_x
 38204  #print axioms first_site_flow_y
 38205  #print axioms modular_horizon_pauli_x
 38206  #print axioms modular_horizon_pauli_y
 38207  #print axioms modular_quarter_turn_angle
 38208  #print axioms modular_quarter_horizon_x
 38209  #print axioms modular_quarter_horizon_y
 38210  #print axioms modular_oriented_quarter_time_neg
 38211  #print axioms modular_oriented_angle_of_pos
 38212  #print axioms modular_oriented_angle_of_neg
 38213  #print axioms modular_oriented_horizon_x
 38214  #print axioms modular_oriented_horizon_y
 38215  #print axioms first_site_modular_gap_tracial
 38216  #print axioms modular_horizon_pauli_x_tracial
 38217  #print axioms modular_horizon_pauli_y_tracial
 38218  
 38219  end
 38220  end ChatgptAudit.Orbit052
 38221  ''',
 38222      "TGLExt/HorizontalAreaSelection.lean":
 38223  r'''-- ---------------------------------------------------------------------
 38224  -- PEDRA DA BANCADA CHATGPT — ENTREGA_052 (06-07/09/2026), transposta em 07/09/2026
 38225  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 38226  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 38227  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 38228  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 38229  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 38230  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 38231  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 38232  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 38233  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 38234  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 38235  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 38236  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 38237  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 38238  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 38239  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 38240  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 38241  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 38242  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 38243  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 38244  --     da area (9/10 vs 1377/1250 no 2o par).
 38245  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 38246  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 38247  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 38248  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 38249  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 38250  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 38251  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 38252  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 38253  -- ---------------------------------------------------------------------
 38254  import TGLExt.HorizonAreaScale
 38255  import Mathlib.Data.Real.Sign
 38256  import Mathlib.Tactic
 38257  
 38258  set_option autoImplicit false
 38259  
 38260  namespace ChatgptAudit.Orbit052
 38261  open Matrix ChatgptAudit ChatgptAudit.Area045
 38262  noncomputable section
 38263  
 38264  abbrev OrbitPlane := Fin 2 → ℝ
 38265  
 38266  def orbitBasisX : OrbitPlane := ![1, 0]
 38267  def orbitBasisY : OrbitPlane := ![0, 1]
 38268  
 38269  def orbitQuarterTurn : OrbitPlane →ₗ[ℝ] OrbitPlane where
 38270    toFun v := ![-v 1, v 0]
 38271    map_add' u v := by
 38272      ext i
 38273      fin_cases i
 38274      · simp
 38275        ring
 38276      · simp
 38277    map_smul' c v := by
 38278      ext i
 38279      fin_cases i <;> simp
 38280  
 38281  def orbitDotForm : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ where
 38282    toFun u :=
 38283      { toFun := fun v => u 0 * v 0 + u 1 * v 1
 38284        map_add' := by
 38285          intro v w
 38286          change u 0 * (v 0 + w 0) + u 1 * (v 1 + w 1) =
 38287            (u 0 * v 0 + u 1 * v 1) + (u 0 * w 0 + u 1 * w 1)
 38288          ring
 38289        map_smul' := by
 38290          intro c v
 38291          change u 0 * (c * v 0) + u 1 * (c * v 1) =
 38292            c * (u 0 * v 0 + u 1 * v 1)
 38293          ring }
 38294    map_add' := by
 38295      intro u v
 38296      apply LinearMap.ext
 38297      intro w
 38298      change (u 0 + v 0) * w 0 + (u 1 + v 1) * w 1 =
 38299        (u 0 * w 0 + u 1 * w 1) + (v 0 * w 0 + v 1 * w 1)
 38300      ring
 38301    map_smul' := by
 38302      intro c u
 38303      apply LinearMap.ext
 38304      intro v
 38305      change (c * u 0) * v 0 + (c * u 1) * v 1 =
 38306        c * (u 0 * v 0 + u 1 * v 1)
 38307      ring
 38308  
 38309  /-- Alternating form in the generator coordinates of one unitary orbit. -/
 38310  def orbitSymplectic (r : ℝ) (u v : OrbitPlane) : ℝ :=
 38311    r * (u 0 * v 1 - u 1 * v 0)
 38312  
 38313  def orbitOrientedTurn (r : ℝ) : OrbitPlane →ₗ[ℝ] OrbitPlane :=
 38314    Real.sign r • orbitQuarterTurn
 38315  
 38316  /-- The chosen symplectic calibration, distinct from trace-one normalization. -/
 38317  def orbitCalibratedForm (r : ℝ) : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ :=
 38318    |r| • orbitDotForm
 38319  
 38320  theorem orbit_basis_decomposition (u : OrbitPlane) :
 38321      u = u 0 • orbitBasisX + u 1 • orbitBasisY := by
 38322    ext i
 38323    fin_cases i <;> simp [orbitBasisX, orbitBasisY]
 38324  
 38325  theorem orbit_quarter_basis_x : orbitQuarterTurn orbitBasisX = orbitBasisY := by
 38326    ext i
 38327    fin_cases i <;> simp [orbitQuarterTurn, orbitBasisX, orbitBasisY]
 38328  
 38329  theorem orbit_quarter_basis_y : orbitQuarterTurn orbitBasisY = -orbitBasisX := by
 38330    ext i
 38331    fin_cases i <;> simp [orbitQuarterTurn, orbitBasisX, orbitBasisY]
 38332  
 38333  theorem orbit_quarter_square (u : OrbitPlane) :
 38334      orbitQuarterTurn (orbitQuarterTurn u) = -u := by
 38335    ext i
 38336    fin_cases i <;> simp [orbitQuarterTurn]
 38337  
 38338  theorem orbit_dot_apply (u v : OrbitPlane) :
````
