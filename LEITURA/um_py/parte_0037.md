<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 37 de 484 · reading edition, part 37 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 45.199 a 46.543 do um.py; bytes [2638367, 2708911) da fonte (o original exato desta faixa: `curl -L -r 2638367-2708910 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0036.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0038.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0037.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 45199    fin_cases i <;>
 45200      norm_num [ContinuousLinearMap.proj_apply, Pi.single_apply, Fin.ext_iff] <;> ring
 45201  
 45202  theorem optical_null_velocity_partial (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45203      (x : Coordinate4) (hx : x ∈ opticalCongruenceDomain a c) (i r : Fin 4) :
 45204      coordinatePartial (fun y => opticalNullVelocity a c y r) x i =
 45205        ![coordinatePartial (opticalLongitudinalCorrection a c) x i,
 45206          (-a - opticalRate a x ^ 2) *
 45207            ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) *
 45208              x 1 + opticalRate a x * (Pi.single i (1 : ℝ) : Coordinate4) 1,
 45209          (-c - opticalRate c x ^ 2) *
 45210            ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) *
 45211              x 2 + opticalRate c x * (Pi.single i (1 : ℝ) : Coordinate4) 2,
 45212          -coordinatePartial (opticalLongitudinalCorrection a c) x i] r := by
 45213    have hB : DifferentiableAt ℝ (opticalLongitudinalCorrection a c) x :=
 45214      ((optical_longitudinal_smooth a c).differentiableOn (by simp)).differentiableAt
 45215        ((optical_congruence_domain_open a c).mem_nhds hx)
 45216    fin_cases r
 45217    · change coordinatePartial (fun y => (1/2 : ℝ) + opticalLongitudinalCorrection a c y) x i =
 45218        coordinatePartial (opticalLongitudinalCorrection a c) x i
 45219      rw [coordinatePartial_add _ _ x (differentiableAt_const _) hB i]
 45220      simp [coordinatePartial]
 45221    · have h := (optical_rate_hasFDerivAt a ha x hx.1).mul
 45222        (hasFDerivAt_apply (𝕜 := ℝ) 1 x)
 45223      change HasFDerivAt (fun y : Coordinate4 => opticalRate a y * y 1) _ x at h
 45224      change fderiv ℝ (fun y : Coordinate4 => opticalRate a y * y 1) x (Pi.single i 1) =
 45225        (-a - opticalRate a x ^ 2) *
 45226          ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) *
 45227            x 1 + opticalRate a x * (Pi.single i (1 : ℝ) : Coordinate4) 1
 45228      rw [h.fderiv]
 45229      fin_cases i <;>
 45230        norm_num [ContinuousLinearMap.proj_apply, Pi.single_apply, Fin.ext_iff] <;> ring
 45231    · have h := (optical_rate_hasFDerivAt c hc x hx.2).mul
 45232        (hasFDerivAt_apply (𝕜 := ℝ) 2 x)
 45233      change HasFDerivAt (fun y : Coordinate4 => opticalRate c y * y 2) _ x at h
 45234      change fderiv ℝ (fun y : Coordinate4 => opticalRate c y * y 2) x (Pi.single i 1) =
 45235        (-c - opticalRate c x ^ 2) *
 45236          ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) *
 45237            x 2 + opticalRate c x * (Pi.single i (1 : ℝ) : Coordinate4) 2
 45238      rw [h.fderiv]
 45239      fin_cases i <;>
 45240        norm_num [ContinuousLinearMap.proj_apply, Pi.single_apply, Fin.ext_iff] <;> ring
 45241    · change coordinatePartial (fun y => (1/2 : ℝ) - opticalLongitudinalCorrection a c y) x i =
 45242        -coordinatePartial (opticalLongitudinalCorrection a c) x i
 45243      rw [coordinatePartial_sub _ _ x (differentiableAt_const _) hB i]
 45244      simp [coordinatePartial]
 45245  
 45246  /-- All sixteen entries are derived from the Riccati equations and the actual connection. -/
 45247  theorem optical_null_gradient_formula (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45248      (x : Coordinate4) (hx : x ∈ opticalCongruenceDomain a c) :
 45249      covariantVectorGradient (waveConnection a c) (opticalNullVelocity a c) x =
 45250        opticalNullGradientMatrix a c x := by
 45251    ext r i
 45252    change coordinatePartial (fun y => opticalNullVelocity a c y r) x i +
 45253      ((waveConnection a c x i).mulVec (opticalNullVelocity a c x)) r = _
 45254    rw [optical_null_velocity_partial a c ha hc x hx i r,
 45255      optical_longitudinal_partial a c ha hc x hx i]
 45256    fin_cases r <;> fin_cases i <;>
 45257      norm_num [opticalNullGradientMatrix, opticalCubicProfile, opticalNullVelocity,
 45258        opticalLongitudinalCorrection, waveConnection, waveTransverse, waveRaised,
 45259        waveCovector, Matrix.mulVec, dotProduct, Fin.sum_univ_four,
 45260        Pi.single_apply, Matrix.cons_val_two, Matrix.cons_val_three, Fin.ext_iff] <;> ring
 45261  
 45262  theorem optical_null_velocity_geodesic (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 45263      EqOn (vectorAcceleration (waveConnection a c) (opticalNullVelocity a c))
 45264        (fun _ => 0) (opticalCongruenceDomain a c) := by
 45265    intro x hx
 45266    unfold vectorAcceleration
 45267    rw [optical_null_gradient_formula a c ha hc x hx]
 45268    ext i
 45269    fin_cases i <;>
 45270      norm_num [opticalNullGradientMatrix, opticalCubicProfile, opticalNullVelocity,
 45271        opticalLongitudinalCorrection, Matrix.mulVec, dotProduct, Fin.sum_univ_four,
 45272        Matrix.cons_val_two, Matrix.cons_val_three, Fin.ext_iff] <;> ring
 45273  
 45274  theorem optical_null_gradient_central (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45275      (t : ℝ) (ht : centralNullCurve t ∈ opticalCongruenceDomain a c) :
 45276      covariantVectorGradient (waveConnection a c) (opticalNullVelocity a c)
 45277        (centralNullCurve t) =
 45278          Matrix.diagonal ![0, jacobiLogDerivative a t, jacobiLogDerivative c t, 0] := by
 45279    rw [optical_null_gradient_formula a c ha hc (centralNullCurve t) ht]
 45280    simp only [opticalNullGradientMatrix, opticalCubicProfile, optical_rate_central]
 45281    ext i j
 45282    fin_cases i <;> fin_cases j <;>
 45283      norm_num [centralNullCurve, centralNullDirection, Matrix.diagonal_apply,
 45284        Matrix.cons_val_two, Matrix.cons_val_three, Fin.ext_iff]
 45285  
 45286  theorem optical_null_gradient_origin (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 45287      covariantVectorGradient (waveConnection a c) (opticalNullVelocity a c) 0 = 0 := by
 45288    have ht : centralNullCurve 0 ∈ opticalCongruenceDomain a c := by
 45289      simpa only [centralNullCurve, zero_smul] using optical_congruence_domain_origin a c
 45290    have h := optical_null_gradient_central a c ha hc 0 ht
 45291    rw [centralNullCurve, zero_smul] at h
 45292    rw [h]
 45293    ext i j
 45294    fin_cases i <;> fin_cases j <;>
 45295      simp [jacobi_log_derivative_zero, Fin.ext_iff]
 45296  
 45297  theorem optical_null_velocity_expansion (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45298      (x : Coordinate4) (hx : x ∈ opticalCongruenceDomain a c) :
 45299      vectorExpansion (waveConnection a c) (opticalNullVelocity a c) x =
 45300        opticalRate a x + opticalRate c x := by
 45301    unfold vectorExpansion
 45302    rw [optical_null_gradient_formula a c ha hc x hx]
 45303    norm_num [opticalNullGradientMatrix, Matrix.trace, Matrix.diag, Fin.sum_univ_four,
 45304      Matrix.cons_val_two, Matrix.cons_val_three, Fin.ext_iff]
 45305    ring
 45306  
 45307  theorem optical_null_gradient_formula_levi_civita (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45308      (x : Coordinate4) (hx : x ∈ opticalCongruenceDomain a c) :
 45309      covariantVectorGradient
 45310        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45311        (opticalNullVelocity a c) x = opticalNullGradientMatrix a c x := by
 45312    rw [wave_levi_civita]
 45313    exact optical_null_gradient_formula a c ha hc x hx
 45314  
 45315  theorem optical_null_gradient_central_levi_civita (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45316      (t : ℝ) (ht : centralNullCurve t ∈ opticalCongruenceDomain a c) :
 45317      covariantVectorGradient
 45318        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45319        (opticalNullVelocity a c) (centralNullCurve t) =
 45320          Matrix.diagonal ![0, jacobiLogDerivative a t, jacobiLogDerivative c t, 0] := by
 45321    rw [wave_levi_civita]
 45322    exact optical_null_gradient_central a c ha hc t ht
 45323  
 45324  theorem optical_null_gradient_origin_levi_civita (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 45325      covariantVectorGradient
 45326        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45327        (opticalNullVelocity a c) 0 = 0 := by
 45328    rw [wave_levi_civita]
 45329    exact optical_null_gradient_origin a c ha hc
 45330  
 45331  theorem optical_null_velocity_geodesic_levi_civita (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 45332      EqOn (vectorAcceleration
 45333        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) (opticalNullVelocity a c))
 45334        (fun _ => 0) (opticalCongruenceDomain a c) := by
 45335    rw [wave_levi_civita]
 45336    exact optical_null_velocity_geodesic a c ha hc
 45337  
 45338  #print axioms opticalRate
 45339  #print axioms opticalLongitudinalCorrection
 45340  #print axioms opticalNullVelocity
 45341  #print axioms opticalCubicProfile
 45342  #print axioms opticalNullGradientMatrix
 45343  #print axioms optical_rate_central
 45344  #print axioms optical_rate_hasFDerivAt
 45345  #print axioms optical_rate_partial
 45346  #print axioms optical_longitudinal_smooth
 45347  #print axioms optical_null_velocity_smooth
 45348  #print axioms optical_null_velocity_frequency
 45349  #print axioms optical_null_velocity_nonzero
 45350  #print axioms optical_null_velocity_null
 45351  #print axioms optical_null_velocity_central
 45352  #print axioms optical_null_velocity_origin
 45353  #print axioms optical_longitudinal_partial
 45354  #print axioms optical_null_velocity_partial
 45355  #print axioms optical_null_gradient_formula
 45356  #print axioms optical_null_velocity_geodesic
 45357  #print axioms optical_null_gradient_central
 45358  #print axioms optical_null_gradient_origin
 45359  #print axioms optical_null_velocity_expansion
 45360  #print axioms optical_null_gradient_formula_levi_civita
 45361  #print axioms optical_null_gradient_central_levi_civita
 45362  #print axioms optical_null_gradient_origin_levi_civita
 45363  #print axioms optical_null_velocity_geodesic_levi_civita
 45364  
 45365  end
 45366  end ChatgptAudit.Optical043
 45367  ''',
 45368      "TGLExt/OpticalEquilibriumScreen.lean":
 45369  r'''-- ---------------------------------------------------------------------
 45370  -- PEDRA DA BANCADA CHATGPT — ENTREGA_043 (06/09/2026), transposta em 06/09/2026
 45371  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 45372  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 45373  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 45374  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 45375  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 45376  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 45377  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 45378  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 45379  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 45380  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 45381  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 45382  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 45383  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 45384  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 45385  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 45386  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 45387  -- ---------------------------------------------------------------------
 45388  import TGLExt.OpticalNullCongruence
 45389  
 45390  set_option autoImplicit false
 45391  set_option maxHeartbeats 12000000
 45392  set_option maxRecDepth 4096
 45393  
 45394  namespace ChatgptAudit.Optical043
 45395  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Optical036
 45396    ChatgptAudit.Wave029 ChatgptAudit.Screen014 ChatgptAudit.Flow019
 45397  open scoped Topology ContDiff Matrix.Norms.Elementwise
 45398  noncomputable section
 45399  
 45400  /-- Columns are the central null direction, its negatively paired null partner,
 45401  and the two actual Jacobi screen fields. -/
 45402  def opticalJacobiFrame (a c t : ℝ) : Tensor4 :=
 45403    !![1/2,-1,0,0;
 45404       0,0,jacobiOscillator a t,0;
 45405       0,0,0,jacobiOscillator c t;
 45406       1/2,1,0,0]
 45407  
 45408  /-- An inverse on the domain where the two Jacobi factors do not vanish. -/
 45409  def opticalJacobiFrameInverse (a c t : ℝ) : Tensor4 :=
 45410    !![1,0,0,1;
 45411       -1/2,0,0,1/2;
 45412       0,1/jacobiOscillator a t,0,0;
 45413       0,0,1/jacobiOscillator c t,0]
 45414  
 45415  theorem optical_frame_first_column (a c t : ℝ) :
 45416      ∀ r, opticalJacobiFrame a c t r 0=centralNullDirection r := by
 45417    intro r
 45418    fin_cases r <;> rfl
 45419  
 45420  theorem optical_frame_columns (a c t : ℝ) :
 45421      screenColumns (opticalJacobiFrame a c t)=geometricJacobiColumns a c t := by
 45422    ext r i
 45423    fin_cases r <;> fin_cases i <;>
 45424      norm_num [screenColumns,screenIndex,opticalJacobiFrame,geometricJacobiColumns,
 45425        geometricJacobiField,transverseScreenVector,Matrix.cons_val_two,Matrix.cons_val_three]
 45426  
 45427  theorem optical_frame_right_inverse (a c t : ℝ)
 45428      (ha : jacobiOscillator a t≠0) (hc : jacobiOscillator c t≠0) :
 45429      opticalJacobiFrame a c t*opticalJacobiFrameInverse a c t=1 := by
 45430    ext i j
 45431    fin_cases i <;> fin_cases j <;>
 45432      norm_num [opticalJacobiFrame,opticalJacobiFrameInverse,Matrix.mul_apply,
 45433        Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three,ha,hc]
 45434  
 45435  theorem optical_frame_gram (a c t : ℝ) :
 45436      (opticalJacobiFrame a c t)ᵀ*
 45437        frameMetricField (waveSolder a c) (centralNullCurve t)*opticalJacobiFrame a c t=
 45438        nullScreenGram (screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 45439          (geometricJacobiColumns a c t)) := by
 45440    rw [geometric_jacobi_gram,central_curve_metric]
 45441    ext i j
 45442    simp only [Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four]
 45443    fin_cases i <;> fin_cases j <;>
 45444      norm_num [opticalJacobiFrame,nullScreenGram,eta4,Matrix.diagonal_apply,
 45445        Matrix.cons_val_two,Matrix.cons_val_three,Fin.ext_iff]
 45446    all_goals ring
 45447  
 45448  theorem optical_frame_preserves_null_pairing (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45449      (t : ℝ) (ht : centralNullCurve t∈opticalCongruenceDomain a c) :
 45450      ((opticalJacobiFrame a c t)ᵀ*
 45451        frameMetricField (waveSolder a c) (centralNullCurve t)*
 45452        covariantVectorGradient
 45453          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45454          (opticalNullVelocity a c) (centralNullCurve t)*
 45455        opticalJacobiFrame a c t) 0 1=0 := by
 45456    rw [central_curve_metric,optical_null_gradient_central_levi_civita a c ha hc t ht]
 45457    norm_num [opticalJacobiFrame,eta4,Matrix.mul_apply,Matrix.transpose_apply,
 45458      Fin.sum_univ_four,Matrix.diagonal_apply,Matrix.cons_val_two,Matrix.cons_val_three]
 45459  
 45460  /-- This is a certificate for the specified columns, not an abstract choice of screen. -/
 45461  def opticalScreenCertificate (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45462      (t : ℝ) (ht : centralNullCurve t∈opticalCongruenceDomain a c) :
 45463      NullScreenAt (frameMetricField (waveSolder a c) (centralNullCurve t))
 45464        (covariantVectorGradient
 45465          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45466          (opticalNullVelocity a c) (centralNullCurve t))
 45467        (opticalNullVelocity a c (centralNullCurve t)) (geometricJacobiColumns a c t) := by
 45468    have hn := (optical_congruence_domain_central_iff a c t).mp ht
 45469    exact {
 45470      frame := opticalJacobiFrame a c t
 45471      inverse := opticalJacobiFrameInverse a c t
 45472      metric := screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 45473        (geometricJacobiColumns a c t)
 45474      right_inverse := optical_frame_right_inverse a c t hn.1 hn.2
 45475      gram := optical_frame_gram a c t
 45476      first_column := by
 45477        rw [optical_null_velocity_central]
 45478        exact optical_frame_first_column a c t
 45479      columns := (optical_frame_columns a c t).symm
 45480      first_screen_negative := by
 45481        rw [geometric_jacobi_gram]
 45482        change -(jacobiOscillator a t)^2<0
 45483        exact neg_neg_of_pos (sq_pos_of_ne_zero hn.1)
 45484      determinant_positive := by
 45485        rw [geometric_jacobi_gram_det]
 45486        exact sq_pos_of_ne_zero (mul_ne_zero hn.1 hn.2)
 45487      preserves_null_pairing := optical_frame_preserves_null_pairing a c ha hc t ht }
 45488  
 45489  /-- The first-order screen transport is established for the actual Jacobi fields,
 45490  using the covariant gradient of the neighborhood congruence. -/
 45491  theorem optical_screen_transport (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45492      (t : ℝ) (ht : centralNullCurve t∈opticalCongruenceDomain a c) :
 45493      HasMatrixDerivAt (geometricJacobiColumns a c)
 45494        ((covariantVectorGradient
 45495            (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45496            (opticalNullVelocity a c) (centralNullCurve t)-
 45497          connectionAlong (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45498            (centralNullCurve t) (opticalNullVelocity a c (centralNullCurve t)))*
 45499          geometricJacobiColumns a c t) t := by
 45500    have hn := (optical_congruence_domain_central_iff a c t).mp ht
 45501    have hqa := jacobi_log_derivative_mul a t hn.1
 45502    have hqc := jacobi_log_derivative_mul c t hn.2
 45503    have hconn : connectionAlong
 45504        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45505        (centralNullCurve t) (opticalNullVelocity a c (centralNullCurve t))=0 := by
 45506      simp [connectionAlong,central_curve_connection_zero]
 45507    rw [optical_null_gradient_central_levi_civita a c ha hc t ht,hconn,sub_zero]
 45508    intro r i
 45509    have hd := hasDerivAt_pi.mp (geometric_jacobi_field_derivative a c i t) r
 45510    apply hd.congr_deriv
 45511    fin_cases r <;> fin_cases i <;>
 45512      norm_num [geometricJacobiVelocity,geometricJacobiColumns,geometricJacobiField,
 45513        transverseScreenVector,Matrix.mul_apply,Fin.sum_univ_four,Matrix.diagonal_apply,
 45514        Matrix.cons_val_two,Matrix.cons_val_three,hqa,hqc]
 45515  
 45516  /-- The curve and screen columns are the functions already constructed in stage036. -/
 45517  def opticalGeometricScreen (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45518      GeometricScreenAlong (frameMetricField (waveSolder a c))
 45519        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45520        (opticalNullVelocity a c) centralNullCurve where
 45521    vectors := geometricJacobiColumns a c
 45522    continuous_zero := fun r i =>
 45523      (hasDerivAt_pi.mp (geometric_jacobi_field_derivative a c i 0) r).continuousAt
 45524    curve_tangent := Filter.Eventually.of_forall (fun t => by
 45525      rw [optical_null_velocity_central]
 45526      exact central_curve_derivative t)
 45527    frames := by
 45528      filter_upwards [(optical_congruence_domain_eventually a c).filter_mono
 45529        (nhdsWithin_le_nhds (s := Iio (0:ℝ)))] with t ht
 45530      exact ⟨opticalScreenCertificate a c ha hc t ht⟩
 45531    transport := by
 45532      filter_upwards [(optical_congruence_domain_eventually a c).filter_mono
 45533        (nhdsWithin_le_nhds (s := Iio (0:ℝ)))] with t ht
 45534      exact optical_screen_transport a c ha hc t ht
 45535  
 45536  theorem optical_geometric_screen_initial_gram (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45537      screenGram (frameMetricField (waveSolder a c) 0)
 45538        ((opticalGeometricScreen a c ha hc).vectors 0)= -1 := by
 45539    change screenGram (frameMetricField (waveSolder a c) 0) (geometricJacobiColumns a c 0)= -1
 45540    have h := geometric_jacobi_gram a c 0
 45541    have he : screenGram (frameMetricField (waveSolder a c) 0)
 45542        (geometricJacobiColumns a c 0)=!![-1,0;0,-1] := by
 45543      simpa [centralNullCurve,jacobiOscillator] using h
 45544    rw [he]
 45545    ext i j
 45546    fin_cases i <;> fin_cases j <;> norm_num
 45547  
 45548  /-- The area rate follows from the existing geometric transport theorem.
 45549  No heat, entropy, matter coupling, or Clausius condition is used. -/
 45550  theorem optical_geometric_area_rate (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45551      ∀ᶠ t in 𝓝[<] (0:ℝ),
 45552        HasDerivAt
 45553          (inducedArea (frameMetricField (waveSolder a c)) centralNullCurve
 45554            (geometricJacobiColumns a c))
 45555          (vectorExpansion
 45556            (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45557            (opticalNullVelocity a c) (centralNullCurve t)*
 45558            inducedArea (frameMetricField (waveSolder a c)) centralNullCurve
 45559              (geometricJacobiColumns a c) t) t := by
 45560    have hg : SmoothMatrixOn (opticalCongruenceDomain a c)
 45561        (frameMetricField (waveSolder a c)) := by
 45562      intro i j
 45563      exact (frame_metric_smooth univ (waveSolder a c) (wave_solder_smooth a c) i j).mono
 45564        (subset_univ (opticalCongruenceDomain a c))
 45565    have hm : MetricCompatibleOn (opticalCongruenceDomain a c)
 45566        (frameMetricField (waveSolder a c))
 45567        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) :=
 45568      levi_civita_field_metric_compatible (opticalCongruenceDomain a c)
 45569        (optical_congruence_domain_open a c)
 45570        (frameMetricField (waveSolder a c)) (inverseFrameMetricField (waveInverseSolder a c))
 45571        (fun x _ => frame_metric_symmetric (waveSolder a c) x)
 45572        (fun x _ => inverse_frame_metric_left (waveSolder a c) (waveInverseSolder a c) x
 45573          (wave_solder_inverse a c x) (wave_inverse_solder a c x))
 45574        (fun x _ => inverse_frame_metric_right (waveSolder a c) (waveInverseSolder a c) x
 45575          (wave_solder_inverse a c x) (wave_inverse_solder a c x))
 45576    exact geometric_screen_area_rate (opticalCongruenceDomain a c)
 45577      (optical_congruence_domain_open a c)
 45578      (frameMetricField (waveSolder a c))
 45579      (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45580      (opticalNullVelocity a c) hg hm
 45581      (optical_null_velocity_geodesic_levi_civita a c ha hc)
 45582      centralNullCurve (opticalGeometricScreen a c ha hc)
 45583      ((optical_congruence_domain_eventually a c).filter_mono
 45584        (nhdsWithin_le_nhds (s := Iio (0:ℝ))))
 45585  
 45586  /-- An actual equilibrium screen for the specified plane-wave geometry.
 45587  The constructor has no state, matter, entropy, heat, or matching parameter. -/
 45588  def opticalEquilibriumScreen (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45589      EquilibriumScreenData univ (frameMetricField (waveSolder a c))
 45590        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 45591        0 centralNullDirection where
 45592    neighborhood := opticalCongruenceDomain a c
 45593    neighborhood_open := optical_congruence_domain_open a c
 45594    neighborhood_subset := subset_univ _
 45595    point_mem := optical_congruence_domain_origin a c
 45596    velocity := opticalNullVelocity a c
 45597    velocity_smooth := optical_null_velocity_smooth a c
 45598    velocity_at_point := by
 45599      simpa only [centralNullCurve,zero_smul] using optical_null_velocity_central a c 0
 45600    velocity_nonzero := fun x _ => optical_null_velocity_nonzero a c x
 45601    velocity_null := fun x _ => optical_null_velocity_null a c x
 45602    geodesic := optical_null_velocity_geodesic_levi_civita a c ha hc
 45603    equilibrium_gradient := optical_null_gradient_origin_levi_civita a c ha hc
 45604    curve := centralNullCurve
 45605    curve_zero := by simp [centralNullCurve]
 45606    curve_tangent := central_curve_derivative 0
 45607    screen := opticalGeometricScreen a c ha hc
 45608    screen_gram_zero := optical_geometric_screen_initial_gram a c ha hc
 45609    area_rate := optical_geometric_area_rate a c ha hc
 45610  
 45611  theorem optical_equilibrium_curve (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45612      (opticalEquilibriumScreen a c ha hc).curve=centralNullCurve := rfl
 45613  
 45614  theorem optical_equilibrium_columns (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 45615      (opticalEquilibriumScreen a c ha hc).screen.vectors=geometricJacobiColumns a c := rfl
 45616  
 45617  theorem optical_equilibrium_velocity_central (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (t : ℝ) :
 45618      (opticalEquilibriumScreen a c ha hc).velocity
 45619        ((opticalEquilibriumScreen a c ha hc).curve t)=centralNullDirection :=
 45620    optical_null_velocity_central a c t
 45621  
 45622  theorem optical_equilibrium_area (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (t : ℝ) :
 45623      inducedArea (frameMetricField (waveSolder a c))
 45624        (opticalEquilibriumScreen a c ha hc).curve
 45625        (opticalEquilibriumScreen a c ha hc).screen.vectors t=geometricJacobiArea a c t := rfl
 45626  
 45627  #print axioms opticalJacobiFrame
 45628  #print axioms opticalJacobiFrameInverse
 45629  #print axioms optical_frame_first_column
 45630  #print axioms optical_frame_columns
 45631  #print axioms optical_frame_right_inverse
 45632  #print axioms optical_frame_gram
 45633  #print axioms optical_frame_preserves_null_pairing
 45634  #print axioms opticalScreenCertificate
 45635  #print axioms optical_screen_transport
 45636  #print axioms opticalGeometricScreen
 45637  #print axioms optical_geometric_screen_initial_gram
 45638  #print axioms optical_geometric_area_rate
 45639  #print axioms opticalEquilibriumScreen
 45640  #print axioms optical_equilibrium_curve
 45641  #print axioms optical_equilibrium_columns
 45642  #print axioms optical_equilibrium_velocity_central
 45643  #print axioms optical_equilibrium_area
 45644  end
 45645  end ChatgptAudit.Optical043
 45646  ''',
 45647      "TGLExt/OpticalConstructedHeat.lean":
 45648  r'''-- ---------------------------------------------------------------------
 45649  -- PEDRA DA BANCADA CHATGPT — ENTREGA_043 (06/09/2026), transposta em 06/09/2026
 45650  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 45651  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 45652  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 45653  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 45654  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 45655  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 45656  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 45657  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 45658  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 45659  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 45660  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 45661  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 45662  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 45663  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 45664  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 45665  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 45666  -- ---------------------------------------------------------------------
 45667  import TGLExt.OpticalEquilibriumScreen
 45668  import TGLExt.OpticalHeatClausius
 45669  
 45670  set_option autoImplicit false
 45671  set_option maxHeartbeats 3000000
 45672  namespace ChatgptAudit.Optical043
 45673  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Flow019 ChatgptAudit.Flow020
 45674    ChatgptAudit.Wave029 ChatgptAudit.Optical036 ChatgptAudit.Heat041
 45675  open scoped Topology ContDiff
 45676  noncomputable section
 45677  
 45678  /-- The integral of any admissible extension agrees with the original integrand
 45679  on a sufficiently small past interval, not necessarily globally. -/
 45680  theorem past_integral_original_germ (f : ℝ → ℝ) (E : PastContinuousExtension f) :
 45681      pastIntegral E =ᶠ[𝓝[<] (0:ℝ)] (fun t => ∫ s in (0:ℝ)..t, f s) := by
 45682    obtain ⟨l,hl,hsub⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp E.matches_past
 45683    filter_upwards [Ioo_mem_nhdsLT hl] with t ht
 45684    apply intervalIntegral.integral_congr
 45685    intro s hs
 45686    have hst : s∈Icc t 0 := by
 45687      simpa only [uIcc_of_ge ht.2.le] using hs
 45688    by_cases hz : s=0
 45689    · subst s
 45690      exact E.at_zero
 45691    · exact hsub ⟨lt_of_lt_of_le ht.1 hst.1,lt_of_le_of_ne hst.2 hz⟩
 45692  
 45693  /-- The actual constructed flux, with no entropy or matching hypothesis. -/
 45694  theorem optical_screen_heat_flux (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45695      (rate mass t : ℝ) :
 45696      screenHeatFlux (opticalEquilibriumScreen a c ha hc) (waveMatter a c mass) rate t =
 45697        opticalHeatFlux a c rate mass t := by
 45698    unfold screenHeatFlux
 45699    rw [optical_equilibrium_velocity_central a c ha hc t]
 45700    change -rate*t*tensorQuad (waveMatter a c mass (centralNullCurve t)) centralNullDirection *
 45701      inducedArea (frameMetricField (waveSolder a c)) centralNullCurve
 45702        (geometricJacobiColumns a c) t = opticalHeatFlux a c rate mass t
 45703    exact (optical_heat_flux_geometric a c rate mass t).symm
 45704  
 45705  /-- This is constructedHeat of the explicit geometric screen, not heat defined
 45706  from an area or Clausius identity. -/
 45707  def opticalScreenHeat (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (rate mass : ℝ) : ℝ → ℝ :=
 45708    constructedHeat (opticalEquilibriumScreen a c ha hc) (waveMatter a c mass) rate
 45709      isOpen_univ (frame_metric_smooth univ (waveSolder a c) (wave_solder_smooth a c))
 45710      (fun i j => (wave_matter_smooth a c mass i j).differentiableOn (by simp))
 45711  
 45712  theorem optical_screen_heat_germ (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45713      (rate mass : ℝ) :
 45714      opticalScreenHeat a c ha hc rate mass =ᶠ[𝓝[<] (0:ℝ)] opticalHeat a c rate mass := by
 45715    have h := past_integral_original_germ
 45716      (screenHeatFlux (opticalEquilibriumScreen a c ha hc) (waveMatter a c mass) rate)
 45717      (screenHeatExtension (opticalEquilibriumScreen a c ha hc) (waveMatter a c mass) rate
 45718        isOpen_univ (frame_metric_smooth univ (waveSolder a c) (wave_solder_smooth a c))
 45719        (fun i j => (wave_matter_smooth a c mass i j).differentiableOn (by simp)))
 45720    filter_upwards [h] with t ht
 45721    calc
 45722      opticalScreenHeat a c ha hc rate mass t =
 45723          ∫ s in (0:ℝ)..t, screenHeatFlux (opticalEquilibriumScreen a c ha hc)
 45724            (waveMatter a c mass) rate s := ht
 45725      _ = opticalHeat a c rate mass t := by
 45726        unfold opticalHeat
 45727        apply intervalIntegral.integral_congr
 45728        intro s _
 45729        exact optical_screen_heat_flux a c ha hc rate mass s
 45730  
 45731  theorem optical_screen_heat_zero (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (rate mass : ℝ) :
 45732      opticalScreenHeat a c ha hc rate mass 0=0 :=
 45733    constructed_heat_zero _ _ _ _ _ _
 45734  
 45735  theorem optical_screen_heat_quadratic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45736      (rate mass : ℝ) :
 45737      Tendsto (fun t => opticalScreenHeat a c ha hc rate mass t/t^2)
 45738        (𝓝[<] 0) (𝓝 (-rate*mass/2)) := by
 45739    have h := constructed_heat_quadratic_limit
 45740      (opticalEquilibriumScreen a c ha hc) (waveMatter a c mass) rate
 45741      isOpen_univ (frame_metric_smooth univ (waveSolder a c) (wave_solder_smooth a c))
 45742      (fun i j => (wave_matter_smooth a c mass i j).differentiableOn (by simp))
 45743    have hw : ChatgptAudit.Coherent023.covectorRead waveCovector centralNullDirection = 1 :=
 45744      central_direction_frequency
 45745    simpa only [opticalScreenHeat,wave_matter_quad,hw,one_pow,mul_one] using h
 45746  
 45747  /-- The existing horizon balance primitive evaluated on the explicit screen. -/
 45748  def opticalScreenClausiusDefect (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45749      (rate mass eta : ℝ) : ℝ → ℝ :=
 45750    horizonBalancePrimitive rate eta
 45751      (inducedArea (frameMetricField (waveSolder a c))
 45752        (opticalEquilibriumScreen a c ha hc).curve
 45753        (opticalEquilibriumScreen a c ha hc).screen.vectors)
 45754      (opticalScreenHeat a c ha hc rate mass)
 45755  
 45756  theorem optical_screen_clausius_germ (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45757      (rate mass eta : ℝ) :
 45758      opticalScreenClausiusDefect a c ha hc rate mass eta =ᶠ[𝓝[<] (0:ℝ)]
 45759        opticalClausiusDefect a c rate mass eta := by
 45760    filter_upwards [optical_screen_heat_germ a c ha hc rate mass] with t ht
 45761    simp only [opticalScreenClausiusDefect,horizonBalancePrimitive,optical_equilibrium_area,
 45762      geometric_jacobi_area_zero,ht,opticalClausiusDefect]
 45763  
 45764  /-- The full coefficient before imposing any entropy-area or matter-curvature matching. -/
 45765  theorem optical_screen_clausius_quadratic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45766      (rate mass eta : ℝ) :
 45767      Tendsto (fun t => opticalScreenClausiusDefect a c ha hc rate mass eta t/t^2)
 45768        (𝓝[<] 0) (𝓝 (rate*(eta*(a+c)-2*Real.pi*mass)/(4*Real.pi))) := by
 45769    have hle : 𝓝[<] (0:ℝ) ≤ 𝓝[≠] (0:ℝ) :=
 45770      nhdsWithin_mono 0 (fun _ ht => ne_of_lt ht)
 45771    have hA := (geometric_area_quadratic_limit a c ha hc).mono_left hle
 45772    have h := (optical_screen_heat_quadratic_limit a c ha hc rate mass).sub
 45773      (hA.const_mul (rate/(2*Real.pi)*eta))
 45774    have hscalar : -rate*mass/2-(rate/(2*Real.pi)*eta)*(-(a+c)/2)=
 45775        rate*(eta*(a+c)-2*Real.pi*mass)/(4*Real.pi) := by
 45776      field_simp [Real.pi_ne_zero]
 45777      ring
 45778    rw [hscalar] at h
 45779    have he : (fun t => opticalScreenClausiusDefect a c ha hc rate mass eta t/t^2) =ᶠ[𝓝[<] (0:ℝ)]
 45780        (fun t => opticalScreenHeat a c ha hc rate mass t/t^2-
 45781          (rate/(2*Real.pi)*eta)*((geometricJacobiArea a c t-1)/t^2)) := by
 45782      apply Filter.Eventually.of_forall
 45783      intro t
 45784      simp only [opticalScreenClausiusDefect,horizonBalancePrimitive,optical_equilibrium_area,
 45785        geometric_jacobi_area_zero]
 45786      ring
 45787    exact (tendsto_congr' he).2 h
 45788  
 45789  /-- The geometric construction does not erase the independent matching condition. -/
 45790  theorem optical_screen_quadratic_balance_iff (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45791      (rate mass eta : ℝ) (hrate : rate≠0) :
 45792      Tendsto (fun t => opticalScreenClausiusDefect a c ha hc rate mass eta t/t^2)
 45793        (𝓝[<] 0) (𝓝 0) ↔ eta*(a+c)=2*Real.pi*mass := by
 45794    constructor
 45795    · intro hz
 45796      have h := tendsto_nhds_unique
 45797        (optical_screen_clausius_quadratic_limit a c ha hc rate mass eta) hz
 45798      have hm := congrArg (fun y : ℝ => y*(4*Real.pi)) h
 45799      rw [div_mul_cancel₀ _ (mul_ne_zero (by norm_num) Real.pi_ne_zero),zero_mul] at hm
 45800      exact sub_eq_zero.mp ((mul_eq_zero.mp hm).resolve_left hrate)
 45801    · intro hmatch
 45802      simpa only [hmatch,sub_self,mul_zero,zero_div] using
 45803        optical_screen_clausius_quadratic_limit a c ha hc rate mass eta
 45804  
 45805  theorem optical_screen_clausius_quartic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45806      (rate mass eta : ℝ) (hmatch : eta*(a+c)=2*Real.pi*mass) :
 45807      Tendsto (fun t => opticalScreenClausiusDefect a c ha hc rate mass eta t/t^4)
 45808        (𝓝[<] 0) (𝓝 (rate*eta*(a^2+c^2)/(24*Real.pi))) := by
 45809    have h := (optical_clausius_quartic_limit a c rate mass eta ha hc hmatch).mono_left
 45810      (nhdsWithin_mono 0 (fun _ ht => ne_of_lt ht))
 45811    have he : (fun t => opticalScreenClausiusDefect a c ha hc rate mass eta t/t^4) =ᶠ[𝓝[<] (0:ℝ)]
 45812        (fun t => opticalClausiusDefect a c rate mass eta t/t^4) := by
 45813      filter_upwards [optical_screen_clausius_germ a c ha hc rate mass eta] with t ht
 45814      rw [ht]
 45815    exact (tendsto_congr' he).2 h
 45816  
 45817  theorem optical_screen_clausius_eventually_positive (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45818      (rate mass eta : ℝ) (hrate : 0<rate) (heta : 0<eta)
 45819      (hcurvature : 0<a+c) (hmatch : eta*(a+c)=2*Real.pi*mass) :
 45820      ∀ᶠ t in 𝓝[<] (0:ℝ), 0<opticalScreenClausiusDefect a c ha hc rate mass eta t := by
 45821    have hp := (optical_clausius_eventually_positive a c rate mass eta
 45822      ha hc hrate heta hcurvature hmatch).filter_mono
 45823        (nhdsWithin_mono 0 (fun _ ht => ne_of_lt ht))
 45824    filter_upwards [optical_screen_clausius_germ a c ha hc rate mass eta,hp] with t ht hpos
 45825    rw [ht]
 45826    exact hpos
 45827  
 45828  theorem optical_screen_clausius_not_eventually_zero (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 45829      (rate mass eta : ℝ) (hrate : 0<rate) (heta : 0<eta)
 45830      (hcurvature : 0<a+c) (hmatch : eta*(a+c)=2*Real.pi*mass) :
 45831      ¬ ∀ᶠ t in 𝓝[<] (0:ℝ), opticalScreenClausiusDefect a c ha hc rate mass eta t=0 := by
 45832    intro hz
 45833    have hp := optical_screen_clausius_eventually_positive a c ha hc rate mass eta
 45834      hrate heta hcurvature hmatch
 45835    obtain ⟨t,ht,hzero⟩ := (hp.and hz).exists
 45836    exact (ne_of_gt ht) hzero
 45837  
 45838  /-- Geometry exists in this flat control, while nonzero matter forbids quadratic balance. -/
 45839  theorem flat_screen_not_quadratically_balanced (rate mass eta : ℝ)
 45840      (hrate : rate≠0) (hmass : mass≠0) :
 45841      ¬ Tendsto (fun t => opticalScreenClausiusDefect 0 0 (by norm_num) (by norm_num)
 45842        rate mass eta t/t^2) (𝓝[<] 0) (𝓝 0) := by
 45843    intro h
 45844    have hm := (optical_screen_quadratic_balance_iff 0 0 (by norm_num) (by norm_num)
 45845      rate mass eta hrate).1 h
 45846    exact hmass (flat_matching_forces_zero_mass eta mass hm)
 45847  
 45848  theorem optical_equilibrium_flat_area (t : ℝ) :
 45849      inducedArea (frameMetricField (waveSolder 0 0))
 45850        (opticalEquilibriumScreen 0 0 (by norm_num) (by norm_num)).curve
 45851        (opticalEquilibriumScreen 0 0 (by norm_num) (by norm_num)).screen.vectors t=1 := by
 45852    rw [optical_equilibrium_area,geometric_jacobi_area_abs]
 45853    simp [opticalJacobiArea,jacobiOscillator]
 45854  
 45855  #print axioms past_integral_original_germ
 45856  #print axioms optical_screen_heat_flux
 45857  #print axioms opticalScreenHeat
 45858  #print axioms optical_screen_heat_germ
 45859  #print axioms optical_screen_heat_zero
 45860  #print axioms optical_screen_heat_quadratic_limit
 45861  #print axioms opticalScreenClausiusDefect
 45862  #print axioms optical_screen_clausius_germ
 45863  #print axioms optical_screen_clausius_quadratic_limit
 45864  #print axioms optical_screen_quadratic_balance_iff
 45865  #print axioms optical_screen_clausius_quartic_limit
 45866  #print axioms optical_screen_clausius_eventually_positive
 45867  #print axioms optical_screen_clausius_not_eventually_zero
 45868  #print axioms flat_screen_not_quadratically_balanced
 45869  #print axioms optical_equilibrium_flat_area
 45870  end
 45871  end ChatgptAudit.Optical043
 45872  ''',
 45873      # ===== v327: ENTREGAS 039..041 DA BANCADA CHATGPT (06/09/2026) — 11 pedras =====
 45874      # 039: cone local e filtro (Herm2, rigidez quadratica condicional, filtro/fase dos logaritmos, reducao global).
 45875      # 040 (ORDEM_009): OBSTRUCAO PRECISA — nenhum relogio canonico (modular, Fisher lambda_F, entropico lambda_D,
 45876      # afim) passa o casamento QUARTICO na familia de um sitio (todos preservam o quadratico); area NAO e escalar
 45877      # so da algebra+estado; H3 habitante OPEN (o tipo serviu para PROVAR o negativo). 041: fluxo de calor efetivo
 45878      # Q(t) ligado a metrica/Jacobi; igualdade finita FALHA (C/t^4 > 0), infinitesimal compativel.
 45879      # [REAL/DERIVED/INPUT/OPEN]: area fisica, EquilibriumScreenData compativel, reconstrucao geral OPEN.
 45880      # Auditoria: hashes 100%; 3/3 auditores; recompilacao independente 11/11 trio; guarda; ORDEM_008 cumprida.
 45881      "TGLExt/HermitianLocalCoordinates.lean":
 45882  r'''-- ---------------------------------------------------------------------
 45883  -- PEDRA DA BANCADA CHATGPT — ENTREGA_039 (06/09/2026), transposta em 06/09/2026
 45884  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 45885  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 45886  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 45887  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 45888  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 45889  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 45890  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 45891  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 45892  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 45893  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 45894  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 45895  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 45896  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 45897  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 45898  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 45899  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 45900  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 45901  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 45902  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 45903  -- ---------------------------------------------------------------------
 45904  import Mathlib
 45905  
 45906  set_option autoImplicit false
 45907  set_option maxHeartbeats 2000000
 45908  
 45909  namespace ChatgptAudit.Cone039
 45910  open Matrix
 45911  open scoped ComplexOrder
 45912  noncomputable section
 45913  
 45914  def hermitianMatrix (t x y z : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 45915    !![((t+z : ℝ) : ℂ), (x : ℂ)-Complex.I*(y : ℂ);
 45916      (x : ℂ)+Complex.I*(y : ℂ), ((t-z : ℝ) : ℂ)]
 45917  
 45918  def matrixCoordinates (A : Matrix (Fin 2) (Fin 2) ℂ) : Fin 4 → ℝ :=
 45919    ![((A 0 0).re+(A 1 1).re)/2, (A 0 1).re, -(A 0 1).im,
 45920      ((A 0 0).re-(A 1 1).re)/2]
 45921  
 45922  def rankOneMatrix (v : Fin 2 → ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
 45923    Matrix.vecMulVec v (star v)
 45924  
 45925  theorem hermitian_isHermitian (t x y z : ℝ) :
 45926      (hermitianMatrix t x y z).IsHermitian := by
 45927    ext i j
 45928    fin_cases i <;> fin_cases j <;>
 45929      simp [hermitianMatrix, Matrix.conjTranspose_apply, star_add,
 45930        star_mul, mul_comm, sub_eq_add_neg]
 45931  
 45932  theorem hermitian_det (t x y z : ℝ) :
 45933      (hermitianMatrix t x y z).det = ((t^2-x^2-y^2-z^2 : ℝ) : ℂ) := by
 45934    rw [Matrix.det_fin_two]
 45935    simp only [hermitianMatrix, Matrix.of_apply, Matrix.cons_val_zero,
 45936      Matrix.cons_val_one]
 45937    push_cast
 45938    linear_combination (y : ℂ)^2 * Complex.I_sq
 45939  
 45940  theorem hermitian_trace (t x y z : ℝ) :
 45941      (hermitianMatrix t x y z).trace = ((2*t : ℝ) : ℂ) := by
 45942    simp [Matrix.trace, hermitianMatrix, Fin.sum_univ_two]
 45943    ring
 45944  
 45945  theorem hermitian_identity : hermitianMatrix 1 0 0 0 = 1 := by
 45946    ext i j
 45947    fin_cases i <;> fin_cases j <;> norm_num [hermitianMatrix]
 45948  
 45949  theorem coords_of_hermitian (t x y z : ℝ) :
 45950      matrixCoordinates (hermitianMatrix t x y z) = ![t,x,y,z] := by
 45951    ext i
 45952    fin_cases i <;>
 45953      simp [matrixCoordinates, hermitianMatrix, Complex.mul_re, Complex.mul_im]
 45954  
 45955  theorem hermitian_of_coords (A : Matrix (Fin 2) (Fin 2) ℂ) (hA : A.IsHermitian) :
 45956      hermitianMatrix (matrixCoordinates A 0) (matrixCoordinates A 1)
 45957        (matrixCoordinates A 2) (matrixCoordinates A 3) = A := by
 45958    have h00 : (A 0 0).im = 0 := by
 45959      have h := congrArg Complex.im (hA.apply 0 0)
 45960      simp only [Complex.star_def, Complex.conj_im] at h
 45961      linarith
 45962    have h11 : (A 1 1).im = 0 := by
 45963      have h := congrArg Complex.im (hA.apply 1 1)
 45964      simp only [Complex.star_def, Complex.conj_im] at h
 45965      linarith
 45966    have h10 := hA.apply 1 0
 45967    ext i j
 45968    fin_cases i <;> fin_cases j <;>
 45969      apply Complex.ext <;>
 45970      simp [hermitianMatrix, matrixCoordinates, h00, h11, ←h10,
 45971        Complex.mul_re, Complex.mul_im] <;> ring
 45972  
 45973  theorem hermitian_coordinates_unique (t x y z t' x' y' z' : ℝ)
 45974      (h : hermitianMatrix t x y z = hermitianMatrix t' x' y' z') :
 45975      t=t' ∧ x=x' ∧ y=y' ∧ z=z' := by
 45976    have hc := congrArg matrixCoordinates h
 45977    rw [coords_of_hermitian, coords_of_hermitian] at hc
 45978    exact ⟨congrFun hc 0, congrFun hc 1, congrFun hc 2, congrFun hc 3⟩
 45979  
 45980  theorem rank_one_positive (v : Fin 2 → ℂ) :
 45981      (rankOneMatrix v).PosSemidef :=
 45982    Matrix.posSemidef_vecMulVec_self_star v
 45983  
 45984  theorem rank_one_hermitian (v : Fin 2 → ℂ) :
 45985      (rankOneMatrix v).IsHermitian :=
 45986    (rank_one_positive v).isHermitian
 45987  
 45988  theorem rank_one_det (v : Fin 2 → ℂ) : (rankOneMatrix v).det = 0 := by
 45989    simp [rankOneMatrix, Matrix.det_fin_two, Matrix.vecMulVec]
 45990    ring
 45991  
 45992  theorem rank_one_coordinates_null (v : Fin 2 → ℂ) :
 45993      (matrixCoordinates (rankOneMatrix v) 0)^2 =
 45994        (matrixCoordinates (rankOneMatrix v) 1)^2+
 45995        (matrixCoordinates (rankOneMatrix v) 2)^2+
 45996        (matrixCoordinates (rankOneMatrix v) 3)^2 := by
 45997    have h := hermitian_det (matrixCoordinates (rankOneMatrix v) 0)
 45998      (matrixCoordinates (rankOneMatrix v) 1)
 45999      (matrixCoordinates (rankOneMatrix v) 2)
 46000      (matrixCoordinates (rankOneMatrix v) 3)
 46001    rw [hermitian_of_coords _ (rank_one_hermitian v), rank_one_det] at h
 46002    have hr := congrArg Complex.re h
 46003    simp only [Complex.zero_re, Complex.ofReal_re] at hr
 46004    linarith
 46005  
 46006  #print axioms hermitianMatrix
 46007  #print axioms matrixCoordinates
 46008  #print axioms rankOneMatrix
 46009  #print axioms hermitian_isHermitian
 46010  #print axioms hermitian_det
 46011  #print axioms hermitian_trace
 46012  #print axioms hermitian_identity
 46013  #print axioms coords_of_hermitian
 46014  #print axioms hermitian_of_coords
 46015  #print axioms hermitian_coordinates_unique
 46016  #print axioms rank_one_positive
 46017  #print axioms rank_one_hermitian
 46018  #print axioms rank_one_det
 46019  #print axioms rank_one_coordinates_null
 46020  
 46021  end
 46022  end ChatgptAudit.Cone039
 46023  ''',
 46024      "TGLExt/HermitianConeRigidity.lean":
 46025  r'''-- ---------------------------------------------------------------------
 46026  -- PEDRA DA BANCADA CHATGPT — ENTREGA_039 (06/09/2026), transposta em 06/09/2026
 46027  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 46028  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 46029  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 46030  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 46031  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 46032  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 46033  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 46034  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 46035  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 46036  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 46037  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 46038  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 46039  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 46040  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 46041  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 46042  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 46043  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 46044  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 46045  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 46046  -- ---------------------------------------------------------------------
 46047  import TGLExt.HermitianLocalCoordinates
 46048  import TGLExt.GeneralNullCone
 46049  
 46050  set_option autoImplicit false
 46051  set_option maxHeartbeats 1800000
 46052  
 46053  namespace ChatgptAudit.Cone039
 46054  
 46055  open Matrix
 46056  open scoped ComplexOrder
 46057  
 46058  noncomputable section
 46059  
 46060  /-- A real quadratic reading of the four coordinates of a local matrix.
 46061      The ten coefficients are unrestricted until the cone condition is imposed. -/
 46062  def hermitianQuadratic (a b c d e f g h i j : ℝ)
 46063      (A : Matrix (Fin 2) (Fin 2) ℂ) : ℝ :=
 46064    ChatgptAudit.symmetricForm4 a b c d e f g h i j
 46065      (matrixCoordinates A 0) (matrixCoordinates A 1)
 46066      (matrixCoordinates A 2) (matrixCoordinates A 3)
 46067  
 46068  theorem hermitian_quadratic_coordinates (a b c d e f g h i j t x y z : ℝ) :
 46069      hermitianQuadratic a b c d e f g h i j (hermitianMatrix t x y z) =
 46070        ChatgptAudit.symmetricForm4 a b c d e f g h i j t x y z := by
 46071    simp [hermitianQuadratic, coords_of_hermitian]
 46072  
 46073  theorem hermitian_quadratic_identity (a b c d e f g h i j : ℝ) :
 46074      hermitianQuadratic a b c d e f g h i j 1 = a := by
 46075    norm_num [hermitianQuadratic, matrixCoordinates,
 46076      ChatgptAudit.symmetricForm4, Matrix.one_apply,
 46077      Matrix.cons_val_two, Matrix.cons_val_three, Matrix.head_cons, Matrix.tail_cons]
 46078  
 46079  /-- Nine evaluations on positive outer products fix the nine coefficient ratios.
 46080      This uses only the local matrix cone, without a spacetime metric hypothesis. -/
 46081  theorem rank_one_vanishing_coefficients (a b c d e f g h i j : ℝ)
 46082      (hq : ∀ v : Fin 2 → ℂ,
 46083        hermitianQuadratic a b c d e f g h i j (rankOneMatrix v) = 0) :
 46084      b = -a ∧ c = -a ∧ d = -a ∧
 46085        e = 0 ∧ f = 0 ∧ g = 0 ∧ h = 0 ∧ i = 0 ∧ j = 0 := by
 46086    have h1 := hq ![1, 1]
 46087    have h2 := hq ![1, -1]
 46088    have h3 := hq ![1, Complex.I]
 46089    have h4 := hq ![1, -Complex.I]
 46090    have h5 := hq ![1, 0]
 46091    have h6 := hq ![0, 1]
 46092    have h7 := hq ![1 + 2 * Complex.I, 1 - 2 * Complex.I]
 46093    have h8 := hq ![2, 1]
 46094    have h9 := hq ![2, Complex.I]
 46095    norm_num [hermitianQuadratic, matrixCoordinates, rankOneMatrix,
 46096      Matrix.vecMulVec, Complex.star_def, Complex.mul_re, Complex.mul_im,
 46097      ChatgptAudit.symmetricForm4, Matrix.cons_val_two, Matrix.cons_val_three,
 46098      Matrix.head_cons, Matrix.tail_cons] at h1 h2 h3 h4 h5 h6 h7 h8 h9
 46099    have he : e = 0 := by linarith
 46100    have hf : f = 0 := by linarith
 46101    have hg : g = 0 := by linarith
 46102    have hb : b = -a := by linarith
 46103    have hc : c = -a := by linarith
 46104    have hd : d = -a := by linarith
 46105    have hh : h = 0 := by linarith
 46106    have hi : i = 0 := by linarith
 46107    have hj : j = 0 := by linarith
 46108    exact ⟨hb, hc, hd, he, hf, hg, hh, hi, hj⟩
 46109  
 46110  /-- Vanishing on the local positive outer-product cone selects the determinant
 46111      quadratic form up to its coefficient at the identity. -/
 46112  theorem rank_one_quadratic_rigidity (a b c d e f g h i j : ℝ)
 46113      (hq : ∀ v : Fin 2 → ℂ,
 46114        hermitianQuadratic a b c d e f g h i j (rankOneMatrix v) = 0)
 46115      (t x y z : ℝ) :
 46116      hermitianQuadratic a b c d e f g h i j (hermitianMatrix t x y z) =
 46117        a * (t^2 - x^2 - y^2 - z^2) := by
 46118    obtain ⟨hb, hc, hd, he, hf, hg, hh, hi, hj⟩ :=
 46119      rank_one_vanishing_coefficients a b c d e f g h i j hq
 46120    rw [hermitian_quadratic_coordinates]
 46121    simp only [ChatgptAudit.symmetricForm4, hb, hc, hd, he, hf, hg, hh, hi, hj]
 46122    ring
 46123  
 46124  /-- The same conclusion from all positive singular local matrices.
 46125      Zero is allowed, so no separate operator-rank convention is required. -/
 46126  theorem positive_singular_quadratic_rigidity (a b c d e f g h i j : ℝ)
 46127      (hq : ∀ A : Matrix (Fin 2) (Fin 2) ℂ,
 46128        A.PosSemidef → Matrix.det A = 0 →
 46129          hermitianQuadratic a b c d e f g h i j A = 0)
 46130      (t x y z : ℝ) :
 46131      hermitianQuadratic a b c d e f g h i j (hermitianMatrix t x y z) =
 46132        a * (t^2 - x^2 - y^2 - z^2) :=
 46133    rank_one_quadratic_rigidity a b c d e f g h i j
 46134      (fun v => hq (rankOneMatrix v) (rank_one_positive v) (rank_one_det v)) t x y z
 46135  
 46136  /-- Positivity at the identity selects the positive overall scale.
 46137      It does not normalize that scale or identify a physical tangent space. -/
 46138  theorem positive_singular_rigidity_positive_scale (a b c d e f g h i j : ℝ)
 46139      (hq : ∀ A : Matrix (Fin 2) (Fin 2) ℂ,
 46140        A.PosSemidef → Matrix.det A = 0 →
 46141          hermitianQuadratic a b c d e f g h i j A = 0)
 46142      (hI : 0 < hermitianQuadratic a b c d e f g h i j 1) :
 46143      0 < a ∧ ∀ t x y z : ℝ,
 46144        hermitianQuadratic a b c d e f g h i j (hermitianMatrix t x y z) =
 46145          a * (t^2 - x^2 - y^2 - z^2) := by
 46146    refine ⟨?_, positive_singular_quadratic_rigidity a b c d e f g h i j hq⟩
 46147    simpa only [hermitian_quadratic_identity] using hI
 46148  
 46149  /-- A literal trace-square reading, used to distinguish positivity from cone nullity. -/
 46150  def traceSquareReading (A : Matrix (Fin 2) (Fin 2) ℂ) : ℝ :=
 46151    (Matrix.trace (A * A)).re
 46152  
 46153  theorem trace_square_hermitian_coordinates (t x y z : ℝ) :
 46154      traceSquareReading (hermitianMatrix t x y z) =
 46155        2 * (t^2 + x^2 + y^2 + z^2) := by
 46156    norm_num [traceSquareReading, hermitianMatrix, Matrix.trace,
 46157      Matrix.mul_apply, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im]
 46158    ring
 46159  
 46160  theorem trace_square_identity_positive : 0 < traceSquareReading 1 := by
 46161    norm_num [traceSquareReading, Matrix.trace, Fin.sum_univ_two]
 46162  
 46163  theorem trace_square_rank_one_control :
 46164      traceSquareReading (rankOneMatrix (![1, 0] : Fin 2 → ℂ)) = 1 := by
 46165    norm_num [traceSquareReading, rankOneMatrix, Matrix.vecMulVec,
 46166      Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two, Complex.star_def]
 46167  
 46168  /-- A positive quadratic reading of Hermitian coordinates need not vanish
 46169      on positive singular matrices; the explicit projection is a counterexample. -/
 46170  theorem trace_square_not_positive_singular_vanishing :
 46171      ¬ (∀ A : Matrix (Fin 2) (Fin 2) ℂ,
 46172        A.PosSemidef → Matrix.det A = 0 → traceSquareReading A = 0) := by
 46173    intro h
 46174    have hz := h (rankOneMatrix (![1, 0] : Fin 2 → ℂ))
 46175      (rank_one_positive _) (rank_one_det _)
 46176    rw [trace_square_rank_one_control] at hz
 46177    norm_num at hz
 46178  
 46179  #print axioms hermitianQuadratic
 46180  #print axioms hermitian_quadratic_coordinates
 46181  #print axioms hermitian_quadratic_identity
 46182  #print axioms rank_one_vanishing_coefficients
 46183  #print axioms rank_one_quadratic_rigidity
 46184  #print axioms positive_singular_quadratic_rigidity
 46185  #print axioms positive_singular_rigidity_positive_scale
 46186  #print axioms traceSquareReading
 46187  #print axioms trace_square_hermitian_coordinates
 46188  #print axioms trace_square_identity_positive
 46189  #print axioms trace_square_rank_one_control
 46190  #print axioms trace_square_not_positive_singular_vanishing
 46191  
 46192  end
 46193  
 46194  end ChatgptAudit.Cone039
 46195  ''',
 46196      "TGLExt/LocalFilterLorentzAction.lean":
 46197  r'''-- ---------------------------------------------------------------------
 46198  -- PEDRA DA BANCADA CHATGPT — ENTREGA_039 (06/09/2026), transposta em 06/09/2026
 46199  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 46200  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 46201  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 46202  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 46203  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 46204  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 46205  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 46206  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 46207  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 46208  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 46209  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 46210  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 46211  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 46212  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 46213  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 46214  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 46215  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 46216  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 46217  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 46218  -- ---------------------------------------------------------------------
 46219  import TGLExt.HermitianLocalCoordinates
 46220  import TGLExt.LikelihoodPreparedState
 46221  
 46222  set_option autoImplicit false
 46223  set_option maxHeartbeats 5000000
 46224  
 46225  namespace ChatgptAudit.Cone039
 46226  open Matrix TGLExt ChatgptAudit.Cocycle030 ChatgptAudit.Profile026
 46227  open scoped Matrix.Norms.Operator
 46228  noncomputable section
 46229  
 46230  def localDiagonalLog (ell0 ell1 : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 46231    Matrix.diagonal ![(ell0 : ℂ), (ell1 : ℂ)]
 46232  
 46233  def normalizedLocalFilter (ell0 ell1 : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 46234    Matrix.diagonal ![(Real.exp ((ell0-ell1)/4) : ℂ),
 46235      (Real.exp (-((ell0-ell1)/4)) : ℂ)]
 46236  
 46237  theorem local_diagonal_log_existing (p q : ℝ) :
 46238      localDiagonalLog (Real.log q-Real.log p)
 46239        (Real.log (1-q)-Real.log (1-p)) = matrixLogRatio (siteW p) (siteW q) := by
 46240    ext i j
 46241    fin_cases i <;> fin_cases j <;>
 46242      norm_num [localDiagonalLog, matrixLogRatio, siteW, Matrix.diagonal_apply]
 46243  
 46244  theorem complex_half_real_exp (ell : ℝ) :
 46245      NormedSpace.exp ((1/2 : ℂ)*(ell : ℂ)) = (Real.exp (ell/2) : ℂ) := by
 46246    rw [← Complex.exp_eq_exp_ℂ]
 46247    have he : (1/2 : ℂ)*(ell : ℂ) = ((ell/2 : ℝ) : ℂ) := by
 46248      push_cast
 46249      ring
 46250    rw [he, ← Complex.ofReal_exp]
 46251  
 46252  theorem local_diagonal_half_exp (ell0 ell1 : ℝ) :
 46253      NormedSpace.exp ((1/2 : ℂ) • localDiagonalLog ell0 ell1) =
 46254        Matrix.diagonal ![(Real.exp (ell0/2) : ℂ), (Real.exp (ell1/2) : ℂ)] := by
 46255    unfold localDiagonalLog
 46256    rw [← Matrix.diagonal_smul, Matrix.exp_diagonal]
 46257    congr 1
 46258    funext i
 46259    simp only [Pi.coe_exp]
 46260    fin_cases i
 46261    · change NormedSpace.exp ((1/2 : ℂ)*(ell0 : ℂ)) = (Real.exp (ell0/2) : ℂ)
 46262      exact complex_half_real_exp ell0
 46263    · change NormedSpace.exp ((1/2 : ℂ)*(ell1 : ℂ)) = (Real.exp (ell1/2) : ℂ)
 46264      exact complex_half_real_exp ell1
 46265  
 46266  theorem normalized_local_filter_as_exponential (ell0 ell1 : ℝ) :
 46267      normalizedLocalFilter ell0 ell1 =
 46268        (Real.exp (-(ell0+ell1)/4) : ℂ) •
 46269          NormedSpace.exp ((1/2 : ℂ) • localDiagonalLog ell0 ell1) := by
 46270    have h0 : Real.exp ((ell0-ell1)/4) =
 46271        Real.exp (-(ell0+ell1)/4)*Real.exp (ell0/2) := by
 46272      rw [← Real.exp_add]
 46273      congr 1
 46274      ring
 46275    have h1 : Real.exp (-((ell0-ell1)/4)) =
 46276        Real.exp (-(ell0+ell1)/4)*Real.exp (ell1/2) := by
 46277      rw [← Real.exp_add]
 46278      congr 1
 46279      ring
 46280    rw [local_diagonal_half_exp]
 46281    ext i j
 46282    fin_cases i <;> fin_cases j <;>
 46283      simp [normalizedLocalFilter, h0, h1, Complex.ofReal_mul]
 46284  
 46285  /-- The diagonal filter is the determinant normalization of the existing
 46286      likelihood filter, not a replacement state preparation. -/
 46287  theorem normalized_local_filter_from_relative (p q : ℝ)
 46288      (hp0 : 0<p) (hp1 : p<1) (hq0 : 0<q) (hq1 : q<1) :
 46289      normalizedLocalFilter (Real.log q-Real.log p)
 46290        (Real.log (1-q)-Real.log (1-p)) =
 46291        (Real.exp (-((Real.log q-Real.log p)+
 46292          (Real.log (1-q)-Real.log (1-p)))/4) : ℂ) •
 46293            relativeFilter (siteW p) (siteW q) := by
 46294    rw [normalized_local_filter_as_exponential, local_diagonal_log_existing,
 46295      matrix_half_log_filter _ _ (siteW_pos hp0 hp1) (siteW_pos hq0 hq1)]
 46296  
 46297  theorem pair_diagonal_congruence (a b : ℂ) (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46298      Matrix.diagonal ![a,b] * X * (Matrix.diagonal ![a,b])ᴴ =
 46299        !![(a*star a)*X 0 0, (a*star b)*X 0 1;
 46300          (b*star a)*X 1 0, (b*star b)*X 1 1] := by
 46301    ext i j
 46302    fin_cases i <;> fin_cases j <;>
 46303      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> ring
 46304  
 46305  theorem local_filter_exponential_products (ell0 ell1 : ℝ) :
 46306      (Real.exp ((ell0-ell1)/4) : ℂ)*(Real.exp ((ell0-ell1)/4) : ℂ) =
 46307          (Real.exp ((ell0-ell1)/2) : ℂ) ∧
 46308      (Real.exp (-((ell0-ell1)/4)) : ℂ)*(Real.exp (-((ell0-ell1)/4)) : ℂ) =
 46309          (Real.exp (-((ell0-ell1)/2)) : ℂ) ∧
 46310      (Real.exp ((ell0-ell1)/4) : ℂ)*(Real.exp (-((ell0-ell1)/4)) : ℂ) = 1 := by
 46311    have hp : Real.exp ((ell0-ell1)/4)*Real.exp ((ell0-ell1)/4) =
 46312        Real.exp ((ell0-ell1)/2) := by
 46313      rw [← Real.exp_add]
 46314      congr 1
 46315      ring
 46316    have hm : Real.exp (-((ell0-ell1)/4))*Real.exp (-((ell0-ell1)/4)) =
 46317        Real.exp (-((ell0-ell1)/2)) := by
 46318      rw [← Real.exp_add]
 46319      congr 1
 46320      ring
 46321    have hc : Real.exp ((ell0-ell1)/4)*Real.exp (-((ell0-ell1)/4)) = 1 := by
 46322      rw [← Real.exp_add]
 46323      simp
 46324    exact ⟨by exact_mod_cast hp, by exact_mod_cast hm, by exact_mod_cast hc⟩
 46325  
 46326  theorem normalized_local_filter_selfadjoint (ell0 ell1 : ℝ) :
 46327      (normalizedLocalFilter ell0 ell1)ᴴ = normalizedLocalFilter ell0 ell1 := by
 46328    ext i j
 46329    fin_cases i <;> fin_cases j
 46330    · change star (Real.exp ((ell0-ell1)/4) : ℂ) = (Real.exp ((ell0-ell1)/4) : ℂ)
 46331      exact Complex.conj_ofReal _
 46332    · change star (0 : ℂ) = 0
 46333      simp
 46334    · change star (0 : ℂ) = 0
 46335      simp
 46336    · change star (Real.exp (-((ell0-ell1)/4)) : ℂ) =
 46337        (Real.exp (-((ell0-ell1)/4)) : ℂ)
 46338      exact Complex.conj_ofReal _
 46339  
 46340  theorem normalized_local_filter_det (ell0 ell1 : ℝ) :
 46341      (normalizedLocalFilter ell0 ell1).det = 1 := by
 46342    obtain ⟨_,_,hc⟩ := local_filter_exponential_products ell0 ell1
 46343    simpa [normalizedLocalFilter, Matrix.det_fin_two] using hc
 46344  
 46345  theorem normalized_local_filter_preserves_det (ell0 ell1 : ℝ)
 46346      (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46347      (normalizedLocalFilter ell0 ell1 * X * (normalizedLocalFilter ell0 ell1)ᴴ).det =
 46348        X.det := by
 46349    simp only [Matrix.det_mul, Matrix.det_conjTranspose, normalized_local_filter_det,
 46350      star_one, one_mul, mul_one]
 46351  
 46352  /-- A congruence on local Hermitian matrices, with rapidity (ell0-ell1)/2.
 46353      It is not an identification with a unitary modular action on Hilbert vectors. -/
 46354  theorem normalized_local_filter_boost (ell0 ell1 t x y z : ℝ) :
 46355      normalizedLocalFilter ell0 ell1 * hermitianMatrix t x y z *
 46356          (normalizedLocalFilter ell0 ell1)ᴴ =
 46357        hermitianMatrix
 46358          (Real.cosh ((ell0-ell1)/2)*t+Real.sinh ((ell0-ell1)/2)*z) x y
 46359          (Real.sinh ((ell0-ell1)/2)*t+Real.cosh ((ell0-ell1)/2)*z) := by
 46360    obtain ⟨hp,hm,hc⟩ := local_filter_exponential_products ell0 ell1
 46361    have hcr : (Real.exp (-((ell0-ell1)/4)) : ℂ)*
 46362        (Real.exp ((ell0-ell1)/4) : ℂ)=1 := by simpa only [mul_comm] using hc
 46363    unfold normalizedLocalFilter
 46364    rw [pair_diagonal_congruence]
 46365    simp only [Complex.star_def, Complex.conj_ofReal, hp, hm, hc, hcr, one_mul]
 46366    ext i j
 46367    fin_cases i <;> fin_cases j <;>
 46368      norm_num [hermitianMatrix, Real.cosh_eq, Real.sinh_eq] <;> ring
 46369  
 46370  theorem normalized_local_filter_identity (ell0 ell1 : ℝ) :
 46371      normalizedLocalFilter ell0 ell1 * 1 * (normalizedLocalFilter ell0 ell1)ᴴ =
 46372        Matrix.diagonal ![(Real.exp ((ell0-ell1)/2) : ℂ),
 46373          (Real.exp (-((ell0-ell1)/2)) : ℂ)] := by
 46374    have h := normalized_local_filter_boost ell0 ell1 1 0 0 0
 46375    rw [hermitian_identity] at h
 46376    simp only [mul_one, mul_zero, add_zero] at h
 46377    rw [mul_one]
 46378    rw [h]
 46379    ext i j
 46380    fin_cases i <;> fin_cases j <;>
 46381      simp [hermitianMatrix, Real.cosh_add_sinh, Real.cosh_sub_sinh]
 46382  
 46383  theorem normalized_local_filter_not_unital (ell0 ell1 : ℝ)
 46384      (hchi : (ell0-ell1)/2≠0) :
 46385      normalizedLocalFilter ell0 ell1 * 1 * (normalizedLocalFilter ell0 ell1)ᴴ ≠ 1 := by
 46386    intro h
 46387    rw [normalized_local_filter_identity] at h
 46388    have he := congrArg (fun X : Matrix (Fin 2) (Fin 2) ℂ => X 0 0) h
 46389    change (Real.exp ((ell0-ell1)/2) : ℂ)=1 at he
 46390    have hr : Real.exp ((ell0-ell1)/2)=1 := by exact_mod_cast he
 46391    exact hchi ((Real.exp_eq_one_iff _).mp hr)
 46392  
 46393  /-- The phase uses the same diagonal logarithm, before removing any scalar part. -/
 46394  def localPhase (ell0 ell1 theta : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 46395    Matrix.diagonal ![Complex.exp (((theta*ell0 : ℝ) : ℂ)*Complex.I),
 46396      Complex.exp (((theta*ell1 : ℝ) : ℂ)*Complex.I)]
 46397  
 46398  theorem complex_phase_real_exp (theta ell : ℝ) :
 46399      NormedSpace.exp (((theta : ℂ)*Complex.I)*(ell : ℂ)) =
 46400        Complex.exp (((theta*ell : ℝ) : ℂ)*Complex.I) := by
 46401    rw [← Complex.exp_eq_exp_ℂ]
 46402    congr 1
 46403    push_cast
 46404    ring
 46405  
 46406  theorem local_phase_as_exponential (ell0 ell1 theta : ℝ) :
 46407      localPhase ell0 ell1 theta =
 46408        NormedSpace.exp (((theta : ℂ)*Complex.I) • localDiagonalLog ell0 ell1) := by
 46409    unfold localDiagonalLog
 46410    rw [← Matrix.diagonal_smul, Matrix.exp_diagonal]
 46411    ext i j
 46412    fin_cases i <;> fin_cases j <;>
 46413      simp [localPhase, Pi.coe_exp, smul_eq_mul, complex_phase_real_exp]
 46414  
 46415  theorem local_phase_existing (p q theta : ℝ) :
 46416      localPhase (Real.log q-Real.log p) (Real.log (1-q)-Real.log (1-p)) theta =
 46417        NormedSpace.exp (((theta : ℂ)*Complex.I) •
 46418          matrixLogRatio (siteW p) (siteW q)) := by
 46419    rw [local_phase_as_exponential, local_diagonal_log_existing]
 46420  
 46421  theorem complex_phase_product (a b : ℝ) :
 46422      Complex.exp ((a : ℂ)*Complex.I)*star (Complex.exp ((b : ℂ)*Complex.I)) =
 46423        Complex.exp (((a-b : ℝ) : ℂ)*Complex.I) := by
 46424    simp only [Complex.star_def, ← Complex.exp_conj, map_mul,
 46425      Complex.conj_ofReal, Complex.conj_I]
 46426    rw [← Complex.exp_add]
 46427    congr 1
 46428    push_cast
 46429    ring
 46430  
 46431  /-- Conjugation U X U* rotates (x,y) by minus theta*(ell0-ell1).
 46432      The opposite conjugation has the opposite angle. -/
 46433  theorem local_phase_rotation (ell0 ell1 theta t x y z : ℝ) :
 46434      localPhase ell0 ell1 theta * hermitianMatrix t x y z *
 46435          (localPhase ell0 ell1 theta)ᴴ =
 46436        hermitianMatrix t
 46437          (Real.cos (theta*(ell0-ell1))*x+Real.sin (theta*(ell0-ell1))*y)
 46438          (Real.cos (theta*(ell0-ell1))*y-Real.sin (theta*(ell0-ell1))*x) z := by
 46439    have hd : theta*ell0-theta*ell1=theta*(ell0-ell1) := by ring
 46440    have hn : theta*ell1-theta*ell0=-(theta*(ell0-ell1)) := by ring
 46441    unfold localPhase
 46442    rw [pair_diagonal_congruence]
 46443    simp only [complex_phase_product, sub_self, Complex.ofReal_zero, zero_mul,
 46444      Complex.exp_zero, one_mul]
 46445    rw [hd, hn, Complex.exp_ofReal_mul_I, Complex.exp_ofReal_mul_I]
 46446    ext i j
 46447    fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
 46448      norm_num [hermitianMatrix, Real.cos_neg, Real.sin_neg,
 46449        Complex.mul_re, Complex.mul_im] <;> ring
 46450  
 46451  theorem local_phase_mul_adjoint (ell0 ell1 theta : ℝ) :
 46452      localPhase ell0 ell1 theta * (localPhase ell0 ell1 theta)ᴴ = 1 := by
 46453    have h := local_phase_rotation ell0 ell1 theta 1 0 0 0
 46454    simpa only [hermitian_identity, mul_one, mul_zero, add_zero, sub_zero] using h
 46455  
 46456  #print axioms localDiagonalLog
 46457  #print axioms normalizedLocalFilter
 46458  #print axioms local_diagonal_log_existing
 46459  #print axioms complex_half_real_exp
 46460  #print axioms local_diagonal_half_exp
 46461  #print axioms normalized_local_filter_as_exponential
 46462  #print axioms normalized_local_filter_from_relative
 46463  #print axioms pair_diagonal_congruence
 46464  #print axioms local_filter_exponential_products
 46465  #print axioms normalized_local_filter_selfadjoint
 46466  #print axioms normalized_local_filter_det
 46467  #print axioms normalized_local_filter_preserves_det
 46468  #print axioms normalized_local_filter_boost
 46469  #print axioms normalized_local_filter_identity
 46470  #print axioms normalized_local_filter_not_unital
 46471  #print axioms localPhase
 46472  #print axioms complex_phase_real_exp
 46473  #print axioms local_phase_as_exponential
 46474  #print axioms local_phase_existing
 46475  #print axioms complex_phase_product
 46476  #print axioms local_phase_rotation
 46477  #print axioms local_phase_mul_adjoint
 46478  
 46479  end
 46480  end ChatgptAudit.Cone039
 46481  ''',
 46482      "TGLExt/GlobalFilterLocalReduction.lean":
 46483  r'''-- ---------------------------------------------------------------------
 46484  -- PEDRA DA BANCADA CHATGPT — ENTREGA_039 (06/09/2026), transposta em 06/09/2026
 46485  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 46486  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 46487  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 46488  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 46489  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 46490  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 46491  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 46492  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 46493  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 46494  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 46495  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 46496  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 46497  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 46498  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 46499  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 46500  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 46501  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 46502  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 46503  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 46504  -- ---------------------------------------------------------------------
 46505  import TGLExt.LikelihoodPreparedState
 46506  import TGLExt.LocalFilterLorentzAction
 46507  import TGLExt.ExpectationSlice
 46508  import TGLExt.ExpectationBounded
 46509  
 46510  set_option autoImplicit false
 46511  set_option maxHeartbeats 1800000
 46512  
 46513  namespace ChatgptAudit.Cone039
 46514  open Matrix Filter Topology TGLExt ChatgptAudit
 46515    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 46516    ChatgptAudit.Cocycle030 ChatgptAudit.Response028
 46517  open scoped Kronecker
 46518  noncomputable section
 46519  
 46520  /-- The weighted partial trace of a tensor product, with no commutativity assumption. -/
 46521  theorem weighted_slice_kronecker (P : SiteProfile) (N : ℕ)
 46522      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 46523      (c : Matrix (Fin 2) (Fin 2) ℂ) :
 46524      weightedStepSlice P N (a ⊗ₖ c) =
 46525        (∑ i : Fin 2, (siteW (P.w (N+1)) i : ℂ) * c i i) • a := by
 46526    ext i j
 46527    change (∑ r : Fin 2, (siteW (P.w (N+1)) r : ℂ) * (a i j * c r r)) =
 46528      (∑ r : Fin 2, (siteW (P.w (N+1)) r : ℂ) * c r r) * a i j
 46529    rw [Finset.sum_mul]
 46530    apply Finset.sum_congr rfl
 46531    intro r _
 46532    ring
 46533  
 46534  /-- Each added site has exactly unit weighted filter square. -/
 46535  theorem site_relative_filter_square_normalized (P Q : SiteProfile) (n : ℕ) :
 46536      (∑ i : Fin 2, (siteW (P.w n) i : ℂ) *
 46537        (relativeFilter (siteW (P.w n)) (siteW (Q.w n)) *
 46538          relativeFilter (siteW (P.w n)) (siteW (Q.w n))) i i) = 1 := by
 46539    have h := relative_filter_local_state (siteW (P.w n)) (siteW (Q.w n))
 46540      (siteW_pos (P.pos n) (P.lt_one n))
 46541      (fun i => (siteW_pos (Q.pos n) (Q.lt_one n) i).le)
 46542      (1 : Matrix (Fin 2) (Fin 2) ℂ)
 46543    simpa only [relative_filter_self_adjoint, mul_one, Matrix.one_apply_eq,
````
