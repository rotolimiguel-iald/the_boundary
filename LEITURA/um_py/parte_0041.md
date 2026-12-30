<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 41 de 542 · reading edition, part 41 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 50.677 a 52.057 do um.py; bytes [2926949, 2997249) da fonte (o original exato desta faixa: `curl -L -r 2926949-2997248 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0040.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0042.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0041.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 50677  -- PEDRA DA BANCADA CHATGPT — ENTREGA_036 (06/09/2026), transposta em 06/09/2026
 50678  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 50679  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 50680  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 50681  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 50682  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 50683  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 50684  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 50685  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 50686  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 50687  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 50688  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 50689  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 50690  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 50691  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 50692  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 50693  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 50694  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 50695  -- ---------------------------------------------------------------------
 50696  import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
 50697  import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
 50698  import Mathlib.Tactic
 50699  
 50700  set_option autoImplicit false
 50701  
 50702  namespace ChatgptAudit.Optical036
 50703  
 50704  open Filter
 50705  open scoped Topology ContDiff
 50706  
 50707  noncomputable section
 50708  
 50709  /- The ODE below is an actual differential equation, not a prescribed finite jet.
 50710  The product is the oriented transverse determinant. Its absolute value agrees
 50711  with it near the initial screen, as proved below. No spacetime identification
 50712  or Taylor remainder is assumed by this module. -/
 50713  
 50714  structure ConstantJacobiField (a : ℝ) where
 50715    displacement : ℝ → ℝ
 50716    velocity : ℝ → ℝ
 50717    displacement_derivative : ∀ t, HasDerivAt displacement (velocity t) t
 50718    velocity_derivative : ∀ t, HasDerivAt velocity (-a * displacement t) t
 50719    displacement_zero : displacement 0 = 1
 50720    velocity_zero : velocity 0 = 0
 50721  
 50722  def jacobiFieldOfContDiff (a : ℝ) (f : ℝ → ℝ) (hf : ContDiff ℝ 4 f)
 50723      (hode : ∀ t, deriv (deriv f) t = -a * f t)
 50724      (hzero : f 0 = 1) (hvelocity : deriv f 0 = 0) : ConstantJacobiField a where
 50725    displacement := f
 50726    velocity := deriv f
 50727    displacement_derivative t := (hf.differentiable (by norm_num) t).hasDerivAt
 50728    velocity_derivative t := by
 50729      have hd : Differentiable ℝ (deriv f) := by
 50730        simpa only [iteratedDeriv_one] using
 50731          hf.differentiable_iteratedDeriv 1 (by norm_num)
 50732      exact (hd t).hasDerivAt.congr_deriv (hode t)
 50733    displacement_zero := hzero
 50734    velocity_zero := hvelocity
 50735  
 50736  def jacobiArea {a c : ℝ} (F : ConstantJacobiField a) (G : ConstantJacobiField c)
 50737      (t : ℝ) : ℝ := F.displacement t * G.displacement t
 50738  
 50739  def jacobiAreaFirst {a c : ℝ} (F : ConstantJacobiField a) (G : ConstantJacobiField c)
 50740      (t : ℝ) : ℝ :=
 50741    F.velocity t * G.displacement t + F.displacement t * G.velocity t
 50742  
 50743  def jacobiAreaSecond {a c : ℝ} (F : ConstantJacobiField a) (G : ConstantJacobiField c)
 50744      (t : ℝ) : ℝ :=
 50745    -(a + c) * (F.displacement t * G.displacement t) +
 50746      2 * (F.velocity t * G.velocity t)
 50747  
 50748  def jacobiAreaThird {a c : ℝ} (F : ConstantJacobiField a) (G : ConstantJacobiField c)
 50749      (t : ℝ) : ℝ :=
 50750    -(a + 3 * c) * (F.velocity t * G.displacement t) -
 50751      (3 * a + c) * (F.displacement t * G.velocity t)
 50752  
 50753  def jacobiAreaFourth {a c : ℝ} (F : ConstantJacobiField a) (G : ConstantJacobiField c)
 50754      (t : ℝ) : ℝ :=
 50755    (a ^ 2 + 6 * a * c + c ^ 2) * (F.displacement t * G.displacement t) -
 50756      4 * (a + c) * (F.velocity t * G.velocity t)
 50757  
 50758  theorem jacobi_area_hasDerivAt {a c : ℝ}
 50759      (F : ConstantJacobiField a) (G : ConstantJacobiField c) (t : ℝ) :
 50760      HasDerivAt (jacobiArea F G) (jacobiAreaFirst F G t) t := by
 50761    exact (F.displacement_derivative t).mul (G.displacement_derivative t)
 50762  
 50763  theorem jacobi_area_first_hasDerivAt {a c : ℝ}
 50764      (F : ConstantJacobiField a) (G : ConstantJacobiField c) (t : ℝ) :
 50765      HasDerivAt (jacobiAreaFirst F G) (jacobiAreaSecond F G t) t := by
 50766    have h := ((F.velocity_derivative t).mul (G.displacement_derivative t)).add
 50767      ((F.displacement_derivative t).mul (G.velocity_derivative t))
 50768    exact h.congr_deriv (by dsimp [jacobiAreaSecond]; ring)
 50769  
 50770  theorem jacobi_area_second_hasDerivAt {a c : ℝ}
 50771      (F : ConstantJacobiField a) (G : ConstantJacobiField c) (t : ℝ) :
 50772      HasDerivAt (jacobiAreaSecond F G) (jacobiAreaThird F G t) t := by
 50773    have h := (((F.displacement_derivative t).mul
 50774      (G.displacement_derivative t)).const_mul (-(a + c))).add
 50775        (((F.velocity_derivative t).mul (G.velocity_derivative t)).const_mul 2)
 50776    exact h.congr_deriv (by dsimp [jacobiAreaThird]; ring)
 50777  
 50778  theorem jacobi_area_third_hasDerivAt {a c : ℝ}
 50779      (F : ConstantJacobiField a) (G : ConstantJacobiField c) (t : ℝ) :
 50780      HasDerivAt (jacobiAreaThird F G) (jacobiAreaFourth F G t) t := by
 50781    have h := (((F.velocity_derivative t).mul
 50782      (G.displacement_derivative t)).const_mul (-(a + 3 * c))).sub
 50783        (((F.displacement_derivative t).mul
 50784          (G.velocity_derivative t)).const_mul (3 * a + c))
 50785    exact h.congr_deriv (by dsimp [jacobiAreaFourth]; ring)
 50786  
 50787  theorem jacobi_area_deriv {a c : ℝ}
 50788      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50789      deriv (jacobiArea F G) = jacobiAreaFirst F G := by
 50790    funext t
 50791    exact (jacobi_area_hasDerivAt F G t).deriv
 50792  
 50793  theorem jacobi_area_iterated_two {a c : ℝ}
 50794      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50795      iteratedDeriv 2 (jacobiArea F G) = jacobiAreaSecond F G := by
 50796    rw [show 2 = 1 + 1 from rfl, iteratedDeriv_succ, iteratedDeriv_one,
 50797      jacobi_area_deriv]
 50798    funext t
 50799    exact (jacobi_area_first_hasDerivAt F G t).deriv
 50800  
 50801  theorem jacobi_area_iterated_three {a c : ℝ}
 50802      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50803      iteratedDeriv 3 (jacobiArea F G) = jacobiAreaThird F G := by
 50804    rw [show 3 = 2 + 1 from rfl, iteratedDeriv_succ, jacobi_area_iterated_two]
 50805    funext t
 50806    exact (jacobi_area_second_hasDerivAt F G t).deriv
 50807  
 50808  theorem jacobi_area_iterated_four {a c : ℝ}
 50809      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50810      iteratedDeriv 4 (jacobiArea F G) = jacobiAreaFourth F G := by
 50811    rw [show 4 = 3 + 1 from rfl, iteratedDeriv_succ, jacobi_area_iterated_three]
 50812    funext t
 50813    exact (jacobi_area_third_hasDerivAt F G t).deriv
 50814  
 50815  theorem jacobi_area_zero {a c : ℝ}
 50816      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50817      jacobiArea F G 0 = 1 := by
 50818    simp only [jacobiArea, F.displacement_zero, G.displacement_zero, one_mul]
 50819  
 50820  theorem jacobi_area_iterated_one_zero {a c : ℝ}
 50821      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50822      iteratedDeriv 1 (jacobiArea F G) 0 = 0 := by
 50823    rw [iteratedDeriv_one, jacobi_area_deriv]
 50824    simp only [jacobiAreaFirst, F.velocity_zero, G.velocity_zero, zero_mul, mul_zero,
 50825      add_zero]
 50826  
 50827  theorem jacobi_area_iterated_two_zero {a c : ℝ}
 50828      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50829      iteratedDeriv 2 (jacobiArea F G) 0 = -(a + c) := by
 50830    rw [jacobi_area_iterated_two]
 50831    simp only [jacobiAreaSecond, F.displacement_zero, G.displacement_zero,
 50832      F.velocity_zero, G.velocity_zero, mul_one, mul_zero, add_zero]
 50833  
 50834  theorem jacobi_area_iterated_three_zero {a c : ℝ}
 50835      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50836      iteratedDeriv 3 (jacobiArea F G) 0 = 0 := by
 50837    rw [jacobi_area_iterated_three]
 50838    simp only [jacobiAreaThird, F.velocity_zero, G.velocity_zero, zero_mul, mul_zero,
 50839      sub_zero]
 50840  
 50841  theorem jacobi_area_iterated_four_zero {a c : ℝ}
 50842      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50843      iteratedDeriv 4 (jacobiArea F G) 0 = a ^ 2 + 6 * a * c + c ^ 2 := by
 50844    rw [jacobi_area_iterated_four]
 50845    simp only [jacobiAreaFourth, F.displacement_zero, G.displacement_zero,
 50846      F.velocity_zero, G.velocity_zero, mul_one, mul_zero, sub_zero]
 50847  
 50848  theorem jacobi_area_quartic_coefficient {a c : ℝ}
 50849      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50850      iteratedDeriv 4 (jacobiArea F G) 0 / 24 =
 50851        (a ^ 2 + c ^ 2) / 24 + a * c / 4 := by
 50852    rw [jacobi_area_iterated_four_zero]
 50853    ring
 50854  
 50855  theorem jacobi_area_positive_near_zero {a c : ℝ}
 50856      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50857      ∀ᶠ t in 𝓝 0, 0 < jacobiArea F G t := by
 50858    have hzero : 0 < jacobiArea F G 0 := by rw [jacobi_area_zero]; norm_num
 50859    exact (jacobi_area_hasDerivAt F G 0).continuousAt.eventually (lt_mem_nhds hzero)
 50860  
 50861  theorem jacobi_area_abs_agrees_near_zero {a c : ℝ}
 50862      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50863      (fun t => |jacobiArea F G t|) =ᶠ[𝓝 0] jacobiArea F G := by
 50864    filter_upwards [jacobi_area_positive_near_zero F G] with t ht
 50865    exact abs_of_pos ht
 50866  
 50867  theorem jacobi_area_contDiff_four {a c : ℝ}
 50868      (F : ConstantJacobiField a) (G : ConstantJacobiField c) :
 50869      ContDiff ℝ 4 (jacobiArea F G) := by
 50870    apply contDiff_of_differentiable_iteratedDeriv
 50871    intro m hm
 50872    have hm4 : m ≤ 4 := by exact_mod_cast hm
 50873    interval_cases m
 50874    · rw [iteratedDeriv_zero]
 50875      intro t
 50876      exact (jacobi_area_hasDerivAt F G t).differentiableAt
 50877    · rw [iteratedDeriv_one, jacobi_area_deriv]
 50878      intro t
 50879      exact (jacobi_area_first_hasDerivAt F G t).differentiableAt
 50880    · rw [jacobi_area_iterated_two]
 50881      intro t
 50882      exact (jacobi_area_second_hasDerivAt F G t).differentiableAt
 50883    · rw [jacobi_area_iterated_three]
 50884      intro t
 50885      exact (jacobi_area_third_hasDerivAt F G t).differentiableAt
 50886    · rw [jacobi_area_iterated_four]
 50887      intro t
 50888      exact (((F.displacement_derivative t).differentiableAt.mul
 50889        (G.displacement_derivative t).differentiableAt).const_mul
 50890          (a ^ 2 + 6 * a * c + c ^ 2)).sub
 50891        (((F.velocity_derivative t).differentiableAt.mul
 50892          (G.velocity_derivative t).differentiableAt).const_mul (4 * (a + c)))
 50893  
 50894  def jacobiOscillator (a t : ℝ) : ℝ := Real.cos (Real.sqrt a * t)
 50895  
 50896  def jacobiOscillatorVelocity (a t : ℝ) : ℝ :=
 50897    -Real.sqrt a * Real.sin (Real.sqrt a * t)
 50898  
 50899  theorem jacobi_oscillator_hasDerivAt (a t : ℝ) :
 50900      HasDerivAt (jacobiOscillator a) (jacobiOscillatorVelocity a t) t := by
 50901    have h := ((hasDerivAt_id t).const_mul (Real.sqrt a)).cos
 50902    exact h.congr_deriv (by dsimp [jacobiOscillatorVelocity]; ring)
 50903  
 50904  theorem jacobi_oscillator_velocity_hasDerivAt (a : ℝ) (ha : 0 ≤ a) (t : ℝ) :
 50905      HasDerivAt (jacobiOscillatorVelocity a) (-a * jacobiOscillator a t) t := by
 50906    have h := (((hasDerivAt_id t).const_mul (Real.sqrt a)).sin).const_mul (-Real.sqrt a)
 50907    apply h.congr_deriv
 50908    dsimp [jacobiOscillator]
 50909    calc
 50910      -Real.sqrt a * (Real.cos (Real.sqrt a * t) * (Real.sqrt a * 1)) =
 50911          -(Real.sqrt a ^ 2) * Real.cos (Real.sqrt a * t) := by ring
 50912      _ = -a * Real.cos (Real.sqrt a * t) := by rw [Real.sq_sqrt ha]
 50913  
 50914  def oscillatorJacobiField (a : ℝ) (ha : 0 ≤ a) : ConstantJacobiField a where
 50915    displacement := jacobiOscillator a
 50916    velocity := jacobiOscillatorVelocity a
 50917    displacement_derivative := jacobi_oscillator_hasDerivAt a
 50918    velocity_derivative := jacobi_oscillator_velocity_hasDerivAt a ha
 50919    displacement_zero := by simp [jacobiOscillator]
 50920    velocity_zero := by simp [jacobiOscillatorVelocity]
 50921  
 50922  def opticalJacobiArea (a c t : ℝ) : ℝ :=
 50923    jacobiOscillator a t * jacobiOscillator c t
 50924  
 50925  theorem optical_jacobi_area_is_jacobi (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50926      opticalJacobiArea a c = jacobiArea (oscillatorJacobiField a ha)
 50927        (oscillatorJacobiField c hc) := rfl
 50928  
 50929  theorem optical_jacobi_area_zero (a c : ℝ) : opticalJacobiArea a c 0 = 1 := by
 50930    simp [opticalJacobiArea, jacobiOscillator]
 50931  
 50932  theorem optical_jacobi_area_contDiff (a c : ℝ) : ContDiff ℝ 4 (opticalJacobiArea a c) := by
 50933    exact ((contDiff_const.mul contDiff_id).cos).mul
 50934      ((contDiff_const.mul contDiff_id).cos)
 50935  
 50936  theorem optical_jacobi_area_iterated_one_zero (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50937      iteratedDeriv 1 (opticalJacobiArea a c) 0 = 0 := by
 50938    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50939    exact jacobi_area_iterated_one_zero _ _
 50940  
 50941  theorem optical_jacobi_area_iterated_two_zero (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50942      iteratedDeriv 2 (opticalJacobiArea a c) 0 = -(a + c) := by
 50943    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50944    exact jacobi_area_iterated_two_zero _ _
 50945  
 50946  theorem optical_jacobi_area_iterated_three_zero (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50947      iteratedDeriv 3 (opticalJacobiArea a c) 0 = 0 := by
 50948    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50949    exact jacobi_area_iterated_three_zero _ _
 50950  
 50951  theorem optical_jacobi_area_iterated_four_zero (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50952      iteratedDeriv 4 (opticalJacobiArea a c) 0 = a ^ 2 + 6 * a * c + c ^ 2 := by
 50953    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50954    exact jacobi_area_iterated_four_zero _ _
 50955  
 50956  theorem optical_jacobi_area_quartic_coefficient (a c : ℝ)
 50957      (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50958      iteratedDeriv 4 (opticalJacobiArea a c) 0 / 24 =
 50959        (a ^ 2 + c ^ 2) / 24 + a * c / 4 := by
 50960    rw [optical_jacobi_area_iterated_four_zero a c ha hc]
 50961    ring
 50962  
 50963  theorem optical_jacobi_area_positive_near_zero (a c : ℝ)
 50964      (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50965      ∀ᶠ t in 𝓝 0, 0 < opticalJacobiArea a c t := by
 50966    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50967    exact jacobi_area_positive_near_zero _ _
 50968  
 50969  theorem optical_jacobi_area_abs_agrees_near_zero (a c : ℝ)
 50970      (ha : 0 ≤ a) (hc : 0 ≤ c) :
 50971      (fun t => |opticalJacobiArea a c t|) =ᶠ[𝓝 0] opticalJacobiArea a c := by
 50972    rw [optical_jacobi_area_is_jacobi a c ha hc]
 50973    exact jacobi_area_abs_agrees_near_zero _ _
 50974  
 50975  theorem optical_rs_positive_coefficients (r s : ℝ) (hs : |s| < r / 2) :
 50976      0 < r / 2 + s ∧ 0 < r / 2 - s := by
 50977    obtain ⟨hl, hu⟩ := abs_lt.mp hs
 50978    constructor <;> linarith
 50979  
 50980  theorem optical_jacobi_area_rs_second (r s : ℝ) (hs : |s| < r / 2) :
 50981      iteratedDeriv 2 (opticalJacobiArea (r / 2 + s) (r / 2 - s)) 0 = -r := by
 50982    obtain ⟨ha, hc⟩ := optical_rs_positive_coefficients r s hs
 50983    rw [optical_jacobi_area_iterated_two_zero _ _ ha.le hc.le]
 50984    ring
 50985  
 50986  theorem optical_jacobi_area_rs_fourth (r s : ℝ) (hs : |s| < r / 2) :
 50987      iteratedDeriv 4 (opticalJacobiArea (r / 2 + s) (r / 2 - s)) 0 =
 50988        2 * r ^ 2 - 4 * s ^ 2 := by
 50989    obtain ⟨ha, hc⟩ := optical_rs_positive_coefficients r s hs
 50990    rw [optical_jacobi_area_iterated_four_zero _ _ ha.le hc.le]
 50991    ring
 50992  
 50993  theorem optical_jacobi_area_rs_quartic_coefficient (r s : ℝ) (hs : |s| < r / 2) :
 50994      iteratedDeriv 4 (opticalJacobiArea (r / 2 + s) (r / 2 - s)) 0 / 24 =
 50995        r ^ 2 / 12 - s ^ 2 / 6 := by
 50996    rw [optical_jacobi_area_rs_fourth r s hs]
 50997    ring
 50998  
 50999  theorem optical_jacobi_area_same_second_distinct_fourth (r s u : ℝ)
 51000      (hs : |s| < r / 2) (hu : |u| < r / 2) (hne : s ^ 2 ≠ u ^ 2) :
 51001      iteratedDeriv 2 (opticalJacobiArea (r / 2 + s) (r / 2 - s)) 0 =
 51002        iteratedDeriv 2 (opticalJacobiArea (r / 2 + u) (r / 2 - u)) 0 ∧
 51003      iteratedDeriv 4 (opticalJacobiArea (r / 2 + s) (r / 2 - s)) 0 ≠
 51004        iteratedDeriv 4 (opticalJacobiArea (r / 2 + u) (r / 2 - u)) 0 := by
 51005    constructor
 51006    · rw [optical_jacobi_area_rs_second r s hs, optical_jacobi_area_rs_second r u hu]
 51007    · rw [optical_jacobi_area_rs_fourth r s hs, optical_jacobi_area_rs_fourth r u hu]
 51008      intro heq
 51009      exact hne (by linarith)
 51010  
 51011  theorem optical_jacobi_area_nonunique (r s u : ℝ)
 51012      (hs : |s| < r / 2) (hu : |u| < r / 2) (hne : s ^ 2 ≠ u ^ 2) :
 51013      opticalJacobiArea (r / 2 + s) (r / 2 - s) ≠
 51014        opticalJacobiArea (r / 2 + u) (r / 2 - u) := by
 51015    intro heq
 51016    exact (optical_jacobi_area_same_second_distinct_fourth r s u hs hu hne).2
 51017      (congrArg (fun f : ℝ → ℝ => iteratedDeriv 4 f 0) heq)
 51018  
 51019  end
 51020  
 51021  #print axioms ConstantJacobiField
 51022  #print axioms jacobiFieldOfContDiff
 51023  #print axioms jacobiArea
 51024  #print axioms jacobiAreaFirst
 51025  #print axioms jacobiAreaSecond
 51026  #print axioms jacobiAreaThird
 51027  #print axioms jacobiAreaFourth
 51028  #print axioms jacobi_area_hasDerivAt
 51029  #print axioms jacobi_area_first_hasDerivAt
 51030  #print axioms jacobi_area_second_hasDerivAt
 51031  #print axioms jacobi_area_third_hasDerivAt
 51032  #print axioms jacobi_area_deriv
 51033  #print axioms jacobi_area_iterated_two
 51034  #print axioms jacobi_area_iterated_three
 51035  #print axioms jacobi_area_iterated_four
 51036  #print axioms jacobi_area_zero
 51037  #print axioms jacobi_area_iterated_one_zero
 51038  #print axioms jacobi_area_iterated_two_zero
 51039  #print axioms jacobi_area_iterated_three_zero
 51040  #print axioms jacobi_area_iterated_four_zero
 51041  #print axioms jacobi_area_quartic_coefficient
 51042  #print axioms jacobi_area_positive_near_zero
 51043  #print axioms jacobi_area_abs_agrees_near_zero
 51044  #print axioms jacobi_area_contDiff_four
 51045  #print axioms jacobiOscillator
 51046  #print axioms jacobiOscillatorVelocity
 51047  #print axioms jacobi_oscillator_hasDerivAt
 51048  #print axioms jacobi_oscillator_velocity_hasDerivAt
 51049  #print axioms oscillatorJacobiField
 51050  #print axioms opticalJacobiArea
 51051  #print axioms optical_jacobi_area_is_jacobi
 51052  #print axioms optical_jacobi_area_zero
 51053  #print axioms optical_jacobi_area_contDiff
 51054  #print axioms optical_jacobi_area_iterated_one_zero
 51055  #print axioms optical_jacobi_area_iterated_two_zero
 51056  #print axioms optical_jacobi_area_iterated_three_zero
 51057  #print axioms optical_jacobi_area_iterated_four_zero
 51058  #print axioms optical_jacobi_area_quartic_coefficient
 51059  #print axioms optical_jacobi_area_positive_near_zero
 51060  #print axioms optical_jacobi_area_abs_agrees_near_zero
 51061  #print axioms optical_rs_positive_coefficients
 51062  #print axioms optical_jacobi_area_rs_second
 51063  #print axioms optical_jacobi_area_rs_fourth
 51064  #print axioms optical_jacobi_area_rs_quartic_coefficient
 51065  #print axioms optical_jacobi_area_same_second_distinct_fourth
 51066  #print axioms optical_jacobi_area_nonunique
 51067  
 51068  end ChatgptAudit.Optical036
 51069  ''',
 51070      "TGLExt/OpticalAreaFreedom.lean":
 51071  r'''-- ---------------------------------------------------------------------
 51072  -- PEDRA DA BANCADA CHATGPT — ENTREGA_036 (06/09/2026), transposta em 06/09/2026
 51073  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51074  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51075  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51076  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51077  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51078  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51079  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51080  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51081  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51082  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51083  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51084  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51085  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51086  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51087  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51088  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51089  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51090  -- ---------------------------------------------------------------------
 51091  import TGLExt.OpticalTidalScreen
 51092  import TGLExt.OpticalJacobiArea
 51093  import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
 51094  
 51095  set_option autoImplicit false
 51096  set_option maxHeartbeats 8000000
 51097  set_option maxRecDepth 4096
 51098  
 51099  namespace ChatgptAudit.Optical036
 51100  open Matrix Filter TGLExt ChatgptAudit ChatgptAudit.Wave029
 51101  open scoped Topology
 51102  noncomputable section
 51103  
 51104  /-- Transverse Jacobi fields along the existing central null geodesic. -/
 51105  def geometricJacobiField (a c : ℝ) (i : Fin 2) (t : ℝ) : Coordinate4 :=
 51106    jacobiOscillator (if i=0 then a else c) t • transverseScreenVector i
 51107  
 51108  def geometricJacobiVelocity (a c : ℝ) (i : Fin 2) (t : ℝ) : Coordinate4 :=
 51109    jacobiOscillatorVelocity (if i=0 then a else c) t • transverseScreenVector i
 51110  
 51111  def geometricJacobiColumns (a c t : ℝ) : ScreenVectors :=
 51112    fun r i => geometricJacobiField a c i t r
 51113  
 51114  /-- The positive metric of the spacelike Jacobi screen; the ambient signature is +---. -/
 51115  def geometricJacobiPositiveGram (a c t : ℝ) : ScreenMatrix :=
 51116    -screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 51117      (geometricJacobiColumns a c t)
 51118  
 51119  /-- This is the existing geometric area functional, evaluated on Jacobi screen fields. -/
 51120  def geometricJacobiArea (a c t : ℝ) : ℝ :=
 51121    inducedArea (frameMetricField (waveSolder a c)) centralNullCurve
 51122      (geometricJacobiColumns a c) t
 51123  
 51124  theorem curvature_action_smul_first (Gamma : ConnectionField4)
 51125      (x u v w : Coordinate4) (q : ℝ) :
 51126      curvatureAction Gamma x (q • u) v w = q • curvatureAction Gamma x u v w := by
 51127    simp only [curvatureAction,Pi.smul_apply,Finset.smul_sum,smul_smul,
 51128      smul_eq_mul,mul_assoc]
 51129  
 51130  /-- The constant screen basis is parallel along the central curve. -/
 51131  theorem transverse_basis_parallel (a c t : ℝ) (i : Fin 2) :
 51132      HasDerivAt (fun _ : ℝ => transverseScreenVector i)
 51133        (-((connectionAlong
 51134          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 51135          (centralNullCurve t) centralNullDirection).mulVec (transverseScreenVector i))) t := by
 51136    simpa [connectionAlong,central_curve_connection_zero] using
 51137      hasDerivAt_const t (transverseScreenVector i)
 51138  
 51139  theorem geometric_jacobi_field_derivative (a c : ℝ) (i : Fin 2) (t : ℝ) :
 51140      HasDerivAt (geometricJacobiField a c i) (geometricJacobiVelocity a c i t) t := by
 51141    exact (jacobi_oscillator_hasDerivAt (if i=0 then a else c) t).smul_const
 51142      (transverseScreenVector i)
 51143  
 51144  /-- Since the connection vanishes along the central curve, these are the covariant
 51145  Jacobi equations in a parallel screen, with R(W,d)d on the right. -/
 51146  theorem geometric_jacobi_velocity_derivative (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 51147      (i : Fin 2) (t : ℝ) :
 51148      HasDerivAt (geometricJacobiVelocity a c i)
 51149        (-curvatureAction (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 51150          (centralNullCurve t) (geometricJacobiField a c i t)
 51151          centralNullDirection centralNullDirection) t := by
 51152    have hcoef : 0 ≤ (if i=0 then a else c) := by
 51153      split_ifs <;> assumption
 51154    have h := (jacobi_oscillator_velocity_hasDerivAt
 51155      (if i=0 then a else c) hcoef t).smul_const (transverseScreenVector i)
 51156    apply h.congr_deriv
 51157    rw [geometricJacobiField,curvature_action_smul_first,optical_tidal_action]
 51158    simp only [smul_smul,← neg_smul]
 51159    congr 1
 51160    ring
 51161  
 51162  theorem geometric_jacobi_field_zero (a c : ℝ) (i : Fin 2) :
 51163      geometricJacobiField a c i 0 = transverseScreenVector i := by
 51164    simp [geometricJacobiField,jacobiOscillator]
 51165  
 51166  theorem geometric_jacobi_velocity_zero (a c : ℝ) (i : Fin 2) :
 51167      geometricJacobiVelocity a c i 0 = 0 := by
 51168    simp [geometricJacobiVelocity,jacobiOscillatorVelocity]
 51169  
 51170  theorem geometric_jacobi_field_null_orthogonal (a c t : ℝ) (i : Fin 2) :
 51171      tensorPair (frameMetricField (waveSolder a c) (centralNullCurve t))
 51172        centralNullDirection (geometricJacobiField a c i t) = 0 := by
 51173    rw [central_curve_metric]
 51174    fin_cases i <;>
 51175      norm_num [geometricJacobiField,tensorPair,centralNullDirection,
 51176        transverseScreenVector,eta4,Matrix.mulVec,dotProduct,Fin.sum_univ_four,
 51177        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue]
 51178  
 51179  theorem geometric_jacobi_gram (a c t : ℝ) :
 51180      screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 51181        (geometricJacobiColumns a c t) =
 51182          !![-(jacobiOscillator a t)^2,0;0,-(jacobiOscillator c t)^2] := by
 51183    rw [central_curve_metric]
 51184    ext i j
 51185    fin_cases i <;> fin_cases j <;>
 51186      norm_num [screenGram,geometricJacobiColumns,geometricJacobiField,
 51187        transverseScreenVector,eta4,Matrix.mul_apply,Fin.sum_univ_four,
 51188        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue] <;> ring
 51189  
 51190  theorem geometric_jacobi_positive_gram (a c t : ℝ) :
 51191      geometricJacobiPositiveGram a c t =
 51192        !![(jacobiOscillator a t)^2,0;0,(jacobiOscillator c t)^2] := by
 51193    unfold geometricJacobiPositiveGram
 51194    rw [geometric_jacobi_gram]
 51195    ext i j
 51196    fin_cases i <;> fin_cases j <;> simp
 51197  
 51198  theorem geometric_jacobi_gram_det (a c t : ℝ) :
 51199      (screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 51200        (geometricJacobiColumns a c t)).det = (opticalJacobiArea a c t)^2 := by
 51201    rw [geometric_jacobi_gram,Matrix.det_fin_two]
 51202    norm_num [opticalJacobiArea]
 51203    ring
 51204  
 51205  theorem geometric_jacobi_area_abs (a c t : ℝ) :
 51206      geometricJacobiArea a c t = |opticalJacobiArea a c t| := by
 51207    unfold geometricJacobiArea inducedArea screenArea
 51208    rw [geometric_jacobi_gram_det,Real.sqrt_sq_eq_abs]
 51209  
 51210  theorem geometric_jacobi_area_zero (a c : ℝ) :
 51211      geometricJacobiArea a c 0 = 1 := by
 51212    rw [geometric_jacobi_area_abs,optical_jacobi_area_zero,abs_one]
 51213  
 51214  /-- Equality is local, before the initial Jacobi screen degenerates. -/
 51215  theorem geometric_jacobi_area_agrees_near_zero (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51216      geometricJacobiArea a c =ᶠ[𝓝 0] opticalJacobiArea a c := by
 51217    filter_upwards [optical_jacobi_area_abs_agrees_near_zero a c ha hc] with t ht
 51218    rw [geometric_jacobi_area_abs]
 51219    exact ht
 51220  
 51221  theorem geometric_jacobi_screen_nondegenerate_near_zero (a c : ℝ)
 51222      (ha : 0≤a) (hc : 0≤c) :
 51223      ∀ᶠ t in 𝓝 0,
 51224        0 < (screenGram (frameMetricField (waveSolder a c) (centralNullCurve t))
 51225          (geometricJacobiColumns a c t)).det ∧ 0 < geometricJacobiArea a c t := by
 51226    filter_upwards [optical_jacobi_area_positive_near_zero a c ha hc] with t ht
 51227    rw [geometric_jacobi_gram_det,geometric_jacobi_area_abs,abs_of_pos ht]
 51228    exact ⟨sq_pos_of_ne_zero (ne_of_gt ht),ht⟩
 51229  
 51230  theorem geometric_jacobi_area_iterated_eq (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 51231      (n : ℕ) :
 51232      iteratedDeriv n (geometricJacobiArea a c) 0 =
 51233        iteratedDeriv n (opticalJacobiArea a c) 0 :=
 51234    Filter.EventuallyEq.iteratedDeriv_eq n
 51235      (geometric_jacobi_area_agrees_near_zero a c ha hc)
 51236  
 51237  theorem geometric_jacobi_area_initial_first (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51238      iteratedDeriv 1 (geometricJacobiArea a c) 0 = 0 := by
 51239    rw [geometric_jacobi_area_iterated_eq a c ha hc 1,
 51240      optical_jacobi_area_iterated_one_zero a c ha hc]
 51241  
 51242  theorem geometric_jacobi_area_initial_second (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51243      iteratedDeriv 2 (geometricJacobiArea a c) 0 = -(a+c) := by
 51244    rw [geometric_jacobi_area_iterated_eq a c ha hc 2,
 51245      optical_jacobi_area_iterated_two_zero a c ha hc]
 51246  
 51247  theorem geometric_jacobi_area_initial_third (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51248      iteratedDeriv 3 (geometricJacobiArea a c) 0 = 0 := by
 51249    rw [geometric_jacobi_area_iterated_eq a c ha hc 3,
 51250      optical_jacobi_area_iterated_three_zero a c ha hc]
 51251  
 51252  theorem geometric_jacobi_area_initial_fourth (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51253      iteratedDeriv 4 (geometricJacobiArea a c) 0 = a^2+6*a*c+c^2 := by
 51254    rw [geometric_jacobi_area_iterated_eq a c ha hc 4,
 51255      optical_jacobi_area_iterated_four_zero a c ha hc]
 51256  
 51257  theorem geometric_jacobi_area_second_eq_ricci (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51258      iteratedDeriv 2 (geometricJacobiArea a c) 0 =
 51259        -tensorQuad (coordinateRicci
 51260          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) 0)
 51261          centralNullDirection := by
 51262    rw [geometric_jacobi_area_initial_second a c ha hc,
 51263      ← optical_tidal_trace_eq_ricci,optical_tidal_trace]
 51264  
 51265  /-- The fourth area jet includes the trace-free tidal response, beyond Ricci focusing. -/
 51266  theorem geometric_jacobi_area_fourth_from_tidal (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51267      iteratedDeriv 4 (geometricJacobiArea a c) 0 =
 51268        2*(Matrix.trace (opticalTidalMatrix a c 0))^2 -
 51269          2*opticalTidalTraceFreeNormSq a c 0 := by
 51270    rw [geometric_jacobi_area_initial_fourth a c ha hc,
 51271      optical_tidal_trace,optical_tidal_tracefree_norm_sq]
 51272    ring
 51273  
 51274  theorem geometric_jacobi_area_rs_second (r s : ℝ) (hs : |s|<r/2) :
 51275      iteratedDeriv 2 (geometricJacobiArea (r/2+s) (r/2-s)) 0 = -r := by
 51276    obtain ⟨ha,hc⟩ := optical_rs_positive_coefficients r s hs
 51277    rw [geometric_jacobi_area_iterated_eq _ _ ha.le hc.le 2]
 51278    exact optical_jacobi_area_rs_second r s hs
 51279  
 51280  theorem geometric_jacobi_area_rs_fourth (r s : ℝ) (hs : |s|<r/2) :
 51281      iteratedDeriv 4 (geometricJacobiArea (r/2+s) (r/2-s)) 0 = 2*r^2-4*s^2 := by
 51282    obtain ⟨ha,hc⟩ := optical_rs_positive_coefficients r s hs
 51283    rw [geometric_jacobi_area_iterated_eq _ _ ha.le hc.le 4]
 51284    exact optical_jacobi_area_rs_fourth r s hs
 51285  
 51286  theorem geometric_jacobi_area_rs_quartic_coefficient (r s : ℝ) (hs : |s|<r/2) :
 51287      iteratedDeriv 4 (geometricJacobiArea (r/2+s) (r/2-s)) 0 / 24 =
 51288        r^2/12-s^2/6 := by
 51289    rw [geometric_jacobi_area_rs_fourth r s hs]
 51290    ring
 51291  
 51292  theorem geometric_jacobi_area_same_second_distinct_fourth (r s u : ℝ)
 51293      (hs : |s|<r/2) (hu : |u|<r/2) (hne : s^2≠u^2) :
 51294      iteratedDeriv 2 (geometricJacobiArea (r/2+s) (r/2-s)) 0 =
 51295        iteratedDeriv 2 (geometricJacobiArea (r/2+u) (r/2-u)) 0 ∧
 51296      iteratedDeriv 4 (geometricJacobiArea (r/2+s) (r/2-s)) 0 ≠
 51297        iteratedDeriv 4 (geometricJacobiArea (r/2+u) (r/2-u)) 0 := by
 51298    constructor
 51299    · rw [geometric_jacobi_area_rs_second r s hs,geometric_jacobi_area_rs_second r u hu]
 51300    · rw [geometric_jacobi_area_rs_fourth r s hs,geometric_jacobi_area_rs_fourth r u hu]
 51301      intro he
 51302      exact hne (by linarith)
 51303  
 51304  /-- The actual geometric area germs differ, even when their quadratic coefficients agree. -/
 51305  theorem geometric_jacobi_area_not_eventually_eq (r s u : ℝ)
 51306      (hs : |s|<r/2) (hu : |u|<r/2) (hne : s^2≠u^2) :
 51307      ¬geometricJacobiArea (r/2+s) (r/2-s) =ᶠ[𝓝 0]
 51308        geometricJacobiArea (r/2+u) (r/2-u) := by
 51309    intro he
 51310    exact (geometric_jacobi_area_same_second_distinct_fourth r s u hs hu hne).2
 51311      (Filter.EventuallyEq.iteratedDeriv_eq 4 he)
 51312  
 51313  theorem geometric_jacobi_area_nonunique (r s u : ℝ)
 51314      (hs : |s|<r/2) (hu : |u|<r/2) (hne : s^2≠u^2) :
 51315      geometricJacobiArea (r/2+s) (r/2-s) ≠
 51316        geometricJacobiArea (r/2+u) (r/2-u) := by
 51317    intro he
 51318    exact (geometric_jacobi_area_same_second_distinct_fourth r s u hs hu hne).2
 51319      (congrArg (fun f : ℝ → ℝ => iteratedDeriv 4 f 0) he)
 51320  
 51321  #print axioms geometricJacobiField
 51322  #print axioms geometricJacobiVelocity
 51323  #print axioms geometricJacobiColumns
 51324  #print axioms geometricJacobiPositiveGram
 51325  #print axioms geometricJacobiArea
 51326  #print axioms curvature_action_smul_first
 51327  #print axioms transverse_basis_parallel
 51328  #print axioms geometric_jacobi_field_derivative
 51329  #print axioms geometric_jacobi_velocity_derivative
 51330  #print axioms geometric_jacobi_field_zero
 51331  #print axioms geometric_jacobi_velocity_zero
 51332  #print axioms geometric_jacobi_field_null_orthogonal
 51333  #print axioms geometric_jacobi_gram
 51334  #print axioms geometric_jacobi_positive_gram
 51335  #print axioms geometric_jacobi_gram_det
 51336  #print axioms geometric_jacobi_area_abs
 51337  #print axioms geometric_jacobi_area_zero
 51338  #print axioms geometric_jacobi_area_agrees_near_zero
 51339  #print axioms geometric_jacobi_screen_nondegenerate_near_zero
 51340  #print axioms geometric_jacobi_area_iterated_eq
 51341  #print axioms geometric_jacobi_area_initial_first
 51342  #print axioms geometric_jacobi_area_initial_second
 51343  #print axioms geometric_jacobi_area_initial_third
 51344  #print axioms geometric_jacobi_area_initial_fourth
 51345  #print axioms geometric_jacobi_area_second_eq_ricci
 51346  #print axioms geometric_jacobi_area_fourth_from_tidal
 51347  #print axioms geometric_jacobi_area_rs_second
 51348  #print axioms geometric_jacobi_area_rs_fourth
 51349  #print axioms geometric_jacobi_area_rs_quartic_coefficient
 51350  #print axioms geometric_jacobi_area_same_second_distinct_fourth
 51351  #print axioms geometric_jacobi_area_not_eventually_eq
 51352  #print axioms geometric_jacobi_area_nonunique
 51353  
 51354  end
 51355  end ChatgptAudit.Optical036
 51356  ''',
 51357      "TGLExt/QuarticClockTransport.lean":
 51358  r'''-- ---------------------------------------------------------------------
 51359  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 51360  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51361  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51362  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51363  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51364  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51365  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51366  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51367  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51368  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51369  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51370  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51371  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51372  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51373  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51374  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51375  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51376  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51377  -- ---------------------------------------------------------------------
 51378  import Mathlib.Analysis.Calculus.Deriv.Pow
 51379  import Mathlib.Analysis.Calculus.Deriv.Add
 51380  import Mathlib.Analysis.Calculus.Deriv.Mul
 51381  import Mathlib.Topology.Order.Basic
 51382  import Mathlib.Tactic
 51383  
 51384  set_option autoImplicit false
 51385  set_option maxHeartbeats 800000
 51386  namespace ChatgptAudit.Quartic037
 51387  open Filter
 51388  open scoped Topology
 51389  noncomputable section
 51390  
 51391  def cubicClock (lam t : ℝ) : ℝ := t + lam * t^3
 51392  
 51393  theorem cubic_clock_zero (lam : ℝ) : cubicClock lam 0 = 0 := by
 51394    simp [cubicClock]
 51395  
 51396  theorem cubic_clock_factor (lam t : ℝ) :
 51397      cubicClock lam t = t * (1 + lam * t^2) := by
 51398    unfold cubicClock
 51399    ring
 51400  
 51401  theorem cubic_clock_hasDerivAt_zero (lam : ℝ) :
 51402      HasDerivAt (cubicClock lam) 1 0 := by
 51403    have hpow : HasDerivAt (fun t : ℝ => t^3)
 51404        ((3 : ℝ) * (0 : ℝ)^(3-1) * 1) 0 :=
 51405      HasDerivAt.pow (hasDerivAt_id (0 : ℝ)) 3
 51406    have hscaled : HasDerivAt (fun t : ℝ => lam * t^3)
 51407        (lam * ((3 : ℝ) * (0 : ℝ)^(3-1) * 1)) 0 :=
 51408      HasDerivAt.const_mul lam hpow
 51409    have h : HasDerivAt (cubicClock lam)
 51410        (1 + lam * ((3 : ℝ) * (0 : ℝ)^(3-1) * 1)) 0 :=
 51411      HasDerivAt.add (hasDerivAt_id (0 : ℝ)) hscaled
 51412    simpa using h
 51413  
 51414  theorem cubic_clock_factor_tendsto (lam : ℝ) :
 51415      Tendsto (fun t : ℝ => 1 + lam * t^2) (𝓝 0) (𝓝 1) := by
 51416    have hc : Continuous (fun t : ℝ => 1 + lam * t^2) := by fun_prop
 51417    simpa using (hc.continuousAt (x := 0)).tendsto
 51418  
 51419  theorem cubic_clock_factor_positive (lam : ℝ) :
 51420      ∀ᶠ t : ℝ in 𝓝 0, 0 < 1 + lam * t^2 :=
 51421    (cubic_clock_factor_tendsto lam).eventually (lt_mem_nhds (by norm_num))
 51422  
 51423  theorem punctured_time_nonzero : ∀ᶠ t : ℝ in 𝓝[≠] 0, t ≠ 0 := by
 51424    filter_upwards [self_mem_nhdsWithin] with t ht
 51425    simpa using ht
 51426  
 51427  theorem cubic_clock_nonzero (lam : ℝ) :
 51428      ∀ᶠ t : ℝ in 𝓝[≠] 0, cubicClock lam t ≠ 0 := by
 51429    filter_upwards [(cubic_clock_factor_positive lam).filter_mono nhdsWithin_le_nhds,
 51430      punctured_time_nonzero] with t hp ht
 51431    rw [cubic_clock_factor]
 51432    exact mul_ne_zero ht (ne_of_gt hp)
 51433  
 51434  theorem cubic_clock_preserves_negative (lam : ℝ) :
 51435      ∀ᶠ t : ℝ in 𝓝 0, t < 0 → cubicClock lam t < 0 := by
 51436    filter_upwards [cubic_clock_factor_positive lam] with t hp ht
 51437    rw [cubic_clock_factor]
 51438    exact mul_neg_of_neg_of_pos ht hp
 51439  
 51440  theorem cubic_clock_tendsto_zero (lam : ℝ) :
 51441      Tendsto (cubicClock lam) (𝓝[≠] 0) (𝓝 0) := by
 51442    have h := (cubic_clock_hasDerivAt_zero lam).continuousAt.tendsto
 51443    rw [cubic_clock_zero] at h
 51444    exact h.mono_left nhdsWithin_le_nhds
 51445  
 51446  theorem cubic_clock_tendsto_punctured (lam : ℝ) :
 51447      Tendsto (cubicClock lam) (𝓝[≠] 0) (𝓝[≠] 0) := by
 51448    refine tendsto_nhdsWithin_iff.mpr ⟨cubic_clock_tendsto_zero lam, ?_⟩
 51449    simpa using cubic_clock_nonzero lam
 51450  
 51451  theorem cubic_clock_fourth_ratio (lam t : ℝ) (ht : t ≠ 0) :
 51452      (cubicClock lam t)^4 / t^4 = (1 + lam*t^2)^4 := by
 51453    rw [cubic_clock_factor, mul_pow]
 51454    field_simp
 51455  
 51456  theorem cubic_clock_quadratic_correction (lam t : ℝ) (ht : t ≠ 0) :
 51457      ((cubicClock lam t)^2 - t^2) / t^4 = 2*lam + lam^2*t^2 := by
 51458    rw [cubic_clock_factor]
 51459    field_simp
 51460    ring
 51461  
 51462  theorem cubic_clock_fourth_ratio_limit (lam : ℝ) :
 51463      Tendsto (fun t : ℝ => (cubicClock lam t)^4 / t^4) (𝓝[≠] 0) (𝓝 1) := by
 51464    have hfactor : Tendsto (fun t : ℝ => 1 + lam * t^2) (𝓝[≠] 0) (𝓝 1) :=
 51465      (cubic_clock_factor_tendsto lam).mono_left nhdsWithin_le_nhds
 51466    have h := hfactor.pow 4
 51467    have he : (fun t : ℝ => (cubicClock lam t)^4 / t^4) =ᶠ[𝓝[≠] 0]
 51468        (fun t : ℝ => (1 + lam*t^2)^4) := by
 51469      filter_upwards [punctured_time_nonzero] with t ht
 51470      exact cubic_clock_fourth_ratio lam t ht
 51471    exact (Filter.tendsto_congr' he).mpr (by simpa using h)
 51472  
 51473  theorem cubic_clock_quadratic_correction_limit (lam : ℝ) :
 51474      Tendsto (fun t : ℝ => ((cubicClock lam t)^2-t^2)/t^4)
 51475        (𝓝[≠] 0) (𝓝 (2*lam)) := by
 51476    have hc : Continuous (fun t : ℝ => 2*lam + lam^2*t^2) := by fun_prop
 51477    have h : Tendsto (fun t : ℝ => 2*lam + lam^2*t^2) (𝓝[≠] 0) (𝓝 (2*lam)) := by
 51478      simpa using (hc.continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
 51479    have he : (fun t : ℝ => ((cubicClock lam t)^2-t^2)/t^4) =ᶠ[𝓝[≠] 0]
 51480        (fun t : ℝ => 2*lam + lam^2*t^2) := by
 51481      filter_upwards [punctured_time_nonzero] with t ht
 51482      exact cubic_clock_quadratic_correction lam t ht
 51483    exact (Filter.tendsto_congr' he).mpr h
 51484  
 51485  theorem quartic_remainder_clock_transport (f : ℝ → ℝ) (a C lam : ℝ)
 51486      (hf : Tendsto (fun t : ℝ => (f t-a*t^2)/t^4) (𝓝[≠] 0) (𝓝 C)) :
 51487      Tendsto (fun t : ℝ => (f (cubicClock lam t)-a*t^2)/t^4)
 51488        (𝓝[≠] 0) (𝓝 (C+2*a*lam)) := by
 51489    have hbase := hf.comp (cubic_clock_tendsto_punctured lam)
 51490    have h := (hbase.mul (cubic_clock_fourth_ratio_limit lam)).add
 51491      ((cubic_clock_quadratic_correction_limit lam).const_mul a)
 51492    have hlim : C * 1 + a * (2 * lam) = C + 2*a*lam := by ring
 51493    rw [hlim] at h
 51494    have h' : Tendsto
 51495        (fun t : ℝ => ((f (cubicClock lam t)-a*(cubicClock lam t)^2)/(cubicClock lam t)^4) *
 51496            ((cubicClock lam t)^4/t^4) +
 51497          a*(((cubicClock lam t)^2-t^2)/t^4))
 51498        (𝓝[≠] 0) (𝓝 (C+2*a*lam)) := by
 51499      simpa only [Function.comp_def] using h
 51500    apply h'.congr'
 51501    filter_upwards [punctured_time_nonzero, cubic_clock_nonzero lam] with t ht hp
 51502    field_simp [ht, hp]
 51503    ring
 51504  
 51505  theorem quartic_coefficient_clock_invariant (f : ℝ → ℝ) (C lam : ℝ)
 51506      (hf : Tendsto (fun t : ℝ => f t/t^4) (𝓝[≠] 0) (𝓝 C)) :
 51507      Tendsto (fun t : ℝ => f (cubicClock lam t)/t^4) (𝓝[≠] 0) (𝓝 C) := by
 51508    simpa using quartic_remainder_clock_transport f 0 C lam (by simpa using hf)
 51509  
 51510  theorem common_clock_preserves_quartic_defect (f g : ℝ → ℝ) (C lam : ℝ)
 51511      (h : Tendsto (fun t : ℝ => (f t-g t)/t^4) (𝓝[≠] 0) (𝓝 C)) :
 51512      Tendsto (fun t : ℝ => (f (cubicClock lam t)-g (cubicClock lam t))/t^4)
 51513        (𝓝[≠] 0) (𝓝 C) :=
 51514    quartic_coefficient_clock_invariant (fun t => f t-g t) C lam h
 51515  
 51516  #print axioms cubicClock
 51517  #print axioms cubic_clock_zero
 51518  #print axioms cubic_clock_factor
 51519  #print axioms cubic_clock_hasDerivAt_zero
 51520  #print axioms cubic_clock_factor_tendsto
 51521  #print axioms cubic_clock_factor_positive
 51522  #print axioms punctured_time_nonzero
 51523  #print axioms cubic_clock_nonzero
 51524  #print axioms cubic_clock_preserves_negative
 51525  #print axioms cubic_clock_tendsto_zero
 51526  #print axioms cubic_clock_tendsto_punctured
 51527  #print axioms cubic_clock_fourth_ratio
 51528  #print axioms cubic_clock_quadratic_correction
 51529  #print axioms cubic_clock_fourth_ratio_limit
 51530  #print axioms cubic_clock_quadratic_correction_limit
 51531  #print axioms quartic_remainder_clock_transport
 51532  #print axioms quartic_coefficient_clock_invariant
 51533  #print axioms common_clock_preserves_quartic_defect
 51534  end
 51535  end ChatgptAudit.Quartic037
 51536  ''',
 51537      "TGLExt/BinaryRelativeQuartic.lean":
 51538  r'''-- ---------------------------------------------------------------------
 51539  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 51540  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51541  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51542  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51543  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51544  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51545  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51546  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51547  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51548  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51549  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51550  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51551  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51552  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51553  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51554  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51555  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51556  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51557  -- ---------------------------------------------------------------------
 51558  import TGLExt.UniformQuadraticResponse
 51559  import TGLExt.RelativeEntropyFisherLimit
 51560  
 51561  set_option autoImplicit false
 51562  set_option maxHeartbeats 1400000
 51563  
 51564  namespace ChatgptAudit.Quartic037
 51565  
 51566  open Filter Topology Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Response028
 51567  
 51568  noncomputable section
 51569  
 51570  /- The affine variable y is used only to instantiate the verified finite-state
 51571  relative-entropy theorem. Physical time enters through y = -regularParameter t.
 51572  No global positivity of the auxiliary affine curve is postulated. -/
 51573  
 51574  theorem binary_affine_derivative (k y : ℝ) (i : Fin 2) :
 51575      HasDerivAt (fun z : ℝ => siteW (1 / 3 + k * z) i)
 51576        (if i = 0 then k else -k) y := by
 51577    have h := ((hasDerivAt_id y).const_mul k).const_add (1 / 3 : ℝ)
 51578    fin_cases i
 51579    · simpa [siteW] using h
 51580    · simpa [siteW] using h.const_sub 1
 51581  
 51582  def binaryAffineCurve (k : ℝ) : DiagonalStateCurve (siteW (1 / 3)) where
 51583    weights y := siteW (1 / 3 + k * y)
 51584    tangent _ i := if i = 0 then k else -k
 51585    at_zero i := by simp only [mul_zero, add_zero]
 51586    trace_one y := siteW_sum _
 51587    derivative_zero i := binary_affine_derivative k 0 i
 51588    derivative_past := Filter.Eventually.of_forall (fun y i => binary_affine_derivative k y i)
 51589    tangent_continuous i := continuousAt_const
 51590  
 51591  theorem binary_affine_relative_quadratic_limit (k : ℝ) :
 51592      Tendsto
 51593        (fun y : ℝ => diagonalRelativeEntropy (siteW (1 / 3 + k * y))
 51594          (siteW (1 / 3)) / y ^ 2)
 51595        (𝓝[<] 0) (𝓝 ((9 / 4) * k ^ 2)) := by
 51596    have h := relative_entropy_curve_quadratic_limit (binaryAffineCurve k)
 51597      (siteW_pos (by norm_num) (by norm_num))
 51598    have hc : diagonalFisher (siteW (1 / 3)) ((binaryAffineCurve k).tangent 0) / 2 =
 51599        (9 / 4) * k ^ 2 := by
 51600      norm_num [diagonalFisher, binaryAffineCurve, siteW, Fin.sum_univ_two]
 51601      ring
 51602    rw [hc] at h
 51603    exact h
 51604  
 51605  def binaryRelativeAt (k t : ℝ) : ℝ :=
 51606    diagonalRelativeEntropy (siteW (1 / 3 - k * regularParameter t)) (siteW (1 / 3))
 51607  
 51608  theorem quartic_punctured_time_nonzero : ∀ᶠ t : ℝ in 𝓝[≠] 0, t ≠ 0 := by
 51609    filter_upwards [self_mem_nhdsWithin] with t ht
 51610    simpa only [Set.mem_compl_iff, Set.mem_singleton_iff] using ht
 51611  
 51612  theorem quartic_time_tendsto_zero :
 51613      Tendsto (fun t : ℝ => t) (𝓝[≠] 0) (𝓝 0) :=
 51614    tendsto_id'.mpr nhdsWithin_le_nhds
 51615  
 51616  theorem quartic_regular_parameter_tendsto_zero :
 51617      Tendsto regularParameter (𝓝[≠] (0 : ℝ)) (𝓝 0) := by
 51618    apply squeeze_zero regular_parameter_nonnegative regular_parameter_le_square
 51619    simpa using quartic_time_tendsto_zero.pow 2
 51620  
 51621  theorem quartic_negative_regular_parameter_tendsto :
 51622      Tendsto (fun t : ℝ => -regularParameter t) (𝓝[≠] 0) (𝓝[<] 0) := by
 51623    apply tendsto_nhdsWithin_iff.mpr
 51624    constructor
 51625    · simpa only [neg_zero] using quartic_regular_parameter_tendsto_zero.neg
 51626    · filter_upwards [quartic_punctured_time_nonzero] with t ht
 51627      change -regularParameter t < 0
 51628      linarith [regular_parameter_positive t ht]
 51629  
 51630  theorem quartic_regular_parameter_ratio :
 51631      Tendsto (fun t : ℝ => regularParameter t / t ^ 2) (𝓝[≠] 0) (𝓝 1) := by
 51632    simpa only [one_mul, one_pow, id_eq] using
 51633      regular_parameter_ratio_along 1 id quartic_time_tendsto_zero
 51634        quartic_punctured_time_nonzero
 51635  
 51636  theorem binary_relative_quartic_identity (k t : ℝ) (ht : t ≠ 0) :
 51637      binaryRelativeAt k t / t ^ 4 =
 51638        (diagonalRelativeEntropy (siteW (1 / 3 + k * (-regularParameter t)))
 51639          (siteW (1 / 3)) / (-regularParameter t) ^ 2) *
 51640        (regularParameter t / t ^ 2) ^ 2 := by
 51641    have hh : regularParameter t ≠ 0 := ne_of_gt (regular_parameter_positive t ht)
 51642    have hq : 1 / 3 + k * (-regularParameter t) = 1 / 3 - k * regularParameter t := by
 51643      ring
 51644    unfold binaryRelativeAt
 51645    rw [hq]
 51646    field_simp [ht, hh]
 51647  
 51648  theorem binary_relative_quartic_limit (k : ℝ) :
 51649      Tendsto (fun t : ℝ => binaryRelativeAt k t / t ^ 4)
 51650        (𝓝[≠] 0) (𝓝 ((9 / 4) * k ^ 2)) := by
 51651    have hlocal := (binary_affine_relative_quadratic_limit k).comp
 51652      quartic_negative_regular_parameter_tendsto
 51653    have h := hlocal.mul (quartic_regular_parameter_ratio.pow 2)
 51654    have h' : Tendsto
 51655        (fun t : ℝ =>
 51656          (diagonalRelativeEntropy (siteW (1 / 3 + k * (-regularParameter t)))
 51657            (siteW (1 / 3)) / (-regularParameter t) ^ 2) *
 51658          (regularParameter t / t ^ 2) ^ 2)
 51659        (𝓝[≠] 0) (𝓝 ((9 / 4) * k ^ 2)) := by
 51660      simpa only [Function.comp_def, one_pow, mul_one] using h
 51661    apply h'.congr'
 51662    filter_upwards [quartic_punctured_time_nonzero] with t ht
 51663    exact (binary_relative_quartic_identity k t ht).symm
 51664  
 51665  theorem binary_relative_admissible (k t : ℝ) (hk : 0 ≤ k) (hb : k ≤ 1 / 12) :
 51666      0 < 1 / 3 - k * regularParameter t ∧ 1 / 3 - k * regularParameter t < 1 := by
 51667    have hl := mul_nonneg hk (regular_parameter_nonnegative t)
 51668    have hu := (mul_le_of_le_one_right hk (regular_parameter_lt_one t).le).trans hb
 51669    constructor <;> linarith
 51670  
 51671  theorem binary_relative_nonnegative (k t : ℝ) (hk : 0 ≤ k) (hb : k ≤ 1 / 12) :
 51672      0 ≤ binaryRelativeAt k t := by
 51673    obtain ⟨h0, h1⟩ := binary_relative_admissible k t hk hb
 51674    exact (third_binary_relative_bound (1 / 3 - k * regularParameter t) h0 h1).1
 51675  
 51676  theorem binary_relative_quartic_bound (k : ℝ) (hk : 0 ≤ k) (hb : k ≤ 1 / 12)
 51677      (t : ℝ) :
 51678      0 ≤ binaryRelativeAt k t / t ^ 4 ∧
 51679        binaryRelativeAt k t / t ^ 4 ≤ (9 / 2) * k ^ 2 := by
 51680    constructor
 51681    · exact div_nonneg (binary_relative_nonnegative k t hk hb) (by positivity)
 51682    · by_cases ht : t = 0
 51683      · simp only [ht, zero_pow (by decide : 4 ≠ 0), div_zero]
 51684        positivity
 51685      have hh : (regularParameter t) ^ 2 ≤ t ^ 4 := by
 51686        have hn := regular_parameter_nonnegative t
 51687        have hu := regular_parameter_le_square t
 51688        nlinarith [mul_nonneg (sub_nonneg.mpr hu) (add_nonneg (sq_nonneg t) hn)]
 51689      obtain ⟨h0, h1⟩ := binary_relative_admissible k t hk hb
 51690      have hbound := (third_binary_relative_bound (1 / 3 - k * regularParameter t) h0 h1).2
 51691      have hnum : binaryRelativeAt k t ≤ ((9 / 2) * k ^ 2) * t ^ 4 := by
 51692        calc
 51693          binaryRelativeAt k t ≤ (9 / 2) * (1 / 3 - k * regularParameter t - 1 / 3) ^ 2 :=
 51694            hbound
 51695          _ = ((9 / 2) * k ^ 2) * (regularParameter t) ^ 2 := by ring
 51696          _ ≤ ((9 / 2) * k ^ 2) * t ^ 4 := mul_le_mul_of_nonneg_left hh (by positivity)
 51697      have ht4 : 0 < t ^ 4 := by
 51698        simpa only [← pow_mul] using sq_pos_of_ne_zero (pow_ne_zero 2 ht)
 51699      exact (div_le_iff₀ ht4).mpr hnum
 51700  
 51701  #print axioms binary_affine_derivative
 51702  #print axioms binaryAffineCurve
 51703  #print axioms binary_affine_relative_quadratic_limit
 51704  #print axioms binaryRelativeAt
 51705  #print axioms quartic_punctured_time_nonzero
 51706  #print axioms quartic_time_tendsto_zero
 51707  #print axioms quartic_regular_parameter_tendsto_zero
 51708  #print axioms quartic_negative_regular_parameter_tendsto
 51709  #print axioms quartic_regular_parameter_ratio
 51710  #print axioms binary_relative_quartic_identity
 51711  #print axioms binary_relative_quartic_limit
 51712  #print axioms binary_relative_admissible
 51713  #print axioms binary_relative_nonnegative
 51714  #print axioms binary_relative_quartic_bound
 51715  
 51716  end
 51717  
 51718  end ChatgptAudit.Quartic037
 51719  ''',
 51720      "TGLExt/SummableRelativeQuartic.lean":
 51721  r'''-- ---------------------------------------------------------------------
 51722  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 51723  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51724  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51725  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51726  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51727  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51728  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51729  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51730  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51731  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51732  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51733  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51734  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51735  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51736  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51737  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51738  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51739  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51740  -- ---------------------------------------------------------------------
 51741  import TGLExt.BinaryRelativeQuartic
 51742  import Mathlib.Analysis.Normed.Group.Tannery
 51743  
 51744  set_option autoImplicit false
 51745  set_option maxHeartbeats 1400000
 51746  
 51747  namespace ChatgptAudit.Quartic037
 51748  
 51749  open Filter Topology Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Response028
 51750  
 51751  noncomputable section
 51752  
 51753  /- These are limits of the existing global states and their existing entropy.
 51754  No moving finite cutoff is asserted here. Centering a finite-cutoff entropy by
 51755  the full amplitudeMass at fourth order would require quantitative tail control,
 51756  or a different centering using the mass actually retained by the cutoff. -/
 51757  
 51758  theorem amplitude_relative_as_binary_sum (b : SummableAmplitude) (t : ℝ) :
 51759      amplitudeRelativeEntropy b t = ∑' n, binaryRelativeAt (b.value n) t := rfl
 51760  
 51761  theorem amplitude_relative_quartic_sum (b : SummableAmplitude) (t : ℝ) :
 51762      amplitudeRelativeEntropy b t / t ^ 4 =
 51763        ∑' n, binaryRelativeAt (b.value n) t / t ^ 4 := by
 51764    rw [amplitude_relative_as_binary_sum, tsum_div_const]
 51765  
 51766  theorem amplitude_relative_quartic_limit (b : SummableAmplitude) :
 51767      Tendsto (fun t : ℝ => amplitudeRelativeEntropy b t / t ^ 4)
 51768        (𝓝[≠] 0) (𝓝 ((9 / 4) * amplitudeSquareMass b)) := by
 51769    have hbound : ∀ᶠ t : ℝ in 𝓝[≠] 0, ∀ n : ℕ,
 51770        ‖binaryRelativeAt (b.value n) t / t ^ 4‖ ≤ (9 / 2) * (b.value n) ^ 2 := by
 51771      apply Filter.Eventually.of_forall
 51772      intro t n
 51773      obtain ⟨h0, h1⟩ := binary_relative_quartic_bound (b.value n)
 51774        (b.nonnegative n) (b.bound n) t
 51775      simpa only [Real.norm_eq_abs, abs_of_nonneg h0] using h1
 51776    have h : Tendsto
 51777        (fun t : ℝ => ∑' n, binaryRelativeAt (b.value n) t / t ^ 4)
 51778        (𝓝[≠] 0) (𝓝 (∑' n, (9 / 4) * (b.value n) ^ 2)) :=
 51779      tendsto_tsum_of_dominated_convergence
 51780        ((amplitude_square_summable b).mul_left (9 / 2))
 51781        (fun n => binary_relative_quartic_limit (b.value n)) hbound
 51782    have hsum : (∑' n, (9 / 4) * (b.value n) ^ 2) =
 51783        (9 / 4) * amplitudeSquareMass b := by
 51784      rw [tsum_mul_left]
 51785      rfl
 51786    rw [hsum] at h
 51787    apply h.congr'
 51788    exact Filter.Eventually.of_forall (fun t => (amplitude_relative_quartic_sum b t).symm)
 51789  
 51790  theorem amplitude_entropy_quartic_identity (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0) :
 51791      (amplitudeEntropyIncrement b t + Real.log 2 * amplitudeMass b * t ^ 2) / t ^ 4 =
 51792        Real.log 2 * amplitudeMass b / (1 + t ^ 2) -
 51793          amplitudeRelativeEntropy b t / t ^ 4 := by
 51794    have hd : 1 + t ^ 2 ≠ 0 := ne_of_gt (by positivity : 0 < 1 + t ^ 2)
 51795    unfold amplitudeEntropyIncrement amplitudeModularIncrement regularParameter
 51796    field_simp [ht, hd]; ring
 51797  
 51798  theorem amplitude_entropy_quartic_limit (b : SummableAmplitude) :
 51799      Tendsto
 51800        (fun t : ℝ => (amplitudeEntropyIncrement b t +
 51801          Real.log 2 * amplitudeMass b * t ^ 2) / t ^ 4)
 51802        (𝓝[≠] 0)
 51803        (𝓝 (Real.log 2 * amplitudeMass b - (9 / 4) * amplitudeSquareMass b)) := by
 51804    have hden : Tendsto (fun t : ℝ => 1 + t ^ 2) (𝓝[≠] 0) (𝓝 (1 : ℝ)) := by
 51805      simpa only [zero_pow (by decide : 2 ≠ 0), add_zero] using
 51806        (quartic_time_tendsto_zero.pow 2).const_add 1
 51807    have hconst : Tendsto (fun _ : ℝ => Real.log 2 * amplitudeMass b)
 51808        (𝓝[≠] 0) (𝓝 (Real.log 2 * amplitudeMass b)) := tendsto_const_nhds
 51809    have hmod : Tendsto (fun t : ℝ => Real.log 2 * amplitudeMass b / (1 + t ^ 2))
 51810        (𝓝[≠] 0) (𝓝 (Real.log 2 * amplitudeMass b)) := by
 51811      have hq := hconst.div hden (by norm_num : (1 : ℝ) ≠ 0)
 51812      change Tendsto (fun t : ℝ => Real.log 2 * amplitudeMass b / (1 + t ^ 2))
 51813        (𝓝[≠] 0) (𝓝 ((Real.log 2 * amplitudeMass b) / 1)) at hq
 51814      simpa only [div_one] using hq
 51815    have h := hmod.sub (amplitude_relative_quartic_limit b)
 51816    apply h.congr'
 51817    filter_upwards [quartic_punctured_time_nonzero] with t ht
 51818    exact (amplitude_entropy_quartic_identity b t ht).symm
 51819  
 51820  theorem amplitude_square_mass_le_mass_twelfth (b : SummableAmplitude) :
 51821      amplitudeSquareMass b ≤ amplitudeMass b / 12 := by
 51822    have hterm (n : ℕ) : (b.value n) ^ 2 ≤ b.value n / 12 := by
 51823      have hn := b.nonnegative n
 51824      have hb := b.bound n
 51825      nlinarith
 51826    have hsum : Summable (fun n => b.value n / 12) := by
 51827      simpa only [div_eq_mul_inv] using b.summable.mul_right ((12 : ℝ)⁻¹)
 51828    have h := (amplitude_square_summable b).tsum_le_tsum hterm hsum
 51829    simpa only [tsum_div_const, amplitudeSquareMass, amplitudeMass] using h
 51830  
 51831  #print axioms amplitude_relative_as_binary_sum
 51832  #print axioms amplitude_relative_quartic_sum
 51833  #print axioms amplitude_relative_quartic_limit
 51834  #print axioms amplitude_entropy_quartic_identity
 51835  #print axioms amplitude_entropy_quartic_limit
 51836  #print axioms amplitude_square_mass_le_mass_twelfth
 51837  
 51838  end
 51839  
 51840  end ChatgptAudit.Quartic037
 51841  ''',
 51842      "TGLExt/JacobiAreaQuarticLimit.lean":
 51843  r'''-- ---------------------------------------------------------------------
 51844  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 51845  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51846  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51847  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51848  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51849  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51850  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51851  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51852  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51853  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51854  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51855  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51856  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51857  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51858  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51859  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51860  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51861  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51862  -- ---------------------------------------------------------------------
 51863  import TGLExt.OpticalAreaFreedom
 51864  import Mathlib.Analysis.Calculus.Taylor
 51865  
 51866  set_option autoImplicit false
 51867  set_option maxHeartbeats 4000000
 51868  
 51869  namespace ChatgptAudit.Quartic037
 51870  open Filter Set ChatgptAudit.Optical036
 51871  open scoped Topology
 51872  noncomputable section
 51873  
 51874  /- The fourth Taylor polynomial is evaluated from the already proved derivatives.
 51875  Taylor--Peano then controls the remainder. Only after that theorem is applied do
 51876  we divide on the punctured neighbourhood and transport the result to inducedArea. -/
 51877  
 51878  theorem optical_jacobi_taylor_four (a c : ℝ) (ha : 0≤a) (hc : 0≤c) (t : ℝ) :
 51879      taylorWithinEval (opticalJacobiArea a c) 4 univ 0 t =
 51880        1-(a+c)*t^2/2+(a^2+6*a*c+c^2)/24*t^4 := by
 51881    norm_num [taylor_within_apply,Finset.sum_range_succ,iteratedDerivWithin_univ,
 51882      iteratedDeriv_zero,optical_jacobi_area_zero,
 51883      optical_jacobi_area_iterated_one_zero a c ha hc,
 51884      optical_jacobi_area_iterated_two_zero a c ha hc,
 51885      optical_jacobi_area_iterated_three_zero a c ha hc,
 51886      optical_jacobi_area_iterated_four_zero a c ha hc]; ring
 51887  
 51888  theorem optical_jacobi_taylor_remainder_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51889      Tendsto (fun t : ℝ =>
 51890        (opticalJacobiArea a c t-
 51891          (1-(a+c)*t^2/2+(a^2+6*a*c+c^2)/24*t^4))/t^4)
 51892        (𝓝 0) (𝓝 0) := by
 51893    have h := Real.taylor_tendsto (f := opticalJacobiArea a c)
 51894      (x₀ := 0) (n := 4) (s := univ) convex_univ (mem_univ 0)
 51895      (optical_jacobi_area_contDiff a c).contDiffOn
 51896    simpa only [nhdsWithin_univ,sub_zero,optical_jacobi_taylor_four a c ha hc] using h
 51897  
 51898  theorem optical_jacobi_area_quartic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51899      Tendsto (fun t : ℝ => (opticalJacobiArea a c t-1+(a+c)*t^2/2)/t^4)
 51900        (𝓝[≠] 0) (𝓝 ((a^2+6*a*c+c^2)/24)) := by
 51901    have h0 := (optical_jacobi_taylor_remainder_limit a c ha hc).mono_left
 51902      (show 𝓝[≠] (0 : ℝ) ≤ 𝓝 0 from nhdsWithin_le_nhds)
 51903    have hq := h0.add_const ((a^2+6*a*c+c^2)/24)
 51904    have he :
 51905        (fun t : ℝ => (opticalJacobiArea a c t-1+(a+c)*t^2/2)/t^4) =ᶠ[𝓝[≠] 0]
 51906        (fun t : ℝ =>
 51907          (opticalJacobiArea a c t-
 51908            (1-(a+c)*t^2/2+(a^2+6*a*c+c^2)/24*t^4))/t^4+
 51909              (a^2+6*a*c+c^2)/24) := by
 51910      filter_upwards [self_mem_nhdsWithin] with t ht
 51911      have ht0 : t≠0 := ht
 51912      field_simp [ht0]; ring
 51913    exact (tendsto_congr' he).2 (by simpa only [zero_add] using hq)
 51914  
 51915  /-- Effective fourth-order asymptotics of the geometric Jacobi screen area. -/
 51916  theorem geometric_jacobi_area_quartic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c) :
 51917      Tendsto (fun t : ℝ => (geometricJacobiArea a c t-1+(a+c)*t^2/2)/t^4)
 51918        (𝓝[≠] 0) (𝓝 ((a^2+6*a*c+c^2)/24)) := by
 51919    have he :
 51920        (fun t : ℝ => (geometricJacobiArea a c t-1+(a+c)*t^2/2)/t^4) =ᶠ[𝓝[≠] 0]
 51921        (fun t : ℝ => (opticalJacobiArea a c t-1+(a+c)*t^2/2)/t^4) := by
 51922      filter_upwards [(geometric_jacobi_area_agrees_near_zero a c ha hc).filter_mono
 51923        (show 𝓝[≠] (0 : ℝ) ≤ 𝓝 0 from nhdsWithin_le_nhds)] with t ht
 51924      rw [ht]
 51925    exact (tendsto_congr' he).2 (optical_jacobi_area_quartic_limit a c ha hc)
 51926  
 51927  theorem geometric_jacobi_area_rs_quartic_limit (r s : ℝ) (hs : |s|<r/2) :
 51928      Tendsto (fun t : ℝ =>
 51929        (geometricJacobiArea (r/2+s) (r/2-s) t-1+r*t^2/2)/t^4)
 51930        (𝓝[≠] 0) (𝓝 (r^2/12-s^2/6)) := by
 51931    obtain ⟨ha,hc⟩ := optical_rs_positive_coefficients r s hs
 51932    have hsum : r/2+s+(r/2-s)=r := by ring
 51933    have hcoeff :
 51934        ((r/2+s)^2+6*(r/2+s)*(r/2-s)+(r/2-s)^2)/24=r^2/12-s^2/6 := by ring
 51935    simpa only [hsum,hcoeff] using
 51936      geometric_jacobi_area_quartic_limit (r/2+s) (r/2-s) ha.le hc.le
 51937  
 51938  #print axioms optical_jacobi_taylor_four
 51939  #print axioms optical_jacobi_taylor_remainder_limit
 51940  #print axioms optical_jacobi_area_quartic_limit
 51941  #print axioms geometric_jacobi_area_quartic_limit
 51942  #print axioms geometric_jacobi_area_rs_quartic_limit
 51943  
 51944  end
 51945  end ChatgptAudit.Quartic037
 51946  ''',
 51947      "TGLExt/FourthOrderMatchingControls.lean":
 51948  r'''-- ---------------------------------------------------------------------
 51949  -- PEDRA DA BANCADA CHATGPT — ENTREGA_037 (06/09/2026), transposta em 06/09/2026
 51950  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 51951  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 51952  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 51953  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 51954  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 51955  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 51956  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 51957  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 51958  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 51959  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 51960  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 51961  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 51962  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 51963  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 51964  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 51965  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 51966  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 51967  -- ---------------------------------------------------------------------
 51968  import TGLExt.JacobiAreaQuarticLimit
 51969  import TGLExt.SummableRelativeQuartic
 51970  
 51971  set_option autoImplicit false
 51972  set_option maxHeartbeats 4000000
 51973  
 51974  namespace ChatgptAudit.Quartic037
 51975  
 51976  open Filter ChatgptAudit.Response028 ChatgptAudit.Optical036
 51977  open scoped Topology
 51978  
 51979  noncomputable section
 51980  
 51981  /-- Ricci trace selected by the already established quadratic matching. -/
 51982  def quarticMatchedRicci (b : SummableAmplitude) (eta : ℝ) : ℝ :=
 51983    2*Real.log 2*amplitudeMass b/eta
 51984  
 51985  def entropyQuarticCoefficient (b : SummableAmplitude) : ℝ :=
 51986    Real.log 2*amplitudeMass b-(9/4)*amplitudeSquareMass b
 51987  
 51988  /-- The fourth-order coefficient, with the same parameter on both sides. -/
 51989  def quarticMatchingCoefficient (b : SummableAmplitude) (eta s : ℝ) : ℝ :=
 51990    entropyQuarticCoefficient b-
 51991      eta*((quarticMatchedRicci b eta)^2/12-s^2/6)
 51992  
 51993  def quarticStateAreaDefect (b : SummableAmplitude) (eta s t : ℝ) : ℝ :=
 51994    amplitudeEntropyIncrement b t-
 51995      eta*(geometricJacobiArea
 51996        (quarticMatchedRicci b eta/2+s) (quarticMatchedRicci b eta/2-s) t-1)
 51997  
 51998  theorem quartic_matched_ricci_cancellation (b : SummableAmplitude) (eta : ℝ)
 51999      (heta : eta≠0) :
 52000      eta*quarticMatchedRicci b eta/2=Real.log 2*amplitudeMass b := by
 52001    unfold quarticMatchedRicci
 52002    field_simp [heta]
 52003  
 52004  theorem quartic_state_area_defect_identity (b : SummableAmplitude) (eta s : ℝ)
 52005      (heta : eta≠0) (t : ℝ) :
 52006      (amplitudeEntropyIncrement b t+Real.log 2*amplitudeMass b*t^2)/t^4-
 52007        eta*((geometricJacobiArea
 52008          (quarticMatchedRicci b eta/2+s) (quarticMatchedRicci b eta/2-s) t-1+
 52009          quarticMatchedRicci b eta*t^2/2)/t^4)=
 52010        quarticStateAreaDefect b eta s t/t^4 := by
 52011    unfold quarticStateAreaDefect
 52012    rw [← mul_div_assoc, ← sub_div]
 52013    congr 1
 52014    rw [← quartic_matched_ricci_cancellation b eta heta]
 52015    ring
 52016  
 52017  /-- A genuine punctured limit, obtained from the two proved Taylor remainders. -/
 52018  theorem quartic_state_area_defect_limit (b : SummableAmplitude) (eta s : ℝ)
 52019      (heta : eta≠0) (hs : |s|<quarticMatchedRicci b eta/2) :
 52020      Tendsto (fun t : ℝ => quarticStateAreaDefect b eta s t/t^4)
 52021        (𝓝[≠] 0) (𝓝 (quarticMatchingCoefficient b eta s)) := by
 52022    have h := (amplitude_entropy_quartic_limit b).sub
 52023      ((geometric_jacobi_area_rs_quartic_limit (quarticMatchedRicci b eta) s hs).const_mul eta)
 52024    apply h.congr'
 52025    exact Filter.Eventually.of_forall
 52026      (fun t => quartic_state_area_defect_identity b eta s heta t)
 52027  
 52028  theorem quartic_state_area_matching_iff (b : SummableAmplitude) (eta s : ℝ)
 52029      (heta : eta≠0) (hs : |s|<quarticMatchedRicci b eta/2) :
 52030      Tendsto (fun t : ℝ => quarticStateAreaDefect b eta s t/t^4)
 52031        (𝓝[≠] 0) (𝓝 0) ↔
 52032        entropyQuarticCoefficient b=
 52033          eta*((quarticMatchedRicci b eta)^2/12-s^2/6) := by
 52034    have h := quartic_state_area_defect_limit b eta s heta hs
 52035    constructor
 52036    · intro hz
 52037      have he : quarticMatchingCoefficient b eta s=0 :=
 52038        tendsto_nhds_unique h hz
 52039      exact sub_eq_zero.mp he
 52040    · intro hm
 52041      have he : quarticMatchingCoefficient b eta s=0 := sub_eq_zero.mpr hm
 52042      simpa only [he] using h
 52043  
 52044  theorem quartic_log_two_bounds : (1/2 : ℝ)≤Real.log 2 ∧ Real.log 2≤1 := by
 52045    constructor
 52046    · have h := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ)<2)
 52047      norm_num at h
 52048      exact h
 52049    · have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ)<2)
 52050      norm_num at h
 52051      exact h
 52052  
 52053  /-- Algebraic obstruction valid for every anisotropy parameter, before geometric
 52054      admissibility is imposed. The bound concerns fourth-order matching only. -/
 52055  theorem quartic_coefficient_lower_bound_algebra (ell B B2 eta s : ℝ)
 52056      (hell_lower : 1/2≤ell) (hell_upper : ell≤1)
 52057      (hB : 0≤B) (hBeta : B≤eta) (hB2 : B2≤B/12) (heta : 0<eta) :
````
