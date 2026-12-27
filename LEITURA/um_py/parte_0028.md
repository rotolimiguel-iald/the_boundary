<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 28 de 484 · reading edition, part 28 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 33.077 a 34.350 do um.py; bytes [2003632, 2074703) da fonte (o original exato desta faixa: `curl -L -r 2003632-2074702 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0027.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0029.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0028.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 33077      ← (innerSL ℂ v).intervalIntegral_comp_comm
 33078        ((modular_orbit_continuous A w).intervalIntegrable 0 T)]
 33079    rfl
 33080  
 33081  theorem period_average_re_inner (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 33082      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (v w : TowerHilbert P) :
 33083      (inner ℂ v (periodAverage P T hT A w)).re =
 33084        T⁻¹ * (∫ t in (0 : ℝ)..T, (inner ℂ v (modularConjugation P t A w)).re) := by
 33085    have hi := Complex.reCLM.intervalIntegral_comp_comm (μ := volume)
 33086      ((modular_conjugation_inner_continuous P A v w).intervalIntegrable 0 T)
 33087    change (∫ t in (0 : ℝ)..T, (inner ℂ v (modularConjugation P t A w)).re) =
 33088      (∫ t in (0 : ℝ)..T, inner ℂ v (modularConjugation P t A w)).re at hi
 33089    rw [period_average_inner P T hT A v w]
 33090    change Complex.reCLM
 33091        (T⁻¹ • (∫ t in (0 : ℝ)..T, inner ℂ v (modularConjugation P t A w))) = _
 33092    rw [Complex.reCLM.map_smul]
 33093    change T⁻¹ * (∫ t in (0 : ℝ)..T, inner ℂ v (modularConjugation P t A w)).re = _
 33094    rw [← hi]
 33095  
 33096  /-- Positive input gives a nonnegative real diagonal form for every interval length T>0. -/
 33097  theorem period_average_re_inner_nonneg (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 33098      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A.IsPositive)
 33099      (v : TowerHilbert P) :
 33100      0 ≤ (inner ℂ v (periodAverage P T hT A v)).re := by
 33101    rw [period_average_re_inner P T hT A v v]
 33102    apply mul_nonneg (inv_nonneg.mpr hT.le)
 33103    apply intervalIntegral.integral_nonneg_of_forall hT.le
 33104    intro t
 33105    rw [modular_conjugation_inner]
 33106    exact hA.re_inner_nonneg_right _
 33107  
 33108  /-- Nonnegativity passes through the strong limit; any contract agrees with the constructed one. -/
 33109  theorem expectation_re_inner_nonneg (P : SiteProfile) (I : ExpectationInput P)
 33110      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 33111      (hmem : A ∈ theFactorObject P) (hA : A.IsPositive) (v : TowerHilbert P) :
 33112      0 ≤ (inner ℂ v (I.E A v)).re := by
 33113    have he : I.E A = aperiodicExpectation P A :=
 33114      the_expectation_is_unique I (aperiodicExpectationInput P) A hmem
 33115    rw [he]
 33116    have hv := (aperiodic_expectation_spec P A hmem).2.2 v
 33117    have hi := (tendsto_const_nhds (x := v)).inner (𝕜 := ℂ) hv
 33118    have hr := (Complex.continuous_re.tendsto
 33119      (inner ℂ v (aperiodicExpectation P A v))).comp hi
 33120    change Tendsto
 33121      (fun n : ℕ => (inner ℂ v
 33122        (periodAverage P ((n : ℝ) + 1) (by positivity) A v)).re)
 33123      atTop (𝓝 (inner ℂ v (aperiodicExpectation P A v)).re) at hr
 33124    exact le_of_tendsto_of_tendsto tendsto_const_nhds hr
 33125      (Filter.Eventually.of_forall fun n =>
 33126        period_average_re_inner_nonneg P ((n : ℝ) + 1) (by positivity) A hA v)
 33127  
 33128  /-- Positivity on the factor is proved from averages and adjoint preservation. -/
 33129  theorem general_expectation_isPositive (P : SiteProfile) (I : ExpectationInput P)
 33130      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 33131      (hmem : A ∈ theFactorObject P) (hA : A.IsPositive) :
 33132      (I.E A).IsPositive := by
 33133    apply ContinuousLinearMap.isPositive_def'.mpr
 33134    constructor
 33135    · change star (I.E A) = I.E A
 33136      rw [← expectation_star P I A hmem, hA.isSelfAdjoint.star_eq]
 33137    · intro v
 33138      change 0 ≤ RCLike.re (inner ℂ (I.E A v) v)
 33139      rw [inner_re_symm]
 33140      exact expectation_re_inner_nonneg P I A hmem hA v
 33141  
 33142  /-- The order-theoretic form of positivity, restricted to the actual factor. -/
 33143  theorem general_expectation_nonnegative (P : SiteProfile) (I : ExpectationInput P)
 33144      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 33145      (hmem : A ∈ theFactorObject P) (hA : 0 ≤ A) :
 33146      0 ≤ I.E A := by
 33147    apply (ContinuousLinearMap.nonneg_iff_isPositive _).mpr
 33148    exact general_expectation_isPositive P I A hmem
 33149      ((ContinuousLinearMap.nonneg_iff_isPositive A).mp hA)
 33150  
 33151  #print axioms modular_conjugation_inner
 33152  #print axioms modular_conjugation_inner_continuous
 33153  #print axioms period_average_inner
 33154  #print axioms period_average_re_inner
 33155  #print axioms period_average_re_inner_nonneg
 33156  #print axioms expectation_re_inner_nonneg
 33157  #print axioms general_expectation_isPositive
 33158  #print axioms general_expectation_nonnegative
 33159  
 33160  end
 33161  
 33162  end ChatgptAudit.Expectation047
 33163  ''',
 33164      "TGLExt/OperatorBlockRepresentation.lean":
 33165  r'''-- ---------------------------------------------------------------------
 33166  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33167  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33168  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33169  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33170  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33171  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33172  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33173  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33174  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33175  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33176  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33177  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33178  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33179  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33180  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33181  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33182  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33183  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33184  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33185  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33186  --     da area (9/10 vs 1377/1250 no 2o par).
 33187  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33188  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33189  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33190  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33191  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33192  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33193  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33194  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33195  -- ---------------------------------------------------------------------
 33196  import Mathlib.Analysis.CStarAlgebra.CompletelyPositiveMap
 33197  import Mathlib.Analysis.InnerProductSpace.PiL2
 33198  import Mathlib.Analysis.InnerProductSpace.StarOrder
 33199  
 33200  set_option autoImplicit false
 33201  set_option maxHeartbeats 1600000
 33202  
 33203  namespace ChatgptAudit.Expectation047
 33204  
 33205  open scoped ComplexOrder
 33206  
 33207  noncomputable section
 33208  
 33209  variable (H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 33210  
 33211  /-- Finite operator matrices act on the Hilbert direct sum by row times column. -/
 33212  def operatorBlockCLM (k : ℕ) (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33213      (PiLp 2 (fun _ : Fin k => H)) →L[ℂ] (PiLp 2 (fun _ : Fin k => H)) :=
 33214    (PiLp.continuousLinearEquiv 2 ℂ (fun _ : Fin k => H)).symm.toContinuousLinearMap.comp
 33215      (ContinuousLinearMap.pi (fun i =>
 33216        ∑ j, (M i j).comp (PiLp.proj 2 (fun _ : Fin k => H) j)))
 33217  
 33218  theorem operator_block_apply (k : ℕ)
 33219      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H))
 33220      (v : PiLp 2 (fun _ : Fin k => H)) (i : Fin k) :
 33221      operatorBlockCLM H k M v i = ∑ j, M i j (v j) := by
 33222    simp [operatorBlockCLM]
 33223  
 33224  /-- Recover one entry of an arbitrary operator on the finite Hilbert direct sum. -/
 33225  def operatorBlockEntry (k : ℕ)
 33226      (T : (PiLp 2 (fun _ : Fin k => H)) →L[ℂ] (PiLp 2 (fun _ : Fin k => H)))
 33227      (i j : Fin k) : H →L[ℂ] H :=
 33228    (PiLp.proj 2 (fun _ : Fin k => H) i).comp
 33229      (T.comp ((PiLp.continuousLinearEquiv 2 ℂ (fun _ : Fin k => H)).symm.toContinuousLinearMap.comp
 33230        (ContinuousLinearMap.single ℂ (fun _ : Fin k => H) j)))
 33231  
 33232  theorem operator_block_entry_apply (k : ℕ)
 33233      (T : (PiLp 2 (fun _ : Fin k => H)) →L[ℂ] (PiLp 2 (fun _ : Fin k => H)))
 33234      (i j : Fin k) (v : H) :
 33235      operatorBlockEntry H k T i j v = T (PiLp.single 2 j v) i := rfl
 33236  
 33237  theorem operator_block_entry_recover (k : ℕ)
 33238      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) (i j : Fin k) :
 33239      operatorBlockEntry H k (operatorBlockCLM H k M) i j = M i j := by
 33240    ext v
 33241    simp [operator_block_entry_apply, operator_block_apply, PiLp.single_apply, apply_ite]
 33242  
 33243  /-- No coordinate is lost, including the vacuous zero dimensional case. -/
 33244  theorem operator_block_injective (k : ℕ) :
 33245      Function.Injective (operatorBlockCLM H k) := by
 33246    intro M N h
 33247    apply CStarMatrix.ext
 33248    intro i j
 33249    have he := congrArg (fun T => operatorBlockEntry H k T i j) h
 33250    simpa only [operator_block_entry_recover] using he
 33251  
 33252  omit [InnerProductSpace ℂ H] in
 33253  theorem operator_block_sum_single (k : ℕ) (v : PiLp 2 (fun _ : Fin k => H)) :
 33254      ∑ j, PiLp.single 2 j (v j) = v := by
 33255    apply PiLp.ext
 33256    intro i
 33257    simp
 33258  
 33259  /-- Every bounded operator on a finite direct sum has a matrix of bounded entries. -/
 33260  theorem operator_block_surjective (k : ℕ) :
 33261      Function.Surjective (operatorBlockCLM H k) := by
 33262    intro T
 33263    refine ⟨CStarMatrix.ofMatrix (fun i j => operatorBlockEntry H k T i j), ?_⟩
 33264    ext v i
 33265    rw [operator_block_apply]
 33266    change (∑ j, operatorBlockEntry H k T i j (v j)) = T v i
 33267    simp only [operator_block_entry_apply]
 33268    have hs : (∑ j, T (PiLp.single 2 j (v j))) = T v := by
 33269      rw [← map_sum, operator_block_sum_single]
 33270    simpa only [map_sum, PiLp.proj_apply] using
 33271      congrArg (PiLp.proj (𝕜 := ℂ) 2 (fun _ : Fin k => H) i) hs
 33272  
 33273  theorem operator_block_add (k : ℕ)
 33274      (M N : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33275      operatorBlockCLM H k (M+N) = operatorBlockCLM H k M+operatorBlockCLM H k N := by
 33276    ext v i
 33277    simp [operator_block_apply, Finset.sum_add_distrib]
 33278  
 33279  theorem operator_block_smul (k : ℕ) (c : ℂ)
 33280      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33281      operatorBlockCLM H k (c • M) = c • operatorBlockCLM H k M := by
 33282    ext v i
 33283    simp [operator_block_apply, Finset.smul_sum]
 33284  
 33285  theorem operator_block_mul (k : ℕ)
 33286      (M N : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33287      operatorBlockCLM H k (M*N) = operatorBlockCLM H k M*operatorBlockCLM H k N := by
 33288    ext v i
 33289    simp only [mul_apply_eq_comp, operator_block_apply, CStarMatrix.mul_apply,
 33290      _root_.sum_apply, map_sum]
 33291    exact Finset.sum_comm
 33292  
 33293  variable [CompleteSpace H]
 33294  
 33295  theorem operator_block_star (k : ℕ)
 33296      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33297      operatorBlockCLM H k (star M) = star (operatorBlockCLM H k M) := by
 33298    apply ContinuousLinearMap.ext
 33299    intro v
 33300    apply ext_inner_left ℂ
 33301    intro w
 33302    rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right]
 33303    simp only [PiLp.inner_apply, operator_block_apply, CStarMatrix.star_apply,
 33304      inner_sum, sum_inner, ContinuousLinearMap.star_eq_adjoint,
 33305      ContinuousLinearMap.adjoint_inner_right]
 33306    exact Finset.sum_comm
 33307  
 33308  /-- A concrete star algebra equivalence, with an explicit entrywise inverse. -/
 33309  def operatorBlockRepresentation (k : ℕ) :
 33310      CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H) ≃⋆ₐ[ℂ]
 33311        ((PiLp 2 (fun _ : Fin k => H)) →L[ℂ] (PiLp 2 (fun _ : Fin k => H))) where
 33312    toFun := operatorBlockCLM H k
 33313    invFun := fun T => CStarMatrix.ofMatrix (fun i j => operatorBlockEntry H k T i j)
 33314    left_inv := by
 33315      intro M
 33316      apply CStarMatrix.ext
 33317      intro i j
 33318      exact operator_block_entry_recover H k M i j
 33319    right_inv := by
 33320      intro T
 33321      obtain ⟨M, rfl⟩ := operator_block_surjective H k T
 33322      congr 1
 33323      apply CStarMatrix.ext
 33324      intro i j
 33325      exact operator_block_entry_recover H k M i j
 33326    map_add' := operator_block_add H k
 33327    map_mul' := operator_block_mul H k
 33328    map_smul' := operator_block_smul H k
 33329    map_star' := operator_block_star H k
 33330  
 33331  theorem operator_block_representation_apply (k : ℕ)
 33332      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H))
 33333      (v : PiLp 2 (fun _ : Fin k => H)) (i : Fin k) :
 33334      operatorBlockRepresentation H k M v i = ∑ j, M i j (v j) :=
 33335    operator_block_apply H k M v i
 33336  
 33337  theorem operator_block_nonneg_representation_iff (k : ℕ)
 33338      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33339      0 ≤ operatorBlockRepresentation H k M ↔ 0 ≤ M := by
 33340    constructor
 33341    · intro h
 33342      have hs := map_nonneg (operatorBlockRepresentation H k).symm h
 33343      simpa only [StarAlgEquiv.symm_apply_apply] using hs
 33344    · exact map_nonneg (operatorBlockRepresentation H k)
 33345  
 33346  /-- The represented quadratic form is exactly the finite block quadratic form. -/
 33347  theorem operator_block_inner (k : ℕ)
 33348      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H))
 33349      (v : PiLp 2 (fun _ : Fin k => H)) :
 33350      inner ℂ v (operatorBlockRepresentation H k M v) =
 33351        ∑ i, ∑ j, inner ℂ (v i) (M i j (v j)) := by
 33352    simp only [PiLp.inner_apply, operator_block_representation_apply, inner_sum]
 33353  
 33354  /-- C-star positivity is equivalent to entrywise Hermiticity and all Hilbert block tests. -/
 33355  theorem operator_block_nonneg_iff (k : ℕ)
 33356      (M : CStarMatrix (Fin k) (Fin k) (H →L[ℂ] H)) :
 33357      0 ≤ M ↔
 33358        (∀ i j, star (M i j) = M j i) ∧
 33359        ∀ v : Fin k → H, 0 ≤ (∑ i, ∑ j, inner ℂ (v i) (M i j (v j))).re := by
 33360    constructor
 33361    · intro hM
 33362      have hT : (operatorBlockRepresentation H k M).IsPositive :=
 33363        (ContinuousLinearMap.nonneg_iff_isPositive _).mp
 33364          ((operator_block_nonneg_representation_iff H k M).mpr hM)
 33365      refine ⟨?_, ?_⟩
 33366      · intro i j
 33367        exact CStarMatrix.star_apply_of_isSelfAdjoint hM.isSelfAdjoint
 33368      · intro v
 33369        change 0 ≤ RCLike.re (∑ i, ∑ j, inner ℂ (v i) (M i j (v j)))
 33370        have hv := hT.re_inner_nonneg_right (WithLp.toLp 2 v)
 33371        simpa only [operator_block_inner, PiLp.toLp_apply] using hv
 33372    · rintro ⟨hstar, hq⟩
 33373      have hM : IsSelfAdjoint M := by
 33374        change star M = M
 33375        apply CStarMatrix.ext
 33376        intro i j
 33377        exact hstar j i
 33378      apply (operator_block_nonneg_representation_iff H k M).mp
 33379      apply (ContinuousLinearMap.nonneg_iff_isPositive _).mpr
 33380      apply ContinuousLinearMap.isPositive_def'.mpr
 33381      refine ⟨hM.map (operatorBlockRepresentation H k), ?_⟩
 33382      intro v
 33383      change 0 ≤ (inner ℂ (operatorBlockRepresentation H k M v) v).re
 33384      change 0 ≤ RCLike.re (inner ℂ (operatorBlockRepresentation H k M v) v)
 33385      rw [inner_re_symm, operator_block_inner]
 33386      exact hq (fun i => v i)
 33387  
 33388  #print axioms operatorBlockCLM
 33389  #print axioms operator_block_apply
 33390  #print axioms operatorBlockEntry
 33391  #print axioms operator_block_entry_apply
 33392  #print axioms operator_block_entry_recover
 33393  #print axioms operator_block_injective
 33394  #print axioms operator_block_sum_single
 33395  #print axioms operator_block_surjective
 33396  #print axioms operator_block_add
 33397  #print axioms operator_block_smul
 33398  #print axioms operator_block_mul
 33399  #print axioms operator_block_star
 33400  #print axioms operatorBlockRepresentation
 33401  #print axioms operator_block_representation_apply
 33402  #print axioms operator_block_nonneg_representation_iff
 33403  #print axioms operator_block_inner
 33404  #print axioms operator_block_nonneg_iff
 33405  
 33406  end
 33407  
 33408  end ChatgptAudit.Expectation047
 33409  ''',
 33410      "TGLExt/ExpectationBlockPositive.lean":
 33411  r'''-- ---------------------------------------------------------------------
 33412  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33413  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33414  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33415  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33416  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33417  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33418  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33419  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33420  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33421  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33422  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33423  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33424  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33425  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33426  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33427  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33428  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33429  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33430  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33431  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33432  --     da area (9/10 vs 1377/1250 no 2o par).
 33433  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33434  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33435  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33436  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33437  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33438  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33439  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33440  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33441  -- ---------------------------------------------------------------------
 33442  import TGLExt.GeneralExpectationPositive
 33443  
 33444  set_option autoImplicit false
 33445  set_option maxHeartbeats 1600000
 33446  
 33447  namespace ChatgptAudit.Expectation047
 33448  
 33449  open TGLExt Filter MeasureTheory
 33450  open ChatgptAudit.Aperiodic046
 33451  open scoped Topology ComplexOrder
 33452  
 33453  noncomputable section
 33454  
 33455  /-- The quadratic form of a finite operator block on arbitrary Hilbert vectors. -/
 33456  def blockQuadratic (P : SiteProfile) (k : ℕ)
 33457      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33458      (v : Fin k → TowerHilbert P) : ℂ :=
 33459    ∑ i, ∑ j, inner ℂ (v i) (A i j (v j))
 33460  
 33461  /-- Full block positivity; this is not entrywise positivity. -/
 33462  def BlockPositive (P : SiteProfile) (k : ℕ)
 33463      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P)) : Prop :=
 33464    (∀ i j, star (A i j) = A j i) ∧ ∀ v, 0 ≤ (blockQuadratic P k A v).re
 33465  
 33466  theorem block_modular_quadratic (P : SiteProfile) (k : ℕ)
 33467      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33468      (t : ℝ) (v : Fin k → TowerHilbert P) :
 33469      blockQuadratic P k (fun i j => modularConjugation P t (A i j)) v =
 33470        blockQuadratic P k A (fun i => modularFlow P (-t) (v i)) := by
 33471    simp only [blockQuadratic, modular_conjugation_inner]
 33472  
 33473  /-- Finite sums and continuous real vector functionals commute with the actual averages. -/
 33474  theorem block_period_average_quadratic (P : SiteProfile) (k : ℕ)
 33475      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33476      (T : ℝ) (hT : 0 < T) (v : Fin k → TowerHilbert P) :
 33477      (blockQuadratic P k (fun i j => periodAverage P T hT (A i j)) v).re =
 33478        T⁻¹ * (∫ t in (0 : ℝ)..T,
 33479          (blockQuadratic P k A (fun i => modularFlow P (-t) (v i))).re) := by
 33480    have hi (i j : Fin k) :
 33481        IntervalIntegrable
 33482          (fun t : ℝ => (inner ℂ (v i) (modularConjugation P t (A i j) (v j))).re)
 33483          volume 0 T :=
 33484      (Complex.continuous_re.comp
 33485        (modular_conjugation_inner_continuous P (A i j) (v i) (v j))).intervalIntegrable 0 T
 33486    have hsum (i : Fin k) :
 33487        IntervalIntegrable
 33488          (fun t : ℝ => ∑ j, (inner ℂ (v i)
 33489            (modularConjugation P t (A i j) (v j))).re) volume 0 T := by
 33490      apply Continuous.intervalIntegrable
 33491      exact continuous_finsetSum Finset.univ (fun j _ =>
 33492        Complex.continuous_re.comp
 33493          (modular_conjugation_inner_continuous P (A i j) (v i) (v j)))
 33494    simp_rw [← block_modular_quadratic P k A, blockQuadratic, Complex.re_sum,
 33495      period_average_re_inner]
 33496    rw [intervalIntegral.integral_finsetSum (fun i _ => hsum i)]
 33497    simp_rw [intervalIntegral.integral_finsetSum (fun j _ => hi _ j),
 33498      Finset.mul_sum]
 33499  
 33500  theorem block_period_average_nonnegative (P : SiteProfile) (k : ℕ)
 33501      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33502      (hA : BlockPositive P k A) (T : ℝ) (hT : 0 < T)
 33503      (v : Fin k → TowerHilbert P) :
 33504      0 ≤ (blockQuadratic P k (fun i j => periodAverage P T hT (A i j)) v).re := by
 33505    rw [block_period_average_quadratic P k A T hT v]
 33506    exact mul_nonneg (inv_nonneg.mpr hT.le)
 33507      (intervalIntegral.integral_nonneg_of_forall hT.le (fun t => hA.2 _))
 33508  
 33509  /-- The block form converges because every entry converges strongly and the sums are finite. -/
 33510  theorem block_average_quadratic_tendsto (P : SiteProfile) (I : ExpectationInput P)
 33511      (k : ℕ)
 33512      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33513      (hmem : ∀ i j, A i j ∈ theFactorObject P) (v : Fin k → TowerHilbert P) :
 33514      Tendsto
 33515        (fun n : ℕ => (blockQuadratic P k
 33516          (fun i j => periodAverage P ((n : ℝ) + 1) (by positivity) (A i j)) v).re)
 33517        atTop (𝓝 (blockQuadratic P k (fun i j => I.E (A i j)) v).re) := by
 33518    have he (i j : Fin k) : I.E (A i j) = aperiodicExpectation P (A i j) :=
 33519      the_expectation_is_unique I (aperiodicExpectationInput P) (A i j) (hmem i j)
 33520    have hentry (i j : Fin k) :
 33521        Tendsto (fun n : ℕ =>
 33522          inner ℂ (v i) (periodAverage P ((n : ℝ) + 1) (by positivity) (A i j) (v j)))
 33523          atTop (𝓝 (inner ℂ (v i) (I.E (A i j) (v j)))) := by
 33524      rw [he i j]
 33525      exact (tendsto_const_nhds (x := v i)).inner (𝕜 := ℂ)
 33526        ((aperiodic_expectation_spec P (A i j) (hmem i j)).2.2 (v j))
 33527    have hs := tendsto_finsetSum Finset.univ
 33528      (fun i _ => tendsto_finsetSum Finset.univ (fun j _ => hentry i j))
 33529    exact (Complex.continuous_re.tendsto _).comp hs
 33530  
 33531  /-- Every finite amplification preserves the full Hilbert block form. -/
 33532  theorem general_expectation_block_positive (P : SiteProfile) (I : ExpectationInput P)
 33533      (k : ℕ)
 33534      (A : Matrix (Fin k) (Fin k) (TowerHilbert P →L[ℂ] TowerHilbert P))
 33535      (hmem : ∀ i j, A i j ∈ theFactorObject P) (hA : BlockPositive P k A) :
 33536      BlockPositive P k (fun i j => I.E (A i j)) := by
 33537    constructor
 33538    · intro i j
 33539      rw [← expectation_star P I (A i j) (hmem i j), hA.1 i j]
 33540    · intro v
 33541      exact le_of_tendsto_of_tendsto tendsto_const_nhds
 33542        (block_average_quadratic_tendsto P I k A hmem v)
 33543        (Filter.Eventually.of_forall fun n =>
 33544          block_period_average_nonnegative P k A hA ((n : ℝ) + 1) (by positivity) v)
 33545  
 33546  /-- Gram blocks are nonvacuous examples of the full condition. -/
 33547  theorem gram_block_quadratic (P : SiteProfile) (k : ℕ)
 33548      (B : Fin k → TowerHilbert P →L[ℂ] TowerHilbert P)
 33549      (v : Fin k → TowerHilbert P) :
 33550      blockQuadratic P k (fun i j => star (B i) * B j) v =
 33551        inner ℂ (∑ i, B i (v i)) (∑ j, B j (v j)) := by
 33552    simp only [blockQuadratic, mul_apply_eq_comp,
 33553      ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right,
 33554      sum_inner, inner_sum]
 33555    exact Finset.sum_comm
 33556  
 33557  theorem gram_block_positive (P : SiteProfile) (k : ℕ)
 33558      (B : Fin k → TowerHilbert P →L[ℂ] TowerHilbert P) :
 33559      BlockPositive P k (fun i j => star (B i) * B j) := by
 33560    constructor
 33561    · intro i j
 33562      simp only [star_mul, star_star]
 33563    · intro v
 33564      rw [gram_block_quadratic]
 33565      exact inner_self_nonneg (𝕜 := ℂ) (x := ∑ i, B i (v i))
 33566  
 33567  #print axioms blockQuadratic
 33568  #print axioms BlockPositive
 33569  #print axioms block_modular_quadratic
 33570  #print axioms block_period_average_quadratic
 33571  #print axioms block_period_average_nonnegative
 33572  #print axioms block_average_quadratic_tendsto
 33573  #print axioms general_expectation_block_positive
 33574  #print axioms gram_block_quadratic
 33575  #print axioms gram_block_positive
 33576  
 33577  end
 33578  
 33579  end ChatgptAudit.Expectation047
 33580  ''',
 33581      "TGLExt/GeneralExpectationCP.lean":
 33582  r'''-- ---------------------------------------------------------------------
 33583  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33584  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33585  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33586  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33587  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33588  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33589  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33590  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33591  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33592  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33593  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33594  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33595  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33596  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33597  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33598  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33599  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33600  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33601  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33602  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33603  --     da area (9/10 vs 1377/1250 no 2o par).
 33604  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33605  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33606  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33607  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33608  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33609  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33610  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33611  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33612  -- ---------------------------------------------------------------------
 33613  import TGLExt.ExpectationBlockPositive
 33614  import TGLExt.OperatorBlockRepresentation
 33615  import TGLExt.SummableLikelihoodGenerator
 33616  import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Range
 33617  import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic
 33618  
 33619  set_option autoImplicit false
 33620  set_option maxHeartbeats 1600000
 33621  
 33622  namespace ChatgptAudit.Expectation047
 33623  
 33624  open TGLExt
 33625  open scoped ComplexOrder
 33626  
 33627  noncomputable section
 33628  
 33629  /-- Norm closure supplies the actual C-star structure on the factor subtype. -/
 33630  instance factor_subalgebra_closed (P : SiteProfile) :
 33631      IsClosed ((theFactorObject P).toStarSubalgebra :
 33632        Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 33633    ChatgptAudit.Cocycle030.factor_norm_closed P
 33634  
 33635  /-- The ambient positive square root remains in the norm-closed factor. -/
 33636  theorem factor_positive_sqrt_mem (P : SiteProfile)
 33637      (A : (theFactorObject P).toStarSubalgebra) (hA : 0 ≤ A) :
 33638      CFC.sqrt (A : TowerHilbert P →L[ℂ] TowerHilbert P) ∈
 33639        (theFactorObject P).toStarSubalgebra := by
 33640    have hAop : 0 ≤ (A : TowerHilbert P →L[ℂ] TowerHilbert P) := hA
 33641    rw [CFC.sqrt_eq_real_sqrt _ hAop]
 33642    exact cfcₙ_mem (𝕜' := ℂ) Real.sqrt A.property
 33643  
 33644  /-- The inherited operator order is exactly the star-square order on the factor. -/
 33645  theorem factor_nonnegative_iff_star_square (P : SiteProfile)
 33646      (A : (theFactorObject P).toStarSubalgebra) :
 33647      0 ≤ A ↔ ∃ B : (theFactorObject P).toStarSubalgebra, A = star B * B := by
 33648    constructor
 33649    · intro hA
 33650      have hAop : 0 ≤ (A : TowerHilbert P →L[ℂ] TowerHilbert P) := hA
 33651      let B : (theFactorObject P).toStarSubalgebra :=
 33652        ⟨CFC.sqrt (A : TowerHilbert P →L[ℂ] TowerHilbert P),
 33653          factor_positive_sqrt_mem P A hA⟩
 33654      refine ⟨B, Subtype.ext ?_⟩
 33655      change (A : TowerHilbert P →L[ℂ] TowerHilbert P) =
 33656        star (CFC.sqrt (A : TowerHilbert P →L[ℂ] TowerHilbert P)) *
 33657          CFC.sqrt (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 33658      rw [(CFC.sqrt_nonneg (A : TowerHilbert P →L[ℂ] TowerHilbert P)).isSelfAdjoint.star_eq,
 33659        CFC.sqrt_mul_sqrt_self _ hAop]
 33660    · rintro ⟨B, rfl⟩
 33661      change 0 ≤ star (B : TowerHilbert P →L[ℂ] TowerHilbert P) *
 33662        (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33663      exact star_mul_self_nonneg _
 33664  
 33665  /-- This instance keeps the subtype order inherited from bounded operators. -/
 33666  instance factor_subalgebra_star_ordered (P : SiteProfile) :
 33667      StarOrderedRing (theFactorObject P).toStarSubalgebra :=
 33668    StarOrderedRing.of_nonneg_iff'
 33669      (fun {x y} h z => by
 33670        change (z : TowerHilbert P →L[ℂ] TowerHilbert P) +
 33671            (x : TowerHilbert P →L[ℂ] TowerHilbert P) ≤
 33672          (z : TowerHilbert P →L[ℂ] TowerHilbert P) +
 33673            (y : TowerHilbert P →L[ℂ] TowerHilbert P)
 33674        have hxy : (x : TowerHilbert P →L[ℂ] TowerHilbert P) ≤
 33675            (y : TowerHilbert P →L[ℂ] TowerHilbert P) := h
 33676        simpa only [add_comm] using
 33677          add_le_add_left hxy (z : TowerHilbert P →L[ℂ] TowerHilbert P))
 33678      (factor_nonnegative_iff_star_square P)
 33679  
 33680  /-- Genuine C-star matrix positivity follows from the represented block form. -/
 33681  theorem expectation_cstarMatrix_nonnegative (P : SiteProfile) (I : ExpectationInput P)
 33682      (k : ℕ)
 33683      (M : CStarMatrix (Fin k) (Fin k) (theFactorObject P).toStarSubalgebra)
 33684      (hM : 0 ≤ M) :
 33685      0 ≤ M.map (expectationLinearMap P I) := by
 33686    have hinc :
 33687        0 ≤ M.map (theFactorObject P).toStarSubalgebra.subtype :=
 33688      CompletelyPositiveMapClass.map_cstarMatrix_nonneg'
 33689        (theFactorObject P).toStarSubalgebra.subtype k M hM
 33690    have hblock :
 33691        BlockPositive P k
 33692          (fun i j => (M i j : TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 33693      (operator_block_nonneg_iff (TowerHilbert P) k _).mp hinc
 33694    apply (operator_block_nonneg_iff (TowerHilbert P) k _).mpr
 33695    exact general_expectation_block_positive P I k
 33696      (fun i j => (M i j : TowerHilbert P →L[ℂ] TowerHilbert P))
 33697      (fun i j => (M i j).property) hblock
 33698  
 33699  /-- The constructed expectation, restricted to its actual algebra, as a genuine CP map. -/
 33700  def generalExpectationCompletelyPositiveMap (P : SiteProfile) (I : ExpectationInput P) :
 33701      CompletelyPositiveMap (theFactorObject P).toStarSubalgebra
 33702        (TowerHilbert P →L[ℂ] TowerHilbert P) where
 33703    toLinearMap := expectationLinearMap P I
 33704    map_cstarMatrix_nonneg' := expectation_cstarMatrix_nonnegative P I
 33705  
 33706  theorem general_expectation_cp_apply (P : SiteProfile) (I : ExpectationInput P)
 33707      (A : (theFactorObject P).toStarSubalgebra) :
 33708      generalExpectationCompletelyPositiveMap P I A = I.E A := rfl
 33709  
 33710  theorem general_expectation_cp_toLinearMap (P : SiteProfile) (I : ExpectationInput P) :
 33711      (generalExpectationCompletelyPositiveMap P I).toLinearMap =
 33712        expectationLinearMap P I := rfl
 33713  
 33714  #print axioms factor_subalgebra_closed
 33715  #print axioms factor_positive_sqrt_mem
 33716  #print axioms factor_nonnegative_iff_star_square
 33717  #print axioms factor_subalgebra_star_ordered
 33718  #print axioms expectation_cstarMatrix_nonnegative
 33719  #print axioms generalExpectationCompletelyPositiveMap
 33720  #print axioms general_expectation_cp_apply
 33721  #print axioms general_expectation_cp_toLinearMap
 33722  
 33723  end
 33724  
 33725  end ChatgptAudit.Expectation047
 33726  ''',
 33727      "TGLExt/ExpectationContinuity.lean":
 33728  r'''-- ---------------------------------------------------------------------
 33729  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33730  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33731  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33732  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33733  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33734  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33735  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33736  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33737  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33738  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33739  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33740  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33741  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33742  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33743  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33744  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33745  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33746  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33747  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33748  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33749  --     da area (9/10 vs 1377/1250 no 2o par).
 33750  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33751  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33752  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33753  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33754  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33755  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33756  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33757  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33758  -- ---------------------------------------------------------------------
 33759  import TGLExt.ExpectationAlgebra
 33760  import TGLExt.AperiodicVectorAverage
 33761  
 33762  set_option autoImplicit false
 33763  set_option maxHeartbeats 1600000
 33764  
 33765  namespace ChatgptAudit.Expectation047
 33766  
 33767  open TGLExt Filter ChatgptAudit.Aperiodic046
 33768  open scoped Topology
 33769  
 33770  noncomputable section
 33771  
 33772  /-- The constructed averages yield the GNS norm bound; uniqueness transfers it to every contract. -/
 33773  theorem expectation_gns_norm_le (P : SiteProfile) (I : ExpectationInput P)
 33774      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 33775      ‖I.E A (hOmega P)‖ ≤ ‖A (hOmega P)‖ := by
 33776    have hl := (aperiodic_expectation_spec P A hA).2.2 (hOmega P)
 33777    have hb (n : ℕ) :
 33778        ‖periodAverage P ((n : ℝ) + 1) (by positivity) A (hOmega P)‖ ≤
 33779          ‖A (hOmega P)‖ := by
 33780      rw [period_average_omega_eq_vector_average]
 33781      change ‖modularAverageVector P ((n : ℝ) + 1) (A (hOmega P))‖ ≤ _
 33782      exact modular_average_vector_bound P ((n : ℝ) + 1) (by positivity) _
 33783    have h := le_of_tendsto hl.norm (Filter.Eventually.of_forall hb)
 33784    have he := the_expectation_is_unique I (aperiodicExpectationInput P) A hA
 33785    change I.E A = aperiodicExpectation P A at he
 33786    rw [he]
 33787    exact h
 33788  
 33789  /-- The GNS metric contracts on pairs of factor elements. -/
 33790  theorem expectation_gns_dist_le (P : SiteProfile) (I : ExpectationInput P)
 33791      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33792      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 33793      dist (I.E A (hOmega P)) (I.E B (hOmega P)) ≤
 33794        dist (A (hOmega P)) (B (hOmega P)) := by
 33795    have h := expectation_gns_norm_le P I (A - B) ((theFactorObject P).sub_mem hA hB)
 33796    rw [expectation_sub P I A B hA hB] at h
 33797    simpa only [dist_eq_norm, _root_.sub_apply] using h
 33798  
 33799  /-- Convergence in the GNS metric is preserved for an arbitrary index filter. -/
 33800  theorem expectation_omega_tendsto (P : SiteProfile) (I : ExpectationInput P)
 33801      {ι : Type*} (l : Filter ι)
 33802      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 33803      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33804      (hA : ∀ i, A i ∈ theFactorObject P) (hB : B ∈ theFactorObject P)
 33805      (hlim : Tendsto (fun i => A i (hOmega P)) l (𝓝 (B (hOmega P)))) :
 33806      Tendsto (fun i => I.E (A i) (hOmega P)) l (𝓝 (I.E B (hOmega P))) := by
 33807    rw [Metric.tendsto_nhds] at hlim ⊢
 33808    intro ε hε
 33809    filter_upwards [hlim ε hε] with i hi
 33810    exact lt_of_le_of_lt (expectation_gns_dist_le P I (A i) B (hA i) hB) hi
 33811  
 33812  /-- Uniformly bounded operators converging on the dense local space converge on every vector. -/
 33813  theorem bounded_local_tendsto (P : SiteProfile) {ι : Type*} (l : Filter ι)
 33814      (C : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 33815      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33816      (bound : ℝ) (hbound : 0 ≤ bound) (hnorm : ∀ i, ‖C i‖ ≤ bound)
 33817      (hlocal : ∀ w : TowerPre P,
 33818        Tendsto (fun i => C i (w : TowerHilbert P)) l (𝓝 (B (w : TowerHilbert P))))
 33819      (v : TowerHilbert P) :
 33820      Tendsto (fun i => C i v) l (𝓝 (B v)) := by
 33821    rw [Metric.tendsto_nhds]
 33822    intro ε hε
 33823    have hden : 0 < 4 * (bound + ‖B‖ + 1) := by positivity
 33824    obtain ⟨w, hw⟩ := (towerPre_denseRange (P := P)).exists_dist_lt v (div_pos hε hden)
 33825    have hshort : bound * dist v (w : TowerHilbert P) < ε / 4 := by
 33826      have hm := (lt_div_iff₀ hden).mp hw
 33827      nlinarith [norm_nonneg B, (dist_nonneg : 0 ≤ dist v (w : TowerHilbert P))]
 33828    have hBshort : ‖B‖ * dist v (w : TowerHilbert P) < ε / 4 := by
 33829      have hm := (lt_div_iff₀ hden).mp hw
 33830      nlinarith [(dist_nonneg : 0 ≤ dist v (w : TowerHilbert P))]
 33831    have hmid := Metric.tendsto_nhds.mp (hlocal w) (ε / 2) (by positivity)
 33832    filter_upwards [hmid] with i hi
 33833    have hleft : dist (C i v) (C i (w : TowerHilbert P)) < ε / 4 :=
 33834      lt_of_le_of_lt ((C i).dist_le_opNorm v (w : TowerHilbert P) |>.trans
 33835        (mul_le_mul_of_nonneg_right (hnorm i)
 33836          (dist_nonneg : 0 ≤ dist v (w : TowerHilbert P)))) hshort
 33837    have hright : dist (B (w : TowerHilbert P)) (B v) < ε / 4 := by
 33838      rw [dist_comm]
 33839      exact lt_of_le_of_lt (B.dist_le_opNorm v (w : TowerHilbert P)) hBshort
 33840    have ht := dist_triangle (C i v) (C i (w : TowerHilbert P)) (B v)
 33841    have ht' := dist_triangle (C i (w : TowerHilbert P)) (B (w : TowerHilbert P)) (B v)
 33842    linarith
 33843  
 33844  /-- The right local orbit turns bounded convergence on Ω into strong convergence for any filter. -/
 33845  theorem bounded_omega_tendsto (P : SiteProfile) {ι : Type*} (l : Filter ι)
 33846      (C : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 33847      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33848      (bound : ℝ) (hbound : 0 ≤ bound)
 33849      (hmem : ∀ i, C i ∈ theFactorObject P) (hB : B ∈ theFactorObject P)
 33850      (hnorm : ∀ i, ‖C i‖ ≤ bound)
 33851      (hlim : Tendsto (fun i => C i (hOmega P)) l (𝓝 (B (hOmega P)))) :
 33852      ∀ v, Tendsto (fun i => C i v) l (𝓝 (B v)) := by
 33853    apply bounded_local_tendsto P l C B bound hbound hnorm
 33854    intro w
 33855    obtain ⟨N, a, rfl⟩ := exists_tof w
 33856    rw [← rTowerPi_omega (P := P) N a]
 33857    have hc (i : ι) : C i (rTowerPi P a (hOmega P)) =
 33858        rTowerPi P a (C i (hOmega P)) := by
 33859      simpa only [mul_apply_eq_comp] using
 33860        congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P))
 33861          (factor_comm_rTowerPi (hmem i) a)
 33862    have hb : B (rTowerPi P a (hOmega P)) = rTowerPi P a (B (hOmega P)) := by
 33863      simpa only [mul_apply_eq_comp] using
 33864        congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P))
 33865          (factor_comm_rTowerPi hB a)
 33866    rw [hb]
 33867    exact (((rTowerPi P a).continuous.tendsto (B (hOmega P))).comp hlim).congr'
 33868      (Filter.Eventually.of_forall (fun i => (hc i).symm))
 33869  
 33870  /-- Every expectation contract preserves bounded strong convergence, with arbitrary net indices. -/
 33871  theorem expectation_strong_tendsto_of_omega (P : SiteProfile) (I : ExpectationInput P)
 33872      {ι : Type*} (l : Filter ι)
 33873      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 33874      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 33875      (hA : ∀ i, A i ∈ theFactorObject P) (hB : B ∈ theFactorObject P)
 33876      (bound : ℝ) (hbound : 0 ≤ bound) (hnorm : ∀ i, ‖A i‖ ≤ bound)
 33877      (hlim : Tendsto (fun i => A i (hOmega P)) l (𝓝 (B (hOmega P)))) :
 33878      ∀ v, Tendsto (fun i => I.E (A i) v) l (𝓝 (I.E B v)) := by
 33879    apply bounded_omega_tendsto P l (fun i => I.E (A i)) (I.E B) bound hbound
 33880      (fun i => (I.into (A i) (hA i)).1) (I.into B hB).1
 33881    · intro i
 33882      exact (expectation_norm_le P I (A i) (hA i)).trans (hnorm i)
 33883    · exact expectation_omega_tendsto P I l A B hA hB hlim
 33884  
 33885  #print axioms expectation_gns_norm_le
 33886  #print axioms expectation_gns_dist_le
 33887  #print axioms expectation_omega_tendsto
 33888  #print axioms bounded_local_tendsto
 33889  #print axioms bounded_omega_tendsto
 33890  #print axioms expectation_strong_tendsto_of_omega
 33891  
 33892  end
 33893  
 33894  end ChatgptAudit.Expectation047
 33895  ''',
 33896      "TGLExt/MonotoneOperatorLimit.lean":
 33897  r'''-- ---------------------------------------------------------------------
 33898  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33899  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33900  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33901  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33902  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33903  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33904  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33905  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33906  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33907  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33908  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33909  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33910  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33911  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33912  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33913  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33914  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33915  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33916  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33917  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33918  --     da area (9/10 vs 1377/1250 no 2o par).
 33919  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33920  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33921  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33922  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33923  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33924  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33925  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33926  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33927  -- ---------------------------------------------------------------------
 33928  import Mathlib.Analysis.InnerProductSpace.StarOrder
 33929  import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Order
 33930  import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic
 33931  import Mathlib.Analysis.Normed.Operator.Completeness
 33932  import Mathlib.Topology.Order.MonotoneConvergence
 33933  import Mathlib.Topology.MetricSpace.Cauchy
 33934  import Mathlib.Tactic.Positivity
 33935  import Mathlib.Tactic.Linarith
 33936  import Mathlib.Tactic.Ring
 33937  
 33938  set_option autoImplicit false
 33939  set_option maxHeartbeats 1600000
 33940  
 33941  namespace ChatgptAudit.Expectation047
 33942  
 33943  open Filter Set
 33944  open scoped Topology ComplexOrder
 33945  
 33946  noncomputable section
 33947  
 33948  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 33949  
 33950  /-- The scalar quadratic reading of a bounded operator. -/
 33951  def operatorQuadratic (A : H →L[ℂ] H) (v : H) : ℝ :=
 33952    RCLike.re (inner ℂ v (A v))
 33953  
 33954  /-- A positive operator satisfies the quadratic order estimate. -/
 33955  theorem positive_square_le_norm_smul (D : H →L[ℂ] H) (hD : 0 ≤ D) :
 33956      D * D ≤ ‖D‖ • D := by
 33957    let S := CFC.sqrt D
 33958    have hS : S * S = D := CFC.sqrt_mul_sqrt_self D hD
 33959    have hSstar : star S = S := (IsSelfAdjoint.of_nonneg (CFC.sqrt_nonneg D)).star_eq
 33960    have hc := CStarAlgebra.star_left_conjugate_le_norm_smul
 33961      (a := S) (b := D) (IsSelfAdjoint.of_nonneg hD)
 33962    rw [hSstar, hS] at hc
 33963    have he : S * D * S = D * D := by
 33964      rw [← hS]
 33965      simp only [mul_assoc]
 33966    rwa [he] at hc
 33967  
 33968  /-- The estimate that converts scalar monotone convergence to strong Cauchy convergence. -/
 33969  theorem positive_apply_norm_sq_le (D : H →L[ℂ] H) (hD : 0 ≤ D) (v : H) :
 33970      ‖D v‖ ^ 2 ≤ ‖D‖ * operatorQuadratic D v := by
 33971    have hp := (ContinuousLinearMap.nonneg_iff_isPositive D).mp hD
 33972    have hi := ((ContinuousLinearMap.le_def (D * D) (‖D‖ • D)).mp
 33973      (positive_square_le_norm_smul D hD)).re_inner_nonneg_right v
 33974    have he : RCLike.re (inner ℂ v ((D * D) v)) = ‖D v‖ ^ 2 := by
 33975      change RCLike.re (inner ℂ v (D (D v))) = _
 33976      rw [← hp.inner_left_eq_inner_right v (D v), inner_self_eq_norm_sq]
 33977    simp only [_root_.sub_apply, inner_sub_right, map_sub,
 33978      _root_.smul_apply] at hi
 33979    rw [RCLike.real_smul_eq_coe_smul (K := ℂ), inner_smul_right, RCLike.re_ofReal_mul] at hi
 33980    rw [he] at hi
 33981    change 0 ≤ ‖D‖ * operatorQuadratic D v - ‖D v‖ ^ 2 at hi
 33982    linarith
 33983  
 33984  /-- Ordered positive increments have their norms controlled by their quadratic readings. -/
 33985  theorem positive_increment_norm_sq_le (A B : H →L[ℂ] H)
 33986      (hA : 0 ≤ A) (hAB : A ≤ B) (C : ℝ) (hB : ‖B‖ ≤ C) (v : H) :
 33987      ‖(B - A) v‖ ^ 2 ≤ C * (operatorQuadratic B v - operatorQuadratic A v) := by
 33988    have hd : 0 ≤ B - A := sub_nonneg.mpr hAB
 33989    have hn : ‖B - A‖ ≤ C :=
 33990      (CStarAlgebra.norm_le_norm_of_nonneg_of_le hd (sub_le_self B hA)).trans hB
 33991    have hq := ((ContinuousLinearMap.nonneg_iff_isPositive (B - A)).mp hd).re_inner_nonneg_right v
 33992    calc
 33993      ‖(B - A) v‖ ^ 2 ≤ ‖B - A‖ * operatorQuadratic (B - A) v :=
 33994        positive_apply_norm_sq_le (B - A) hd v
 33995      _ ≤ C * operatorQuadratic (B - A) v := mul_le_mul_of_nonneg_right hn hq
 33996      _ = C * (operatorQuadratic B v - operatorQuadratic A v) := by
 33997        simp only [operatorQuadratic, _root_.sub_apply, inner_sub_right, map_sub]
 33998  
 33999  omit [CompleteSpace H] in
 34000  /-- Positivity survives pointwise strong limits along any nontrivial filter. -/
 34001  theorem positive_of_strong_limit {ι : Type*} {l : Filter ι} [l.NeBot]
 34002      (A : ι → H →L[ℂ] H) (B : H →L[ℂ] H)
 34003      (hpos : ∀ᶠ i in l, 0 ≤ A i)
 34004      (hlim : ∀ v, Tendsto (fun i => A i v) l (𝓝 (B v))) : 0 ≤ B := by
 34005    rw [ContinuousLinearMap.nonneg_iff_isPositive, ContinuousLinearMap.isPositive_def]
 34006    constructor
 34007    · intro v w
 34008      have hl : Tendsto (fun i => inner ℂ (A i v) w) l (𝓝 (inner ℂ (B v) w)) :=
 34009        (hlim v).inner tendsto_const_nhds
 34010      have hr : Tendsto (fun i => inner ℂ v (A i w)) l (𝓝 (inner ℂ v (B w))) :=
 34011        tendsto_const_nhds.inner (hlim w)
 34012      apply tendsto_nhds_unique hl
 34013      apply hr.congr'
 34014      filter_upwards [hpos] with i hi
 34015      exact (((ContinuousLinearMap.nonneg_iff_isPositive (A i)).mp hi).inner_left_eq_inner_right v w).symm
 34016    · intro v
 34017      have hi : Tendsto (fun i => inner ℂ (A i v) v) l (𝓝 (inner ℂ (B v) v)) :=
 34018        (hlim v).inner tendsto_const_nhds
 34019      have hr := (RCLike.continuous_re.tendsto (inner ℂ (B v) v)).comp hi
 34020      exact le_of_tendsto_of_tendsto tendsto_const_nhds hr (hpos.mono fun i hi =>
 34021        ((ContinuousLinearMap.nonneg_iff_isPositive (A i)).mp hi).re_inner_nonneg_left v)
 34022  
 34023  variable {ι : Type*} [Preorder ι] [IsDirectedOrder ι] [Nonempty ι]
 34024  
 34025  omit [CompleteSpace H] [IsDirectedOrder ι] [Nonempty ι] in
 34026  /-- The scalar readings form bounded monotone nets. -/
 34027  theorem monotone_quadratic_limit (A : ι → H →L[ℂ] H)
 34028      (hmono : Monotone A) (C : ℝ) (hbound : ∀ i, ‖A i‖ ≤ C) (v : H) :
 34029      Tendsto (fun i => operatorQuadratic (A i) v) atTop
 34030        (𝓝 (⨆ i, operatorQuadratic (A i) v)) := by
 34031    have hm : Monotone (fun i => operatorQuadratic (A i) v) := by
 34032      intro i j hij
 34033      have h := ((ContinuousLinearMap.le_def (A i) (A j)).mp (hmono hij)).re_inner_nonneg_right v
 34034      simpa only [operatorQuadratic, _root_.sub_apply, inner_sub_right,
 34035        map_sub, sub_nonneg] using h
 34036    have hb : BddAbove (Set.range (fun i => operatorQuadratic (A i) v)) := by
 34037      refine ⟨C * ‖v‖ ^ 2, ?_⟩
 34038      rintro _ ⟨i, rfl⟩
 34039      calc
 34040        operatorQuadratic (A i) v ≤ ‖inner ℂ v (A i v)‖ := RCLike.re_le_norm _
 34041        _ ≤ ‖v‖ * ‖A i v‖ := norm_inner_le_norm _ _
 34042        _ ≤ ‖v‖ * (C * ‖v‖) := mul_le_mul_of_nonneg_left
 34043          ((A i).le_of_opNorm_le (hbound i) v) (norm_nonneg v)
 34044        _ = C * ‖v‖ ^ 2 := by ring
 34045    exact tendsto_atTop_ciSup hm hb
 34046  
 34047  /-- An arbitrary directed positive bounded net is Cauchy on every Hilbert vector. -/
 34048  theorem monotone_operator_vector_cauchy (A : ι → H →L[ℂ] H)
 34049      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34050      (C : ℝ) (hC : 0 ≤ C) (hbound : ∀ i, ‖A i‖ ≤ C) (v : H) :
 34051      Cauchy (Filter.map (fun i => A i v) atTop) := by
 34052    let q : ι → ℝ := fun i => operatorQuadratic (A i) v
 34053    let qsup : ℝ := ⨆ i, q i
 34054    have hb : BddAbove (Set.range q) := by
 34055      refine ⟨C * ‖v‖ ^ 2, ?_⟩
 34056      rintro _ ⟨i, rfl⟩
 34057      calc
 34058        q i ≤ ‖inner ℂ v (A i v)‖ := RCLike.re_le_norm _
 34059        _ ≤ ‖v‖ * ‖A i v‖ := norm_inner_le_norm _ _
 34060        _ ≤ ‖v‖ * (C * ‖v‖) := mul_le_mul_of_nonneg_left
 34061          ((A i).le_of_opNorm_le (hbound i) v) (norm_nonneg v)
 34062        _ = C * ‖v‖ ^ 2 := by ring
 34063    have ht : Tendsto q atTop (𝓝 qsup) := monotone_quadratic_limit A hmono C hbound v
 34064    apply Metric.cauchy_iff.mpr
 34065    refine ⟨inferInstance, ?_⟩
 34066    intro eps heps
 34067    let delta : ℝ := eps ^ 2 / (4 * (C + 1))
 34068    have hden : 0 < 4 * (C + 1) := by positivity
 34069    have hd : 0 < delta := div_pos (sq_pos_of_pos heps) hden
 34070    have hid : delta * (4 * (C + 1)) = eps ^ 2 := div_mul_cancel₀ _ (ne_of_gt hden)
 34071    have hcd : C * delta < (eps / 2) ^ 2 := by nlinarith
 34072    have hn := (Metric.tendsto_nhds.mp ht) delta hd
 34073    obtain ⟨N, hN⟩ := eventually_atTop.mp hn
 34074    have hs (i k : ι) (hi : N ≤ i) (hik : i ≤ k) :
 34075        ‖(A k - A i) v‖ < eps / 2 := by
 34076      have hnear := hN i hi
 34077      rw [Real.dist_eq] at hnear
 34078      have hks : q k ≤ qsup := le_ciSup hb k
 34079      have hdif : q k - q i < delta := by
 34080        have hlo := (abs_lt.mp hnear).1
 34081        linarith
 34082      have hinc := positive_increment_norm_sq_le (A i) (A k) (hpos i) (hmono hik) C (hbound k) v
 34083      have hlast : C * (q k - q i) < (eps / 2) ^ 2 :=
 34084        lt_of_le_of_lt (mul_le_mul_of_nonneg_left hdif.le hC) hcd
 34085      change ‖(A k - A i) v‖ ^ 2 ≤ C * (q k - q i) at hinc
 34086      nlinarith [norm_nonneg ((A k - A i) v)]
 34087    refine ⟨(fun i => A i v) '' Set.Ici N,
 34088      Filter.image_mem_map (show Set.Ici N ∈ (atTop : Filter ι) from eventually_ge_atTop N), ?_⟩
 34089    rintro _ ⟨i, hi, rfl⟩ _ ⟨j, hj, rfl⟩
 34090    obtain ⟨k, hik, hjk⟩ := exists_ge_ge i j
 34091    have h1 : dist (A i v) (A k v) < eps / 2 := by
 34092      rw [dist_comm, dist_eq_norm]
 34093      exact hs i k hi hik
 34094    have h2 : dist (A k v) (A j v) < eps / 2 := by
 34095      rw [dist_eq_norm]
 34096      exact hs j k hj hjk
 34097    exact lt_of_le_of_lt (dist_triangle (A i v) (A k v) (A j v)) (by linarith)
 34098  
 34099  /-- Any existing strong limit of an increasing net is its least upper bound. -/
 34100  theorem monotone_strong_limit_isLUB (A : ι → H →L[ℂ] H)
 34101      (hmono : Monotone A) (B : H →L[ℂ] H)
 34102      (hlim : ∀ v, Tendsto (fun i => A i v) atTop (𝓝 (B v))) :
 34103      IsLUB (Set.range A) B := by
 34104    constructor
 34105    · rintro _ ⟨j, rfl⟩
 34106      apply sub_nonneg.mp
 34107      apply positive_of_strong_limit (l := (atTop : Filter ι)) (fun i => A i - A j) (B - A j)
 34108      · exact (eventually_ge_atTop j).mono fun i hi => sub_nonneg.mpr (hmono hi)
 34109      · intro v
 34110        exact (hlim v).sub tendsto_const_nhds
 34111    · intro D hD
 34112      apply sub_nonneg.mp
 34113      apply positive_of_strong_limit (l := (atTop : Filter ι)) (fun i => D - A i) (D - B)
 34114      · exact Eventually.of_forall fun i => sub_nonneg.mpr (hD (Set.mem_range_self i))
 34115      · intro v
 34116        exact tendsto_const_nhds.sub (hlim v)
 34117  
 34118  /-- A positive increasing uniformly bounded net has a constructed strong limit and supremum. -/
 34119  theorem monotone_operator_limit (A : ι → H →L[ℂ] H)
 34120      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34121      (C : ℝ) (hC : 0 ≤ C) (hbound : ∀ i, ‖A i‖ ≤ C) :
 34122      ∃ B : H →L[ℂ] H, 0 ≤ B ∧ ‖B‖ ≤ C ∧
 34123        (∀ v, Tendsto (fun i => A i v) atTop (𝓝 (B v))) ∧
 34124        IsLUB (Set.range A) B := by
 34125    have hex (v : H) : ∃ z, Tendsto (fun i => A i v) atTop (𝓝 z) :=
 34126      cauchy_map_iff_exists_tendsto.mp (monotone_operator_vector_cauchy A hpos hmono C hC hbound v)
 34127    choose f hf using hex
 34128    have hb : Bornology.IsBounded (Set.range A) := by
 34129      refine isBounded_iff_forall_norm_le.mpr ⟨C, ?_⟩
 34130      rintro _ ⟨i, rfl⟩
 34131      exact hbound i
 34132    let B : H →L[ℂ] H :=
 34133      ContinuousLinearMap.ofTendstoOfBoundedRange f A (tendsto_pi_nhds.mpr hf) hb
 34134    have hlim (v : H) : Tendsto (fun i => A i v) atTop (𝓝 (B v)) := hf v
 34135    have hBpos : 0 ≤ B := positive_of_strong_limit A B (Eventually.of_forall hpos) hlim
 34136    have hBbound : ‖B‖ ≤ C := by
 34137      apply B.opNorm_le_bound hC
 34138      intro v
 34139      exact le_of_tendsto (hlim v).norm
 34140        (Eventually.of_forall fun i => (A i).le_of_opNorm_le (hbound i) v)
 34141    exact ⟨B, hBpos, hBbound, hlim, monotone_strong_limit_isLUB A hmono B hlim⟩
 34142  
 34143  #print axioms operatorQuadratic
 34144  #print axioms positive_square_le_norm_smul
 34145  #print axioms positive_apply_norm_sq_le
 34146  #print axioms positive_increment_norm_sq_le
 34147  #print axioms positive_of_strong_limit
 34148  #print axioms monotone_quadratic_limit
 34149  #print axioms monotone_operator_vector_cauchy
 34150  #print axioms monotone_strong_limit_isLUB
 34151  #print axioms monotone_operator_limit
 34152  
 34153  end
 34154  end ChatgptAudit.Expectation047
 34155  ''',
 34156      "TGLExt/ExpectationNormality.lean":
 34157  r'''-- ---------------------------------------------------------------------
 34158  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 34159  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 34160  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 34161  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 34162  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 34163  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 34164  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 34165  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 34166  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 34167  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 34168  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 34169  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 34170  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 34171  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 34172  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 34173  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 34174  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 34175  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 34176  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 34177  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 34178  --     da area (9/10 vs 1377/1250 no 2o par).
 34179  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 34180  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 34181  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 34182  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 34183  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 34184  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 34185  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 34186  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 34187  -- ---------------------------------------------------------------------
 34188  import TGLExt.ExpectationContinuity
 34189  import TGLExt.GeneralExpectationPositive
 34190  import TGLExt.MonotoneOperatorLimit
 34191  
 34192  set_option autoImplicit false
 34193  set_option maxHeartbeats 1600000
 34194  
 34195  namespace ChatgptAudit.Expectation047
 34196  
 34197  open TGLExt Filter ChatgptAudit.Aperiodic046
 34198  open scoped Topology ComplexOrder
 34199  
 34200  noncomputable section
 34201  
 34202  /-- A fixed commutation relation survives a strong limit along any nontrivial filter. -/
 34203  theorem strong_net_limit_commutes (P : SiteProfile)
 34204      {ι : Type*} (l : Filter ι) [l.NeBot]
 34205      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34206      (B Y : TowerHilbert P →L[ℂ] TowerHilbert P)
 34207      (hlim : ∀ v, Tendsto (fun i => A i v) l (𝓝 (B v)))
 34208      (hcomm : ∀ i, Y * A i = A i * Y) :
 34209      Y * B = B * Y := by
 34210    ext v
 34211    change Y (B v) = B (Y v)
 34212    have he : (fun i => Y (A i v)) = (fun i => A i (Y v)) := by
 34213      funext i
 34214      simpa only [mul_apply_eq_comp] using
 34215        congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T v) (hcomm i)
 34216    have hl := (Y.continuous.tendsto (B v)).comp (hlim v)
 34217    change Tendsto (fun i => Y (A i v)) l (𝓝 (Y (B v))) at hl
 34218    rw [he] at hl
 34219    exact tendsto_nhds_unique hl (hlim (Y v))
 34220  
 34221  /-- The bicommutant defining M is strongly closed for arbitrary nets. -/
 34222  theorem factor_mem_of_net_strong_limit (P : SiteProfile)
 34223      {ι : Type*} (l : Filter ι) [l.NeBot]
 34224      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34225      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 34226      (hmem : ∀ i, A i ∈ theFactorObject P)
 34227      (hlim : ∀ v, Tendsto (fun i => A i v) l (𝓝 (B v))) :
 34228      B ∈ theFactorObject P := by
 34229    change B ∈ StarSubalgebra.centralizer ℂ
 34230      ((StarSubalgebra.centralizer ℂ (towerImage P) :
 34231        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _)
 34232    rw [StarSubalgebra.mem_centralizer_iff]
 34233    intro Y hY
 34234    have hc (i : ι) : Y * A i = A i * Y ∧ star Y * A i = A i * star Y := by
 34235      have hi := hmem i
 34236      change A i ∈ StarSubalgebra.centralizer ℂ
 34237        ((StarSubalgebra.centralizer ℂ (towerImage P) :
 34238          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _) at hi
 34239      rw [StarSubalgebra.mem_centralizer_iff] at hi
 34240      exact hi Y hY
 34241    exact ⟨strong_net_limit_commutes P l A B Y hlim (fun i => (hc i).1),
 34242      strong_net_limit_commutes P l A B (star Y) hlim (fun i => (hc i).2)⟩
 34243  
 34244  /-- Linearity and positivity imply monotonicity on the actual factor domain. -/
 34245  theorem expectation_order_preserving (P : SiteProfile) (I : ExpectationInput P)
 34246      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 34247      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) (hAB : A ≤ B) :
 34248      I.E A ≤ I.E B := by
 34249    have h := general_expectation_nonnegative P I (B - A)
 34250      ((theFactorObject P).sub_mem hB hA) (sub_nonneg.mpr hAB)
 34251    rw [expectation_sub P I B A hB hA] at h
 34252    exact sub_nonneg.mp h
 34253  
 34254  /-- The supremum is constructed in M, and E preserves it for every bounded positive directed net. -/
 34255  theorem factor_monotone_supremum_and_expectation (P : SiteProfile) (I : ExpectationInput P)
 34256      {ι : Type*} [Preorder ι] [IsDirectedOrder ι] [Nonempty ι]
 34257      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34258      (hmem : ∀ i, A i ∈ theFactorObject P)
 34259      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34260      (C : ℝ) (hC : 0 ≤ C) (hbound : ∀ i, ‖A i‖ ≤ C) :
 34261      ∃ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 34262        B ∈ theFactorObject P ∧ 0 ≤ B ∧ ‖B‖ ≤ C ∧
 34263        IsLUB (Set.range A) B ∧
 34264        IsLUB (Set.range (fun i => I.E (A i))) (I.E B) ∧
 34265        (∀ v, Tendsto (fun i => A i v) atTop (𝓝 (B v))) ∧
 34266        (∀ v, Tendsto (fun i => I.E (A i) v) atTop (𝓝 (I.E B v))) := by
 34267    obtain ⟨B, hBpos, hBbound, hlim, hsup⟩ :=
 34268      monotone_operator_limit A hpos hmono C hC hbound
 34269    have hBmem := factor_mem_of_net_strong_limit P atTop A B hmem hlim
 34270    have hElim := expectation_strong_tendsto_of_omega P I atTop A B
 34271      hmem hBmem C hC hbound (hlim (hOmega P))
 34272    have hEmono : Monotone (fun i => I.E (A i)) := by
 34273      intro i j hij
 34274      exact expectation_order_preserving P I (A i) (A j) (hmem i) (hmem j) (hmono hij)
 34275    exact ⟨B, hBmem, hBpos, hBbound, hsup,
 34276      monotone_strong_limit_isLUB (fun i => I.E (A i)) hEmono (I.E B) hElim,
 34277      hlim, hElim⟩
 34278  
 34279  /-- An order bound suffices: positivity converts it into a uniform norm bound. -/
 34280  theorem expectation_preserves_order_bounded_nets (P : SiteProfile) (I : ExpectationInput P)
 34281      {ι : Type*} [Preorder ι] [IsDirectedOrder ι] [Nonempty ι]
 34282      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34283      (hmem : ∀ i, A i ∈ theFactorObject P)
 34284      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34285      (D : TowerHilbert P →L[ℂ] TowerHilbert P) (hbound : ∀ i, A i ≤ D) :
 34286      ∃ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 34287        B ∈ theFactorObject P ∧ IsLUB (Set.range A) B ∧
 34288        IsLUB (Set.range (fun i => I.E (A i))) (I.E B) := by
 34289    have hn (i : ι) : ‖A i‖ ≤ ‖D‖ :=
 34290      CStarAlgebra.norm_le_norm_of_nonneg_of_le (hpos i) (hbound i)
 34291    obtain ⟨B, hBmem, _, _, hsup, hEsup, _, _⟩ :=
 34292      factor_monotone_supremum_and_expectation P I A hmem hpos hmono ‖D‖ (norm_nonneg D) hn
 34293    exact ⟨B, hBmem, hsup, hEsup⟩
 34294  
 34295  /-- Normality in the order sense: every positive increasing directed supremum is preserved. -/
 34296  theorem general_expectation_normal_order (P : SiteProfile) (I : ExpectationInput P)
 34297      {ι : Type*} [Preorder ι] [IsDirectedOrder ι] [Nonempty ι]
 34298      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34299      (hmem : ∀ i, A i ∈ theFactorObject P)
 34300      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34301      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsLUB (Set.range A) B) :
 34302      B ∈ theFactorObject P ∧ IsLUB (Set.range (fun i => I.E (A i))) (I.E B) := by
 34303    obtain ⟨D, hDmem, hDsup, hEDsup⟩ :=
 34304      expectation_preserves_order_bounded_nets P I A hmem hpos hmono B
 34305        (fun i => hB.1 (Set.mem_range_self i))
 34306    have he : D = B := hDsup.unique hB
 34307    subst D
 34308    exact ⟨hDmem, hEDsup⟩
 34309  
 34310  /-- The aperiodic expectation constructed in046 is normal in this full directed-order sense. -/
 34311  theorem aperiodic_expectation_normal_order (P : SiteProfile)
 34312      {ι : Type*} [Preorder ι] [IsDirectedOrder ι] [Nonempty ι]
 34313      (A : ι → TowerHilbert P →L[ℂ] TowerHilbert P)
 34314      (hmem : ∀ i, A i ∈ theFactorObject P)
 34315      (hpos : ∀ i, 0 ≤ A i) (hmono : Monotone A)
 34316      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsLUB (Set.range A) B) :
 34317      B ∈ theFactorObject P ∧
 34318        IsLUB (Set.range (fun i => aperiodicExpectation P (A i))) (aperiodicExpectation P B) := by
 34319    exact general_expectation_normal_order P (aperiodicExpectationInput P) A hmem hpos hmono B hB
 34320  
 34321  #print axioms strong_net_limit_commutes
 34322  #print axioms factor_mem_of_net_strong_limit
 34323  #print axioms expectation_order_preserving
 34324  #print axioms factor_monotone_supremum_and_expectation
 34325  #print axioms expectation_preserves_order_bounded_nets
 34326  #print axioms general_expectation_normal_order
 34327  #print axioms aperiodic_expectation_normal_order
 34328  
 34329  end
 34330  
 34331  end ChatgptAudit.Expectation047
 34332  ''',
 34333      "TGLExt/TransportedBorchersObstruction.lean":
 34334  r'''-- ---------------------------------------------------------------------
 34335  -- PEDRA DA BANCADA CHATGPT — ENTREGA_048 (06-07/09/2026), transposta em 07/09/2026
 34336  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 34337  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 34338  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 34339  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 34340  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 34341  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 34342  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 34343  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 34344  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 34345  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 34346  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 34347  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 34348  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 34349  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 34350  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
````
