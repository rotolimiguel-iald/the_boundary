<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 92 de 542 · reading edition, part 92 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 124.014 a 125.543 do um.py; bytes [7173172, 7242428) da fonte (o original exato desta faixa: `curl -L -r 7173172-7242427 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0091.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0093.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0092.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
124014      simpa using h
124015    have hsq : Filter.Tendsto (fun x : ℝ => 1 - Real.tanh x)
124016        Filter.atTop (nhds 0) :=
124017      squeeze_zero (fun t => sub_nonneg.mpr (Real.tanh_lt_one t).le)
124018        (fun t => one_sub_tanh_le t) hbound
124019    have h1 : Filter.Tendsto (fun x : ℝ => 1 - (1 - Real.tanh x))
124020        Filter.atTop (nhds (1 - 0)) := tendsto_const_nhds.sub hsq
124021    simpa using h1
124022  
124023  /-- [KERNEL] lim tanh = −1 em −∞ (paridade ímpar: tanh(−x) = −tanh x). -/
124024  theorem tendsto_tanh_atBot :
124025      Filter.Tendsto Real.tanh Filter.atBot (nhds (-1)) := by
124026    have h := tendsto_tanh_atTop.comp Filter.tendsto_neg_atBot_atTop
124027    have h2 := h.neg
124028    simp only [Function.comp_def] at h2
124029    have heq : (fun x : ℝ => -Real.tanh (-x)) = Real.tanh := by
124030      funext x; rw [Real.tanh_neg, neg_neg]
124031    rwa [heq] at h2
124032  
124033  /-- [KERNEL] ★ A FACE P₊: ½tanh(κ/2) → ½ quando κ → +∞ — o peso da face
124034      interna da testemunha (a Meia-Nat, Q8.2). -/
124035  theorem tendsto_halfTanh_atTop :
124036      Filter.Tendsto halfTanh Filter.atTop (nhds (1 / 2)) := by
124037    have h2 : Filter.Tendsto (fun κ : ℝ => κ / 2) Filter.atTop Filter.atTop := by
124038      have h1 : Filter.Tendsto (fun κ : ℝ => (1 / 2 : ℝ) * κ)
124039          Filter.atTop Filter.atTop :=
124040        Filter.Tendsto.const_mul_atTop (by norm_num) Filter.tendsto_id
124041      have heq : (fun κ : ℝ => (1 / 2 : ℝ) * κ) = fun κ : ℝ => κ / 2 := by
124042        funext κ; ring
124043      rwa [heq] at h1
124044    have h := (tendsto_tanh_atTop.comp h2).const_mul (1 / 2 : ℝ)
124045    have hfun : halfTanh = fun κ : ℝ => (1 / 2 : ℝ) * Real.tanh (κ / 2) := rfl
124046    rw [hfun]
124047    simpa [Function.comp_def] using h
124048  
124049  /-- [KERNEL] ★ A FACE P₋: ½tanh(κ/2) → −½ quando κ → −∞ — o peso da face
124050      externa da testemunha (a Meia-Nat, Q8.2). -/
124051  theorem tendsto_halfTanh_atBot :
124052      Filter.Tendsto halfTanh Filter.atBot (nhds (-(1 / 2))) := by
124053    have h2 : Filter.Tendsto (fun κ : ℝ => κ / 2) Filter.atBot Filter.atBot := by
124054      have h1 : Filter.Tendsto (fun κ : ℝ => (1 / 2 : ℝ) * -κ)
124055          Filter.atBot Filter.atTop :=
124056        Filter.Tendsto.const_mul_atTop (by norm_num)
124057          Filter.tendsto_neg_atBot_atTop
124058      have h2' := Filter.tendsto_neg_atTop_atBot.comp h1
124059      simp only [Function.comp_def] at h2'
124060      have heq : (fun κ : ℝ => -((1 / 2 : ℝ) * -κ)) = fun κ : ℝ => κ / 2 := by
124061        funext κ; ring
124062      rwa [heq] at h2'
124063    have h := (tendsto_tanh_atBot.comp h2).const_mul (1 / 2 : ℝ)
124064    have hfun : halfTanh = fun κ : ℝ => (1 / 2 : ℝ) * Real.tanh (κ / 2) := rfl
124065    rw [hfun]
124066    simpa [Function.comp_def] using h
124067  
124068  /-- [KERNEL] a densidade é contínua. -/
124069  theorem phi0sq_continuous : Continuous phi0sq := by
124070    apply Continuous.mul continuous_const
124071    apply Continuous.pow
124072    exact (Real.continuous_cosh.comp (continuous_id.div_const 2)).inv₀
124073      fun x => (Real.cosh_pos (x / 2)).ne'
124074  
124075  /-- [KERNEL] a densidade é não-negativa. -/
124076  theorem phi0sq_nonneg (κ : ℝ) : 0 ≤ phi0sq κ := by
124077    unfold phi0sq
124078    positivity
124079  
124080  /-- [KERNEL] a cota pela exponencial: ¼sech²(x/2) ≤ e^x (para a cauda
124081      esquerda; álgebra: 1 ≤ (u²+1)² com u = e^{x/2}). -/
124082  theorem phi0sq_le_exp (x : ℝ) : phi0sq x ≤ Real.exp x := by
124083    have hcosh : Real.cosh (x / 2) =
124084        (Real.exp (x / 2) + Real.exp (-(x / 2))) / 2 := Real.cosh_eq (x / 2)
124085    have hu0 : 0 < Real.exp (x / 2) := Real.exp_pos _
124086    have hw0 : 0 < Real.exp (-(x / 2)) := Real.exp_pos _
124087    have huw : Real.exp (x / 2) * Real.exp (-(x / 2)) = 1 := by
124088      rw [← Real.exp_add]; simp
124089    have hex : Real.exp (x / 2) * Real.exp (x / 2) = Real.exp x := by
124090      rw [← Real.exp_add]; congr 1; ring
124091    set u := Real.exp (x / 2)
124092    set w := Real.exp (-(x / 2))
124093    have hden : 0 < u + w := by positivity
124094    simp only [phi0sq]
124095    rw [hcosh, ← hex]
124096    have key : (1 : ℝ) / 4 * (((u + w) / 2)⁻¹) ^ 2 = 1 / (u + w) ^ 2 := by
124097      field_simp
124098      ring
124099    rw [key, div_le_iff₀ (by positivity : (0:ℝ) < (u + w) ^ 2)]
124100    have hcore : u * (u + w) = u * u + 1 := by
124101      rw [mul_add, huw]
124102    have hsq : u * u * (u + w) ^ 2 = (u * u + 1) ^ 2 := by
124103      rw [← hcore]; ring
124104    rw [hsq]
124105    nlinarith [mul_pos hu0 hu0]
124106  
124107  /-- [KERNEL] a cota espelhada: ¼sech²(x/2) ≤ e^{−x} (para a cauda
124108      direita; a mesma álgebra na face w = e^{−x/2}). -/
124109  theorem phi0sq_le_exp_neg (x : ℝ) : phi0sq x ≤ Real.exp (-x) := by
124110    have h := phi0sq_le_exp (-x)
124111    have heven : phi0sq (-x) = phi0sq x := by
124112      simp only [phi0sq]
124113      rw [neg_div, Real.cosh_neg]
124114    rwa [heven] at h
124115  
124116  /-- [KERNEL] a densidade é INTEGRÁVEL em ℝ: comparação com e^{x} no Iic
124117      e com e^{−x} no Ioi — as duas caudas integráveis do mathlib. -/
124118  theorem phi0sq_integrable : MeasureTheory.Integrable phi0sq := by
124119    have hIic : MeasureTheory.IntegrableOn phi0sq (Set.Iic 0) := by
124120      apply MeasureTheory.Integrable.mono (integrableOn_exp_Iic 0)
124121        phi0sq_continuous.aestronglyMeasurable
124122      refine MeasureTheory.ae_of_all _ (fun x => ?_)
124123      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (phi0sq_nonneg x),
124124        abs_of_nonneg (Real.exp_pos x).le]
124125      exact phi0sq_le_exp x
124126    have hIoi : MeasureTheory.IntegrableOn phi0sq (Set.Ioi 0) := by
124127      apply MeasureTheory.Integrable.mono (integrableOn_exp_neg_Ioi 0)
124128        phi0sq_continuous.aestronglyMeasurable
124129      refine MeasureTheory.ae_of_all _ (fun x => ?_)
124130      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (phi0sq_nonneg x),
124131        abs_of_nonneg (Real.exp_pos (-x)).le]
124132      exact phi0sq_le_exp_neg x
124133    have h := hIic.union hIoi
124134    rwa [Set.Iic_union_Ioi, MeasureTheory.integrableOn_univ] at h
124135  
124136  /-- [KERNEL] ★★ A JOIA (Resposta 8, Q8.2): O PESO DO MODO ZERO É O NOME —
124137      ‖φ₀‖² = ∫_ℝ ¼sech²(κ/2) dκ = ½ − (−½) = 1. O peso do zero físico
124138      inteiro é EXATAMENTE 1 = ω(I): o axioma da identidade preservada
124139      retorna como NÚMERO no fim da cadeia; as duas faces (os limites ±½
124140      do antiderivado) pesam ½ cada — a Meia-Nat. Nenhuma normalização
124141      imposta: o 1 é um teorema de integral. -/
124142  theorem zero_mode_weight_is_one : ∫ κ : ℝ, phi0sq κ = 1 := by
124143    rw [MeasureTheory.integral_of_hasDerivAt_of_tendsto
124144      (fun x => halfTanh_hasDerivAt x) phi0sq_integrable
124145      tendsto_halfTanh_atBot tendsto_halfTanh_atTop]
124146    norm_num
124147  
124148  end
124149  
124150  end TGLExt
124151  ''',
124152      "TGLExt/MarkovTower.lean":
124153  r'''import TGLExt.PPIndex
124154  
124155  set_option autoImplicit false
124156  
124157  /-!
124158  # Os traços de Markov das duas torres   [TGLExt — Degrau 2, parte 2]
124159  
124160  O traço normalizado `tr₁ = Tr_End/n²` de `End(H)`, `H = Mₙ(ℂ)`, computado
124161  sobre os espelhos de Jones das duas inclusões da casa:
124162  
124163  * `Tr_End(L_x·e_D) = Tr x` — peso de Markov da torre da MASA:
124164    `tr₁(L_x·e_D) = (1/n)·τ(x)`, e `τ₁(e_D) = 1/n = 1/Ind_PP` (COINCIDEM);
124165  * `Tr_End(L_x·e_ℂ) = Tr x / n` — peso da torre escalar:
124166    `tr₁(L_x·e_ℂ) = (1/n²)·τ(x)`, e `τ₁(e_ℂ) = 1/n² = 1/‖Λ‖²`;
124167  * O PAR HONESTO como teorema: para a MASA o índice de Pimsner–Popa e o
124168    peso da torre dão o MESMO n; para `ℂ ⊆ Mₙ` divergem (1/n ≠ 1/n² se
124169    n > 1) — o índice probabilístico e o índice da torre são objetos
124170    distintos em inclusões não-irredutíveis.
124171  
124172  "O peso do espelho é o inverso do índice" (v27) — agora computado.
124173  Tudo dimensão FINITA; β NÃO entra. Sem sorry, sem axiom.
124174  -/
124175  
124176  namespace TGLExt
124177  
124178  open Matrix
124179  
124180  noncomputable section
124181  
124182  variable {n : Type} [Fintype n] [DecidableEq n]
124183  
124184  /-! ## Funcionais-coordenada e decomposições posto-um dos espelhos -/
124185  
124186  /-- O funcional-coordenada diagonal `y ↦ y k k`. -/
124187  def diagCoord (k : n) : Matrix n n ℂ →ₗ[ℂ] ℂ where
124188    toFun y := y k k
124189    map_add' _ _ := rfl
124190    map_smul' _ _ := rfl
124191  
124192  omit [Fintype n] [DecidableEq n] in
124193  @[simp] theorem diagCoord_apply (k : n) (y : Matrix n n ℂ) :
124194      diagCoord k y = y k k := rfl
124195  
124196  /-- O funcional do traço normalizado `y ↦ Tr y / n`. -/
124197  def trCoord : Matrix n n ℂ →ₗ[ℂ] ℂ where
124198    toFun y := y.trace / (Fintype.card n : ℂ)
124199    map_add' a b := by simp [trace_add, add_div]
124200    map_smul' c a := by simp [trace_smul, smul_eq_mul, mul_div_assoc]
124201  
124202  omit [DecidableEq n] in
124203  @[simp] theorem trCoord_apply (y : Matrix n n ℂ) :
124204      trCoord y = y.trace / (Fintype.card n : ℂ) := rfl
124205  
124206  omit [Fintype n] in
124207  /-- `c • E_kk = single k k c` (a matriz-unidade absorve o escalar). -/
124208  theorem smul_single_one (k : n) (c : ℂ) :
124209      c • Matrix.single k k (1 : ℂ) = Matrix.single k k c := by
124210    ext i j
124211    rw [Matrix.smul_apply, smul_eq_mul]
124212    by_cases hi : k = i
124213    · subst hi
124214      by_cases hj : k = j
124215      · subst hj
124216        rw [Matrix.single_apply_same, Matrix.single_apply_same, mul_one]
124217      · rw [Matrix.single_apply_of_col_ne _ _ hj, Matrix.single_apply_of_col_ne _ _ hj,
124218          mul_zero]
124219    · rw [Matrix.single_apply_of_row_ne hi, Matrix.single_apply_of_row_ne hi, mul_zero]
124220  
124221  /-- A diagonal como soma de matrizes-unidade: `diagonal d = Σₖ single k k (d k)`. -/
124222  theorem diagonal_eq_sum_single (d : n → ℂ) :
124223      diagonal d = ∑ k, Matrix.single k k (d k) := by
124224    ext i j
124225    rw [Matrix.sum_apply]
124226    by_cases h : i = j
124227    · subst h
124228      rw [Matrix.diagonal_apply_eq,
124229        Finset.sum_eq_single i
124230          (fun m _ hm => Matrix.single_apply_of_row_ne hm _ _ _)
124231          (fun hmem => absurd (Finset.mem_univ i) hmem),
124232        Matrix.single_apply_same]
124233    · rw [Matrix.diagonal_apply_ne _ h]
124234      refine (Finset.sum_eq_zero fun m _ => ?_).symm
124235      by_cases hm : m = i
124236      · subst hm
124237        exact Matrix.single_apply_of_col_ne _ _ h _
124238      · exact Matrix.single_apply_of_row_ne hm _ _ _
124239  
124240  /-- A entrada diagonal da compressão pela matriz-unidade: `(x·E_kk) k k = x k k`. -/
124241  theorem mul_single_diag (x : Matrix n n ℂ) (k : n) :
124242      Matrix.diag (x * Matrix.single k k (1 : ℂ)) k = x k k := by
124243    rw [Matrix.diag_apply, Matrix.mul_apply,
124244      Finset.sum_eq_single k
124245        (fun m _ hm => by rw [Matrix.single_apply_of_row_ne (Ne.symm hm), mul_zero])
124246        (fun hmem => absurd (Finset.mem_univ k) hmem),
124247      Matrix.single_apply_same, mul_one]
124248  
124249  /-- [KERNEL] O espelho diagonal é soma de posto-uns: `e_D = Σₖ ⟨δₖ,·⟩·E_kk`. -/
124250  theorem eD_eq_sum_smulRight :
124251      (eD : Module.End ℂ (Matrix n n ℂ))
124252        = ∑ k : n, (diagCoord k).smulRight (Matrix.single k k 1) := by
124253    refine LinearMap.ext fun y => ?_
124254    rw [LinearMap.sum_apply, eD_apply]
124255    show diagonal y.diag = _
124256    rw [diagonal_eq_sum_single]
124257    refine Finset.sum_congr rfl fun k _ => ?_
124258    rw [LinearMap.smulRight_apply, diagCoord_apply, smul_single_one, Matrix.diag_apply]
124259  
124260  /-- [KERNEL] O espelho escalar é posto-um: `e_ℂ = ⟨Tr/n,·⟩·1`. -/
124261  theorem eTr_eq_smulRight :
124262      (eTr : Module.End ℂ (Matrix n n ℂ)) = trCoord.smulRight 1 := by
124263    refine LinearMap.ext fun y => ?_
124264    rw [LinearMap.smulRight_apply, trCoord_apply, eTr_apply]
124265    rfl
124266  
124267  /-! ## Os traços dos espelhos comprimidos -/
124268  
124269  /-- [KERNEL] `Tr_End(L_x·e_D) = Tr x` — o traço da torre da MASA. -/
124270  theorem trace_Lmul_eD (x : Matrix n n ℂ) :
124271      LinearMap.trace ℂ (Matrix n n ℂ) (Lmul x * eD) = x.trace := by
124272    have hdec : (Lmul x * eD : Module.End ℂ (Matrix n n ℂ))
124273        = ∑ k : n, (diagCoord k).smulRight (x * Matrix.single k k 1) := by
124274      rw [eD_eq_sum_smulRight, Finset.mul_sum]
124275      refine Finset.sum_congr rfl fun k _ => LinearMap.ext fun y => ?_
124276      rw [Module.End.mul_apply, LinearMap.smulRight_apply, LinearMap.smulRight_apply,
124277        diagCoord_apply, Lmul_apply, Matrix.mul_smul]
124278    rw [hdec, map_sum, Matrix.trace]
124279    refine Finset.sum_congr rfl fun k _ => ?_
124280    rw [LinearMap.trace_smulRight, diagCoord_apply]
124281    exact mul_single_diag x k
124282  
124283  /-- [KERNEL] `Tr_End(L_x·e_ℂ) = Tr x / n` — o traço da torre escalar. -/
124284  theorem trace_Lmul_eTr (x : Matrix n n ℂ) :
124285      LinearMap.trace ℂ (Matrix n n ℂ) (Lmul x * eTr)
124286        = x.trace / (Fintype.card n : ℂ) := by
124287    have hdec : (Lmul x * eTr : Module.End ℂ (Matrix n n ℂ))
124288        = trCoord.smulRight x := by
124289      rw [eTr_eq_smulRight]
124290      refine LinearMap.ext fun y => ?_
124291      rw [Module.End.mul_apply, LinearMap.smulRight_apply, LinearMap.smulRight_apply,
124292        Lmul_apply, Matrix.mul_smul, mul_one]
124293    rw [hdec, LinearMap.trace_smulRight, trCoord_apply]
124294  
124295  theorem Lmul_one_eq_one :
124296      (Lmul (1 : Matrix n n ℂ)) = (1 : Module.End ℂ (Matrix n n ℂ)) := by
124297    rw [Lmul, LinearMap.mulLeft_one]; rfl
124298  
124299  /-- [KERNEL] `Tr_End(e_D) = n` (o posto do espelho diagonal). -/
124300  theorem trace_eD :
124301      LinearMap.trace ℂ (Matrix n n ℂ) (eD (n := n)) = (Fintype.card n : ℂ) := by
124302    have h := trace_Lmul_eD (1 : Matrix n n ℂ)
124303    rwa [Lmul_one_eq_one, one_mul, Matrix.trace_one] at h
124304  
124305  /-- [KERNEL] `Tr_End(e_ℂ) = 1` (o espelho escalar é posto-um). -/
124306  theorem trace_eTr [Nonempty n] :
124307      LinearMap.trace ℂ (Matrix n n ℂ) (eTr (n := n)) = 1 := by
124308    have h := trace_Lmul_eTr (1 : Matrix n n ℂ)
124309    rw [Lmul_one_eq_one, one_mul, Matrix.trace_one] at h
124310    rw [h, div_self]
124311    exact Nat.cast_ne_zero.mpr Fintype.card_ne_zero
124312  
124313  omit [DecidableEq n] in
124314  /-- [KERNEL] `Tr_End(1) = n²` — a dimensão do palco. -/
124315  theorem trace_end_one :
124316      LinearMap.trace ℂ (Matrix n n ℂ) (1 : Module.End ℂ (Matrix n n ℂ))
124317        = ((Fintype.card n : ℂ))^2 := by
124318    rw [LinearMap.trace_one, Module.finrank_matrix, Module.finrank_self]
124319    push_cast
124320    ring
124321  
124322  /-! ## Os pesos de Markov normalizados -/
124323  
124324  /-- O traço normalizado de `End(H)`: `tr₁ = Tr_End/n²` (com `tr₁(1)=1`). -/
124325  def trOne (f : Module.End ℂ (Matrix n n ℂ)) : ℂ :=
124326    LinearMap.trace ℂ (Matrix n n ℂ) f / (Fintype.card n : ℂ)^2
124327  
124328  /-- [KERNEL] PESO DE MARKOV DA MASA: `tr₁(L_x·e_D) = (1/n)·τ(x)` —
124329      o módulo da torre é `1/n` = `1/Ind_PP` (os dois índices COINCIDEM). -/
124330  theorem markov_weight_eD [Nonempty n] (x : Matrix n n ℂ) :
124331      trOne (Lmul x * eD)
124332        = (1 / (Fintype.card n : ℂ)) * (x.trace / (Fintype.card n : ℂ)) := by
124333    have hc : (Fintype.card n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
124334    rw [trOne, trace_Lmul_eD]
124335    field_simp
124336  
124337  /-- [KERNEL] PESO DE MARKOV ESCALAR: `tr₁(L_x·e_ℂ) = (1/n²)·τ(x)` —
124338      o módulo da torre escalar é `1/n² = 1/‖Λ‖²`. -/
124339  theorem markov_weight_eTr [Nonempty n] (x : Matrix n n ℂ) :
124340      trOne (Lmul x * eTr)
124341        = (1 / (Fintype.card n : ℂ)^2) * (x.trace / (Fintype.card n : ℂ)) := by
124342    have hc : (Fintype.card n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
124343    rw [trOne, trace_Lmul_eTr]
124344    field_simp
124345  
124346  /-- [KERNEL] `τ₁(e_D) = 1/n` — o peso do espelho é o inverso do índice (v27). -/
124347  theorem tau_eD [Nonempty n] : trOne (eD (n := n)) = 1 / (Fintype.card n : ℂ) := by
124348    have hc : (Fintype.card n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
124349    rw [trOne, trace_eD]
124350    field_simp
124351  
124352  /-- [KERNEL] `τ₁(e_ℂ) = 1/n²` — o peso do espelho escalar é `1/‖Λ‖²`. -/
124353  theorem tau_eTr [Nonempty n] : trOne (eTr (n := n)) = 1 / (Fintype.card n : ℂ)^2 := by
124354    rw [trOne, trace_eTr, one_div]
124355  
124356  /-! ## O par honesto: PP vs torre -/
124357  
124358  /-- [KERNEL] Para a MASA os DOIS índices COINCIDEM: o peso da torre é
124359      exatamente `ppBestDiag = 1/n`. -/
124360  theorem masa_tower_weight_eq_ppBest [Nonempty n] :
124361      trOne (eD (n := n)) = ((ppBestDiag (n := n) : ℝ) : ℂ) := by
124362    rw [tau_eD, ppBestDiag_eq_one_div_card]
124363    push_cast
124364    ring
124365  
124366  omit [DecidableEq n] in
124367  /-- [KERNEL] Para `ℂ ⊆ Mₙ` (n>1) os índices DIVERGEM: `1/n ≠ 1/n²` — o
124368      índice probabilístico (PP) e o índice da torre são objetos DISTINTOS
124369      em inclusões não-irredutíveis. Documentado como TEOREMA, não nota. -/
124370  theorem pp_ne_tower_for_scalars (h : 1 < Fintype.card n) :
124371      (1 : ℝ) / (Fintype.card n : ℝ) ≠ 1 / (Fintype.card n : ℝ)^2 := by
124372    have hc : (0 : ℝ) < (Fintype.card n : ℝ) := by
124373      exact_mod_cast Nat.lt_of_lt_of_le Nat.zero_lt_one h.le
124374    have hc1 : (1 : ℝ) < (Fintype.card n : ℝ) := by exact_mod_cast h
124375    intro heq
124376    rw [div_eq_div_iff hc.ne' (by positivity)] at heq
124377    nlinarith [heq]
124378  
124379  end
124380  
124381  end TGLExt
124382  ''',
124383      "TGLExt/MinimalSolder.lean":
124384  r'''import TGLExt.GeometryFluctuation
124385  import TGLExt.ContinuousModularZero
124386  
124387  set_option autoImplicit false
124388  set_option linter.unusedSectionVars false
124389  
124390  /-!
124391  # A solda 2D mínima: onde o transporte vira geometria
124392    [TGLExt — v60, o primeiro passo geométrico genuíno]
124393  
124394  O aberto da Resposta 7 tinha duas metades: o Dirac de Breuer–Fredholm e a
124395  solda MULTIDIMENSIONAL ("uma curvatura gravitacional exige uma base com pelo
124396  menos duas direções"). Esta pedra fecha a FACE MÍNIMA da segunda metade:
124397  
124398  * ★ `minimal_curvature` — a curvatura da conexão 2D mínima (constante,
124399    não-abeliana, sobre as polarizações do gráviton): `F₁₂ = [A₁, A₂] =
124400    2c₁c₂ • J` — a curvatura FECHA no gerador de helicidade (v49);
124401  * ★ `minimal_curvature_ne_zero` — **A GRAVIDADE LIGA**: `c₁c₂ ≠ 0 ⟹ F ≠ 0`
124402    (duas direções + geradores não-comutantes bastam); e o controle
124403    `curvature_flat_same` (mesmo gerador ⟹ plano — sem contraste de direção
124404    não há curvatura, o par do `excite_holonomy_flat`/`absoluteOne_flow_trivial`);
124405  * ★ a SOLDA e a métrica: `g = eᵀ η e` com `η = polPlus` (**a
124406    polarização-mais É a métrica de Minkowski 2D** — a coincidência
124407    estrutural da casa): `solderMetric_symm` (g simétrica),
124408    `solderMetric_det` (`det g = −(det e)²`) e ★ `solder_lorentzian` — **o
124409    caráter lorentziano sobrevive a QUALQUER solda invertível** (det g < 0);
124410  * ★ `minimal_curvature_recovered` — **A PRIMEIRA CURVATURA GRAVITACIONAL
124411    RECUPERADA EM KERNEL**: com a representação de helicidade
124412    `ρ*(r) = r • J` (injetiva), existe UM ÚNICO escalar `R` com
124413    `ρ*(R) = F₁₂`, e ele é `R = 2c₁c₂` — em 2D o tensor de Riemann tem
124414    exatamente 1 componente independente, e ela emerge da inscrição em duas
124415    direções (a instância trabalhada do `solder_recovers_curvature`, v56).
124416  
124417  HONESTIDADE. Isto fecha a solda na sua face MÍNIMA (2D, conexão constante,
124418  curvatura escalar). O que segue aberto: a solda 4D operádica GERADA pela
124419  dinâmica de Ψ (com ∇e = 0 e representação fiel de so(1,3)) e o
124420  `continuousModularDirac_isBreuerFredholm` (a outra metade). β JAMAIS entra.
124421  Sem sorry, sem axiom. Negativo honesto é resultado.
124422  -/
124423  
124424  namespace TGLExt
124425  
124426  open Matrix
124427  
124428  noncomputable section
124429  
124430  /-! ## A — a curvatura da conexão 2D mínima -/
124431  
124432  /-- a curvatura da conexão CONSTANTE em duas direções: `F₁₂ = [A₁, A₂]`
124433      (os termos ∂ anulam-se para conexão constante; resta o não-abeliano). -/
124434  def curv2 (A₁ A₂ : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
124435    A₁ * A₂ - A₂ * A₁
124436  
124437  /-- [KERNEL] ★ A CURVATURA MÍNIMA: para a conexão sobre as polarizações do
124438      gráviton, `F₁₂ = 2c₁c₂ • J` — a curvatura fecha no gerador de
124439      helicidade. -/
124440  theorem minimal_curvature (c₁ c₂ : ℝ) :
124441      curv2 (c₁ • polPlus) (c₂ • polCross) = (2 * c₁ * c₂) • rotGen := by
124442    have h : curv2 (c₁ • polPlus) (c₂ • polCross)
124443        = (c₁ * c₂) • (polPlus * polCross - polCross * polPlus) := by
124444      unfold curv2
124445      rw [smul_mul_assoc, mul_smul_comm, smul_smul, smul_mul_assoc,
124446        mul_smul_comm, smul_smul, mul_comm c₂ c₁, ← smul_sub]
124447    rw [h, polarization_commutator, smul_smul]
124448    congr 1
124449    ring
124450  
124451  /-- [KERNEL] ★ A GRAVIDADE LIGA: `c₁c₂ ≠ 0 ⟹ F₁₂ ≠ 0` — duas direções com
124452      geradores não-comutantes bastam para curvatura não-nula. -/
124453  theorem minimal_curvature_ne_zero {c₁ c₂ : ℝ} (h : c₁ * c₂ ≠ 0) :
124454      curv2 (c₁ • polPlus) (c₂ • polCross) ≠ 0 := by
124455    rw [minimal_curvature]
124456    intro h0
124457    rcases smul_eq_zero.mp h0 with hc | hJ
124458    · have : (2 : ℝ) * (c₁ * c₂) = 0 := by linarith [hc]
124459      exact h (by linarith [mul_eq_zero.mp this |>.resolve_left two_ne_zero])
124460    · have hent := congrFun (congrFun hJ 0) 1
124461      simp [rotGen] at hent
124462  
124463  /-- [KERNEL] O CONTROLE PLANO: um só gerador (sem contraste de direção)
124464      dá curvatura ZERO — sem a segunda direção não há gravidade. -/
124465  theorem curvature_flat_same (c₁ c₂ : ℝ) (A : Matrix (Fin 2) (Fin 2) ℝ) :
124466      curv2 (c₁ • A) (c₂ • A) = 0 := by
124467    unfold curv2
124468    rw [smul_mul_assoc, mul_smul_comm, smul_smul, smul_mul_assoc,
124469      mul_smul_comm, smul_smul, mul_comm c₂ c₁, ← smul_sub, sub_self, smul_zero]
124470  
124471  /-! ## B — a solda e a métrica lorentziana emergente -/
124472  
124473  /-- a métrica soldada: `g = eᵀ η e` com `η = polPlus = diag(1,−1)` — a
124474      polarização-mais É a métrica de Minkowski 2D. -/
124475  def solderMetric (e : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
124476    eᵀ * polPlus * e
124477  
124478  /-- [KERNEL] ★ a métrica soldada é SIMÉTRICA. -/
124479  theorem solderMetric_symm (e : Matrix (Fin 2) (Fin 2) ℝ) :
124480      (solderMetric e)ᵀ = solderMetric e := by
124481    unfold solderMetric
124482    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
124483      polPlus_symm, Matrix.mul_assoc]
124484  
124485  /-- [KERNEL] ★ `det g = −(det e)²`: a não-degenerescência da métrica EMERGE
124486      da invertibilidade da solda. -/
124487  theorem solderMetric_det (e : Matrix (Fin 2) (Fin 2) ℝ) :
124488      (solderMetric e).det = -(e.det ^ 2) := by
124489    unfold solderMetric
124490    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose]
124491    have hη : polPlus.det = -1 := by
124492      simp [polPlus, Matrix.det_fin_two]
124493    rw [hη]
124494    ring
124495  
124496  /-- [KERNEL] ★ O CARÁTER LORENTZIANO SOBREVIVE A QUALQUER SOLDA INVERTÍVEL:
124497      `det e ≠ 0 ⟹ det g < 0` — a assinatura indefinida (lorentziana em 2D)
124498      não é escolha: é herança estrutural da solda. -/
124499  theorem solder_lorentzian {e : Matrix (Fin 2) (Fin 2) ℝ} (he : e.det ≠ 0) :
124500      (solderMetric e).det < 0 := by
124501    rw [solderMetric_det]
124502    have h2 : 0 < e.det * e.det := mul_self_pos.mpr he
124503    rw [sq]
124504    linarith
124505  
124506  /-! ## C — a recuperação: R = 2c₁c₂ (a primeira curvatura em kernel) -/
124507  
124508  /-- a representação da curvatura no gerador de helicidade: `ρ*(r) = r • J`. -/
124509  def helicityRep : ℝ →ₗ[ℝ] Matrix (Fin 2) (Fin 2) ℝ where
124510    toFun r := r • rotGen
124511    map_add' := fun a b => add_smul a b rotGen
124512    map_smul' := fun c a => by simp [smul_smul]
124513  
124514  /-- [KERNEL] ★ a representação de helicidade é FIEL (injetiva). -/
124515  theorem helicityRep_injective : Function.Injective helicityRep := by
124516    intro a b hab
124517    have h : (a - b) • rotGen = 0 := by
124518      rw [sub_smul, sub_eq_zero]
124519      exact hab
124520    rcases smul_eq_zero.mp h with h0 | hJ
124521    · exact sub_eq_zero.mp h0
124522    · exfalso
124523      have hent := congrFun (congrFun hJ 0) 1
124524      simp [rotGen] at hent
124525  
124526  /-- [KERNEL] ★ A PRIMEIRA CURVATURA GRAVITACIONAL RECUPERADA EM KERNEL:
124527      existe UM ÚNICO escalar `R` com `ρ*(R) = F₁₂`, e ele é `R = 2c₁c₂` —
124528      em 2D o Riemann tem exatamente 1 componente independente, e ela emerge
124529      da inscrição em duas direções (instância do v56). -/
124530  theorem minimal_curvature_recovered (c₁ c₂ : ℝ) :
124531      ∃! R : ℝ, helicityRep R = curv2 (c₁ • polPlus) (c₂ • polCross) := by
124532    refine ⟨2 * c₁ * c₂, ?_, ?_⟩
124533    · show (2 * c₁ * c₂) • rotGen = _
124534      rw [minimal_curvature]
124535    · intro R' hR'
124536      apply helicityRep_injective
124537      rw [hR']
124538      show _ = (2 * c₁ * c₂) • rotGen
124539      rw [minimal_curvature]
124540  
124541  end
124542  
124543  end TGLExt
124544  ''',
124545      "TGLExt/ModularFirstLaw.lean":
124546  r'''import TGLExt.Ergodicity
124547  
124548  set_option autoImplicit false
124549  set_option linter.unusedSectionVars false
124550  
124551  /-!
124552  # A primeira lei modular δS = δ⟨K⟩ — o elo que faltava do gate 5   [TGLExt — v51]
124553  
124554  O gate 5 (derivar Einstein, não admitir Einstein) é uma COMPOSIÇÃO cujos
124555  elos do lado-TGL agora estão TODOS em kernel:
124556  
124557  * **δS = δ⟨K⟩** — A PRIMEIRA LEI MODULAR (`first_law_diagonal`, ESTE
124558    arquivo): a variação de primeira ordem da entropia de von Neumann sob
124559    uma perturbação de traço zero é EXATAMENTE o valor esperado da
124560    perturbação no hamiltoniano modular K = −log ρ. O que o form-check v5
124561    media a 1e-15, agora é TEOREMA (face diagonal, derivada genuína
124562    HasDerivAt);
124563  * **T = 1/2π** — a temperatura modular (v47, `modPow_gibbs_boost`:
124564    o fluxo percorre K a velocidade 2π);
124565  * **δQ = T·δS ⟹ δQ = (1/2π)·δ⟨K⟩** — a composição de Clausius TIPADA
124566    (`clausius_composition`);
124567  * **a normalização 8πG** — `TGL.AreaScale.newtonPlanck_equivalence`
124568    (kernel desde as primeiras pedras: 2π/η = 8πG ⟺ κ = 2G) e
124569    `face_area_eq_G`;
124570  * **a fonte é simétrica** — `gaugeSym_symmetric` (v48).
124571  
124572  **O QUE RESTA da composição (a lista encolheu — a leitura do operador):**
124573  (i) unicidade de Lovelock 4D [KNOWN — teorema clássico citável; fora do
124574  alcance da mathlib hoje]; (ii) vetores de Killing APROXIMADOS para
124575  regiões locais não-ideais [resíduo NOMEADO — compartilhado com Jacobson
124576  1995 desde sempre; o estatuto E7 da casa]; (iii) conservação ∇^μ𝒫_μν = 0
124577  no contínuo [o form-check v5 a verifica na sombra; contínuo OPEN].
124578  NADA aqui afirma "provamos Einstein": afirma que TODO elo do lado
124579  modular-TGL da cadeia de Jacobson–Clausius é agora teorema de kernel, e
124580  os elos restantes são clássicos citáveis ou resíduos nomeados.
124581  β JAMAIS entra. Sem sorry, sem axiom. Negativo honesto é resultado.
124582  -/
124583  
124584  namespace TGLExt
124585  
124586  open Filter
124587  
124588  noncomputable section
124589  
124590  variable {n : Type} [Fintype n] [DecidableEq n]
124591  
124592  /-! ## A — a primeira lei modular, com derivada genuína -/
124593  
124594  /-- [KERNEL] ★ A PRIMEIRA LEI MODULAR δS = δ⟨K⟩ (face diagonal): para
124595      pesos `p > 0` e perturbação `q` de TRAÇO ZERO, a derivada em ε = 0 de
124596      `S(ε) = −Σ (pᵢ + ε·qᵢ)·log(pᵢ + ε·qᵢ)` é `Σ qᵢ·Kᵢ` com
124597      `Kᵢ = −log pᵢ` — a variação da entropia É o valor esperado da
124598      perturbação no hamiltoniano modular. O elo central da cadeia de
124599      Jacobson (δQ = TδS), que o form-check v5 media a 1e-15, como teorema. -/
124600  theorem first_law_diagonal (p q : n → ℝ) (hp : ∀ i, 0 < p i)
124601      (hq : ∑ i, q i = 0) :
124602      HasDerivAt (fun ε : ℝ => -∑ i, (p i + ε * q i) * Real.log (p i + ε * q i))
124603        (∑ i, q i * (-Real.log (p i))) 0 := by
124604    have hterm : ∀ i : n, HasDerivAt
124605        (fun ε : ℝ => (p i + ε * q i) * Real.log (p i + ε * q i))
124606        ((Real.log (p i) + 1) * q i) 0 := by
124607      intro i
124608      have hg : HasDerivAt (fun ε : ℝ => p i + ε * q i) (q i) 0 := by
124609        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (q i)).const_add (p i)
124610      have hg0 : p i + (0 : ℝ) * q i = p i := by ring
124611      have hml : HasDerivAt (fun x : ℝ => x * Real.log x)
124612          (Real.log (p i + (0 : ℝ) * q i) + 1) (p i + (0 : ℝ) * q i) := by
124613        rw [hg0]
124614        exact Real.hasDerivAt_mul_log (hp i).ne'
124615      have hcomp := hml.comp (0 : ℝ) hg
124616      rw [hg0] at hcomp
124617      exact hcomp
124618    have hsum' := HasDerivAt.sum (u := Finset.univ) fun i _ => hterm i
124619    have hfun : (∑ i, fun ε : ℝ => (p i + ε * q i) * Real.log (p i + ε * q i))
124620        = fun ε : ℝ => ∑ i, (p i + ε * q i) * Real.log (p i + ε * q i) := by
124621      funext ε
124622      simp [Finset.sum_apply]
124623    rw [hfun] at hsum'
124624    have hsum : HasDerivAt
124625        (fun ε : ℝ => ∑ i, (p i + ε * q i) * Real.log (p i + ε * q i))
124626        (∑ i, (Real.log (p i) + 1) * q i) 0 := hsum'
124627    have hD : -(∑ i, (Real.log (p i) + 1) * q i)
124628        = ∑ i, q i * (-Real.log (p i)) := by
124629      have hsplit : ∑ i, (Real.log (p i) + 1) * q i
124630          = (∑ i, q i * Real.log (p i)) + ∑ i, q i := by
124631        rw [← Finset.sum_add_distrib]
124632        exact Finset.sum_congr rfl fun i _ => by ring
124633      rw [hsplit, hq, add_zero]
124634      simp only [mul_neg]
124635      rw [← Finset.sum_neg_distrib]
124636    exact hD ▸ hsum.neg
124637  
124638  /-! ## B — a composição de Clausius, tipada -/
124639  
124640  /-- [KERNEL] A COMPOSIÇÃO DE CLAUSIUS: dados a primeira lei (δS = δ⟨K⟩),
124641      a temperatura modular de Unruh (T = 1/2π, v47) e a relação de
124642      Clausius (δQ = T·δS), segue `δQ = (1/2π)·δ⟨K⟩` — o lado
124643      termodinâmico-modular da cadeia de Jacobson, com cada hipótese
124644      apontando para seu teorema de kernel (v51/v47) ou seu estatuto. -/
124645  theorem clausius_composition (T dS dK dQ : ℝ)
124646      (hT : T = (2 * Real.pi)⁻¹)
124647      (hfirst : dS = dK)
124648      (hclausius : dQ = T * dS) :
124649      dQ = (2 * Real.pi)⁻¹ * dK := by
124650    rw [hclausius, hT, hfirst]
124651  
124652  end
124653  
124654  end TGLExt
124655  ''',
124656      "TGLExt/ModularFlow.lean":
124657  r'''import TGLExt.FiniteTomita
124658  
124659  set_option autoImplicit false
124660  
124661  /-!
124662  # O fluxo modular σₜ = Ad(ρ^{it})   [TGLExt — fecho do Degrau 0]
124663  
124664  O grupo unitário a um parâmetro do Tomita–Takesaki finito:
124665  `ρ^{it} := exp(it·log ρ)` com `log ρ = cfc Real.log ρ`. Provamos:
124666  
124667  * lei de grupo `ρ^{i(s+t)} = ρ^{is}·ρ^{it}` e `ρ^{i0} = 1`;
124668  * unitariedade `(ρ^{it})ᴴ = ρ^{-it}` (pertence a `unitary`);
124669  * `σₜ(a) = ρ^{it} a ρ^{-it}` é *-automorfismo com lei de grupo;
124670  * invariância do estado de Gibbs `ω(σₜ(a)) = ω(a)` — KMS dinâmico;
124671  * ancoragem `exp(log ρ) = ρ` (ρ positiva-definida);
124672  * `σₜ` fixa o vetor GNS: `σₜ(Ω) = Ω`.
124673  
124674  Com isto o Degrau 0 fecha por inteiro: S, Δ, J, S=J∘Δ^{1/2}, KMS-Gibbs
124675  (FiniteTomita.lean) + o fluxo σₜ (aqui). β NÃO entra: ρ genérico.
124676  Sem sorry, sem axiom. Negativo honesto é resultado.
124677  -/
124678  
124679  namespace TGLExt
124680  
124681  open Matrix NormedSpace
124682  open scoped ComplexOrder MatrixOrder
124683  
124684  noncomputable section
124685  
124686  variable {n : Type} [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ)
124687  
124688  /-- O gerador modular: `log ρ` via cálculo funcional real. -/
124689  def logRho : Matrix n n ℂ := cfc Real.log ρ
124690  
124691  /-- `ρ^{it} := exp(it · log ρ)` — o unitário do fluxo modular. -/
124692  def modPow (t : ℝ) : Matrix n n ℂ := exp (((t : ℂ) * Complex.I) • logRho ρ)
124693  
124694  /-- O fluxo modular `σₜ(a) = ρ^{it} a ρ^{-it}`. -/
124695  def sigma (t : ℝ) (a : Matrix n n ℂ) : Matrix n n ℂ :=
124696    modPow ρ t * a * modPow ρ (-t)
124697  
124698  /-! ## O gerador é autoadjunto -/
124699  
124700  theorem logRho_isSelfAdjoint : IsSelfAdjoint (logRho ρ) := cfc_predicate Real.log ρ
124701  
124702  theorem logRho_conjTranspose : (logRho ρ)ᴴ = logRho ρ := logRho_isSelfAdjoint ρ
124703  
124704  /-! ## F1–F2: identidade e lei de grupo -/
124705  
124706  @[simp] theorem modPow_zero : modPow ρ 0 = 1 := by
124707    simp [modPow]
124708  
124709  /-- [KERNEL] LEI DE GRUPO: `ρ^{i(s+t)} = ρ^{is}·ρ^{it}`. -/
124710  theorem modPow_add (s t : ℝ) : modPow ρ (s + t) = modPow ρ s * modPow ρ t := by
124711    unfold modPow
124712    rw [Complex.ofReal_add, add_mul, add_smul]
124713    exact Matrix.exp_add_of_commute _ _
124714      (((Commute.refl (logRho ρ)).smul_left _).smul_right _)
124715  
124716  theorem modPow_mul_neg (t : ℝ) : modPow ρ t * modPow ρ (-t) = 1 := by
124717    rw [← modPow_add, add_neg_cancel, modPow_zero]
124718  
124719  theorem modPow_neg_mul (t : ℝ) : modPow ρ (-t) * modPow ρ t = 1 := by
124720    rw [← modPow_add, neg_add_cancel, modPow_zero]
124721  
124722  /-! ## F3: unitariedade -/
124723  
124724  /-- [KERNEL] `(ρ^{it})ᴴ = ρ^{-it}`: a adjunta do fluxo é o fluxo reverso. -/
124725  theorem modPow_conjTranspose (t : ℝ) : (modPow ρ t)ᴴ = modPow ρ (-t) := by
124726    have hstar : star ((t : ℂ) * Complex.I) = -((t : ℂ) * Complex.I) := by
124727      simp
124728    have hneg : ((-t : ℝ) : ℂ) * Complex.I = -((t : ℂ) * Complex.I) := by
124729      push_cast; ring
124730    unfold modPow
124731    rw [← Matrix.exp_conjTranspose, Matrix.conjTranspose_smul,
124732        logRho_conjTranspose, hstar, hneg]
124733  
124734  /-- [KERNEL] `ρ^{it}` é UNITÁRIO. -/
124735  theorem modPow_mem_unitary (t : ℝ) : modPow ρ t ∈ unitary (Matrix n n ℂ) := by
124736    rw [Unitary.mem_iff]
124737    constructor <;> rw [Matrix.star_eq_conjTranspose, modPow_conjTranspose]
124738    · exact modPow_neg_mul ρ t
124739    · exact modPow_mul_neg ρ t
124740  
124741  /-! ## F4: σₜ é *-automorfismo com lei de grupo -/
124742  
124743  theorem sigma_one (t : ℝ) : sigma ρ t 1 = 1 := by
124744    simp only [sigma, mul_one]; exact modPow_mul_neg ρ t
124745  
124746  /-- [KERNEL] `σₜ` é multiplicativo. -/
124747  theorem sigma_mul (t : ℝ) (a b : Matrix n n ℂ) :
124748      sigma ρ t (a * b) = sigma ρ t a * sigma ρ t b := by
124749    simp only [sigma]
124750    calc modPow ρ t * (a * b) * modPow ρ (-t)
124751        = modPow ρ t * a * ((modPow ρ (-t) * modPow ρ t) * (b * modPow ρ (-t))) := by
124752          rw [modPow_neg_mul, one_mul]; simp only [mul_assoc]
124753      _ = modPow ρ t * a * modPow ρ (-t) * (modPow ρ t * b * modPow ρ (-t)) := by
124754          simp only [mul_assoc]
124755  
124756  /-- [KERNEL] `σₜ` respeita a estrela: *-automorfismo. -/
124757  theorem sigma_conjTranspose (t : ℝ) (a : Matrix n n ℂ) :
124758      sigma ρ t aᴴ = (sigma ρ t a)ᴴ := by
124759    simp only [sigma, conjTranspose_mul, modPow_conjTranspose, neg_neg, mul_assoc]
124760  
124761  /-- [KERNEL] LEI DE GRUPO DO FLUXO: `σₛ∘σₜ = σ_{s+t}`. -/
124762  theorem sigma_sigma (s t : ℝ) (a : Matrix n n ℂ) :
124763      sigma ρ s (sigma ρ t a) = sigma ρ (s + t) a := by
124764    simp only [sigma]
124765    rw [modPow_add, neg_add_rev, modPow_add]
124766    simp only [mul_assoc]
124767  
124768  /-! ## F5: invariância do estado (KMS dinâmico) -/
124769  
124770  theorem rho_comm_logRho : Commute ρ (logRho ρ) := by
124771    unfold logRho
124772    exact ((Commute.refl ρ).cfc_real Real.log).symm
124773  
124774  theorem rho_comm_modPow (t : ℝ) : Commute ρ (modPow ρ t) := by
124775    unfold modPow
124776    exact ((rho_comm_logRho ρ).smul_right _).exp_right
124777  
124778  /-- [KERNEL] INVARIÂNCIA DO ESTADO: `ω(σₜ(a)) = ω(a)` — o estado de Gibbs
124779      é estacionário sob seu próprio fluxo modular (a face dinâmica do KMS
124780      algébrico `gibbs_kms` de FiniteTomita.lean). -/
124781  theorem gibbs_sigma (t : ℝ) (a : Matrix n n ℂ) :
124782      gibbs ρ (sigma ρ t a) = gibbs ρ a := by
124783    have hc : ρ * modPow ρ t = modPow ρ t * ρ := (rho_comm_modPow ρ t).eq
124784    simp only [gibbs, sigma]
124785    rw [← mul_assoc, ← mul_assoc, hc, mul_assoc (modPow ρ t) ρ a,
124786        Matrix.trace_mul_cycle, modPow_neg_mul, one_mul]
124787  
124788  /-! ## F6: ancoragem exp(log ρ) = ρ -/
124789  
124790  section Anchor
124791  open scoped Matrix.Norms.L2Operator
124792  
124793  /-- [KERNEL] ANCORAGEM: `exp(log ρ) = ρ` para ρ positiva-definida —
124794      o gerador logRho é DE FATO o logaritmo de ρ. -/
124795  theorem exp_logRho (hρ : ρ.PosDef) : exp (logRho ρ) = ρ := by
124796    have h : logRho ρ = CFC.log ρ := rfl
124797    rw [h]
124798    exact CFC.exp_log ρ hρ.isStrictlyPositive
124799  
124800  end Anchor
124801  
124802  /-! ## F7: o fluxo fixa o vetor GNS -/
124803  
124804  theorem omega_comm_modPow (t : ℝ) : Commute (Omega ρ) (modPow ρ t) := by
124805    have h1 : Commute ρ (Omega ρ) := by
124806      unfold Omega
124807      rw [CFC.sqrt_eq_cfc]
124808      exact ((Commute.refl ρ).cfc_nnreal NNReal.sqrt).symm
124809    have h2 : Commute (logRho ρ) (Omega ρ) := by
124810      unfold logRho
124811      exact h1.cfc_real Real.log
124812    unfold modPow
124813    exact (h2.symm.smul_right _).exp_right
124814  
124815  /-- [KERNEL] O FLUXO FIXA Ω: `σₜ(Ω) = Ω` — o vetor GNS é o ponto
124816      estacionário do movimento modular (com ΔΩ=Ω e JΩ=Ω, o tripé completo). -/
124817  theorem sigma_omega (t : ℝ) :
124818      modPow ρ t * Omega ρ * modPow ρ (-t) = Omega ρ := by
124819    rw [← (omega_comm_modPow ρ t).eq, mul_assoc, modPow_mul_neg, mul_one]
124820  
124821  end
124822  
124823  end TGLExt
124824  ''',
124825      "TGLExt/NoFullWitness.lean":
124826  r'''import TGLExt.MinimalSolder
124827  
124828  set_option autoImplicit false
124829  set_option linter.unusedSectionVars false
124830  
124831  /-!
124832  # full_witness = False é VERDADEIRO: β proíbe a testemunha estática plena
124833    [TGLExt — v61, a correção semântica decisiva do operador]
124834  
124835  A derivação do operador: "a testemunha não é full porque β_TGL impede que
124836  haja a testemunha full, por causa do vazamento contínuo; a testemunha
124837  verdadeira é Meia-Nat, que não é full — por isso full_witness=False é
124838  VERDADEIRO. O que existe ANTES da testemunha é o hamiltoniano oculto que
124839  gera β (a palavra jurada antes da lei): a existência anterior de β
124840  determina que o vazamento será constante (defasagem); β emerge como única
124841  solução possível GKLS." O especialista tipa: full_witness=False deixa de
124842  ser só estado epistêmico e vira PROPRIEDADE ESTRUTURAL — a testemunha
124843  plena exigiria 𝒱_t = I, logo β|K| = 0, logo K = 0 global: o absoluto
124844  plano, sem contraste, sem física. A testemunha verdadeira é a FRONTEIRA
124845  Meia-Nat: "inteira em identidade, meia em inscrição".
124846  
124847  O QUE ESTA PEDRA PROVA [KERNEL]:
124848  
124849  * ★ `leakage_strictly_loses` — o vazamento é ESTRITO: t,β,gap > 0 ⟹
124850    e^{−tβ·gap} < 1 (o transporte dissipativo perde sempre que há contraste);
124851  * ★ `full_closure_iff_flat` — o fechamento pleno exige o plano:
124852    e^{−tβg} = 1 ⟺ tβg = 0;
124853  * ★ `beta_forbids_full_static_witness` — **O TEOREMA DO
124854    full_witness=False**: β > 0 e gap > 0 ⟹ ¬FullStaticWitness
124855    ("a testemunha não é full porque o Verbo continua");
124856  * ★ `verb_not_identity` — a face matricial: 𝕍 = exp(−tβ•H) com gerador
124857    diagonal de entrada positiva NUNCA é a identidade;
124858  * ★ `leakage_rate_unique` — **β EMERGE COMO SOLUÇÃO ÚNICA** (a face GKLS):
124859    a taxa do semigrupo de defasagem é univocamente determinada (que a taxa
124860    observada seja β = α√e é a identificação de RUNTIME);
124861  * ★ `canonical_witness_is_not_full` — a combinação canônica: a testemunha
124862    NÃO é plena (β proíbe) E é Meia-Nat de fronteira (faces ½, composição
124863    v59): "não é metade do Um; é o Um inteiro testemunhado por uma de suas
124864    duas faces".
124865  
124866  VOCABULÁRIO (executado no runtime): a flag epistêmica
124867  `full_TGL_witness_constructed=False` fica INALTERADA e ganha as irmãs
124868  ontológicas `full_static_witness_exists=False` (TEOREMA, esta pedra),
124869  `intrinsically_boundary_witness=True`, `half_nat_witness_is_canonical=True`,
124870  `continuous_leakage_forbids_full_closure=True`. O "hamiltoniano oculto
124871  anterior à testemunha" é [ONTO] registrado; a âncora de kernel é o trio
124872  (perda estrita, fechamento⟺plano, taxa única). β JAMAIS literal. Sem
124873  sorry, sem axiom. Negativo honesto é resultado — e ESTE negativo é o
124874  resultado central: a não-plenitude da testemunha é a vida do sistema.
124875  -/
124876  
124877  namespace TGLExt
124878  
124879  open Matrix
124880  
124881  noncomputable section
124882  
124883  /-- a TESTEMUNHA ESTÁTICA PLENA: um transporte que fixa TUDO em todo tempo
124884      (o que uma testemunha "full" exigiria — e que β > 0 proíbe). -/
124885  def FullStaticWitness {M : Type} (T : ℝ → M → M) : Prop :=
124886    ∀ (t : ℝ) (x : M), T t x = x
124887  
124888  /-- [KERNEL] ★ O VAZAMENTO É ESTRITO: com contraste (gap > 0) e β > 0, o
124889      fator de defasagem é ESTRITAMENTE menor que 1 — o transporte perde
124890      sempre; o fechamento pleno é impossível. -/
124891  theorem leakage_strictly_loses {t β g : ℝ} (ht : 0 < t) (hβ : 0 < β)
124892      (hg : 0 < g) : Real.exp (-(t * β * g)) < 1 := by
124893    have hneg : -(t * β * g) < 0 := by
124894      have := mul_pos (mul_pos ht hβ) hg
124895      linarith
124896    have h := Real.exp_lt_exp.mpr hneg
124897    rwa [Real.exp_zero] at h
124898  
124899  /-- [KERNEL] ★ O FECHAMENTO PLENO EXIGE O PLANO: `e^{−tβg} = 1 ⟺ tβg = 0`
124900      — só na ausência total de contraste (ou de tempo, ou de β) o transporte
124901      fecha; a física observada (β > 0, gap > 0) mantém a passagem aberta. -/
124902  theorem full_closure_iff_flat (t β g : ℝ) :
124903      Real.exp (-(t * β * g)) = 1 ↔ t * β * g = 0 := by
124904    constructor
124905    · intro h
124906      have h0 : Real.exp (-(t * β * g)) = Real.exp 0 := by
124907        rw [h, Real.exp_zero]
124908      have hinj := Real.exp_injective h0
124909      linarith
124910    · intro h
124911      rw [h, neg_zero, Real.exp_zero]
124912  
124913  /-- [KERNEL] ★ O TEOREMA DO full_witness = False: β > 0 e contraste > 0
124914      PROÍBEM a testemunha estática plena — o transporte dissipativo não fixa
124915      tudo ("a testemunha não é full porque o Verbo continua"). -/
124916  theorem beta_forbids_full_static_witness {β g : ℝ} (hβ : 0 < β) (hg : 0 < g) :
124917      ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x) := by
124918    intro hfull
124919    have h1 := hfull 1 1
124920    simp only [mul_one] at h1
124921    have hlt := leakage_strictly_loses one_pos hβ hg
124922    rw [h1] at hlt
124923    exact lt_irrefl 1 hlt
124924  
124925  /-- [KERNEL] ★ a face matricial: o Verbo `𝕍 = exp(−tβ•H)` com gerador
124926      diagonal de entrada positiva NUNCA é a identidade — o vazamento é
124927      visível na própria matriz do transporte. -/
124928  theorem verb_not_identity {n : Type} [Fintype n] [DecidableEq n]
124929      (d : n → ℝ) (i₀ : n) (hd : 0 < d i₀) {t β : ℝ} (ht : 0 < t) (hβ : 0 < β) :
124930      NormedSpace.exp ((-(t * β)) • Matrix.diagonal d) ≠ (1 : Matrix n n ℝ) := by
124931    intro h
124932    have hsm : (-(t * β)) • Matrix.diagonal d
124933        = Matrix.diagonal (fun i => -(t * β) * d i) := by
124934      ext i j
124935      by_cases hij : i = j
124936      · subst hij
124937        simp [Matrix.smul_apply, Matrix.diagonal_apply_eq, smul_eq_mul]
124938      · simp [Matrix.smul_apply, Matrix.diagonal_apply_ne _ hij, hij]
124939    rw [hsm, Matrix.exp_diagonal] at h
124940    have hent := congrFun (congrFun h i₀) i₀
124941    rw [Matrix.diagonal_apply_eq, Matrix.one_apply_eq] at hent
124942    rw [Pi.coe_exp] at hent
124943    have hre : Real.exp (-(t * β) * d i₀) = 1 := by
124944      rw [Real.exp_eq_exp_ℝ]
124945      exact hent
124946    have hneg : -(t * β) * d i₀ < 0 := by
124947      have := mul_pos (mul_pos ht hβ) hd
124948      rw [neg_mul]
124949      linarith
124950    have hlt : Real.exp (-(t * β) * d i₀) < 1 := by
124951      have h2 := Real.exp_lt_exp.mpr hneg
124952      rwa [Real.exp_zero] at h2
124953    rw [hre] at hlt
124954    exact lt_irrefl 1 hlt
124955  
124956  /-- [KERNEL] ★ β EMERGE COMO SOLUÇÃO ÚNICA (a face GKLS): a taxa do
124957      semigrupo de defasagem é UNIVOCAMENTE determinada pelo próprio
124958      semigrupo — dois β's com a mesma defasagem são iguais. (Que a taxa
124959      observada seja β = α√e é a identificação de runtime, jamais daqui.) -/
124960  theorem leakage_rate_unique {b₁ b₂ : ℝ}
124961      (h : ∀ t : ℝ, Real.exp (-(t * b₁)) = Real.exp (-(t * b₂))) : b₁ = b₂ := by
124962    have h1 := Real.exp_injective (h 1)
124963    simp only [one_mul] at h1
124964    linarith
124965  
124966  /-- [KERNEL] ★ A COMBINAÇÃO CANÔNICA: a testemunha canônica NÃO é plena
124967      (β > 0 proíbe o fechamento) E é Meia-Nat de fronteira (as duas faces
124968      pesam ½ cada — v59): "inteira em identidade, meia em inscrição". -/
124969  theorem canonical_witness_is_not_full {β g : ℝ} (hβ : 0 < β) (hg : 0 < g)
124970      {n : Type} [Fintype n] [DecidableEq n] [Nonempty n]
124971      {Γ : Matrix n n ℂ} (hΓ : Γ.trace = 0) :
124972      ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x) ∧
124973      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 + Γ)) = 1 / 2 ∧
124974      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 - Γ)) = 1 / 2 :=
124975    ⟨beta_forbids_full_static_witness hβ hg,
124976     (absolute_faces_half hΓ).1, (absolute_faces_half hΓ).2⟩
124977  
124978  end
124979  
124980  end TGLExt
124981  ''',
124982      "TGLExt/PPIndex.lean":
124983  r'''import TGLExt.CondExpect
124984  
124985  set_option autoImplicit false
124986  
124987  /-!
124988  # O índice de Pimsner–Popa de `Mₙ(ℂ)`   [TGLExt — Degrau 2]
124989  
124990  A COTA DE PIMSNER–POPA para as duas esperanças condicionais canônicas de
124991  `Mₙ(ℂ)` (`trExpect`, sobre os escalares; `diagExpect`, sobre a MASA
124992  diagonal), com otimalidade e o ÍNDICE COMPUTADO:
124993  
124994  * (P1) DOMINÂNCIA DO TRAÇO: `x ⪰ 0 ⟹ (Tr x)·1 − x ⪰ 0` — nenhum estado
124995    excede seu peso total (decomposição rank-um + Cauchy–Schwarz);
124996  * (P2) COTA DA MASA: `x ⪰ 0 ⟹ n·E_D(x) − x ⪰ 0` — Cauchy–Schwarz com
124997    peso `n` (`sq_sum_le_card_mul_sum_sq`);
124998  * (P3) OTIMALIDADE: para todo `c > 1/n` existe testemunha psd que refuta a
124999    cota — para `E_ℂ` a matriz unidade `E_{i₀i₀}`, para `E_D` a matriz de
125000    uns `J = vecMulVec 1 1`;
125001  * (P4) `IsGreatest {c | IsPPBound E c} (1/n)` para ambas as esperanças,
125002    `ppBest = 1/n` via `IsGreatest.csSup_eq`, e o índice
125003    `ppIndex = 1/ppBest = n` — o índice de Pimsner–Popa das inclusões
125004    `ℂ ⊆ Mₙ(ℂ)` e `D ⊆ Mₙ(ℂ)` em dimensão finita.
125005  
125006  Espelha `TGL.NameIndex` do kernel da casa (`ppBest = sSup`,
125007  `ppIndex = 1/ppBest`, otimalidade por `IsGreatest`) em versão concreta
125008  matricial, sem acoplar os projetos Lake. β NÃO entra: infraestrutura pura.
125009  Sem sorry, sem axiom. Negativo honesto é resultado.
125010  -/
125011  
125012  namespace TGLExt
125013  
125014  open Matrix
125015  open scoped ComplexOrder
125016  
125017  noncomputable section
125018  
125019  variable {n : Type} [Fintype n] [DecidableEq n]
125020  
125021  /-! ## Auxiliares: valores quadráticos e Cauchy–Schwarz real -/
125022  
125023  omit [DecidableEq n] in
125024  /-- `⟨y,y⟩ = Σᵢ |yᵢ|²` como coerção real. -/
125025  theorem star_dotProduct_self (y : n → ℂ) :
125026      star y ⬝ᵥ y = ((∑ i, Complex.normSq (y i) : ℝ) : ℂ) := by
125027    push_cast
125028    simp only [dotProduct, Pi.star_apply, Complex.star_def]
125029    exact Finset.sum_congr rfl fun i _ => Complex.normSq_eq_conj_mul_self.symm
125030  
125031  omit [DecidableEq n] in
125032  /-- A conjugação troca a ordem do produto escalar: `⟨w,y⟩ = ⟨y,w⟩*`. -/
125033  theorem star_dotProduct_rev (w y : n → ℂ) :
125034      star w ⬝ᵥ y = star (star y ⬝ᵥ w) := by
125035    simp only [dotProduct, star_sum, star_mul, star_star, Pi.star_apply]
125036  
125037  omit [DecidableEq n] in
125038  /-- [KERNEL] O valor quadrático do projetor rank-um: `⟨y, w w⋆ y⟩ = |⟨y,w⟩|²`. -/
125039  theorem star_dotProduct_vecMulVec_mulVec (w y : n → ℂ) :
125040      star y ⬝ᵥ (vecMulVec w (star w) *ᵥ y)
125041        = ((Complex.normSq (star y ⬝ᵥ w) : ℝ) : ℂ) := by
125042    rw [vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul,
125043      star_dotProduct_rev, Complex.star_def, ← Complex.normSq_eq_conj_mul_self]
125044  
125045  /-- O valor quadrático da parte diagonal de `w w⋆`. -/
125046  theorem star_dotProduct_diagonal_normSq_mulVec (w y : n → ℂ) :
125047      star y ⬝ᵥ (diagonal (fun i => ((Complex.normSq (w i) : ℝ) : ℂ)) *ᵥ y)
125048        = ((∑ i, Complex.normSq (w i) * Complex.normSq (y i) : ℝ) : ℂ) := by
125049    push_cast
125050    simp only [dotProduct, mulVec_diagonal, Pi.star_apply, Complex.star_def]
125051    refine Finset.sum_congr rfl fun i _ => ?_
125052    rw [mul_comm ((starRingEnd ℂ) (y i)), mul_assoc, Complex.mul_conj]
125053  
125054  omit [DecidableEq n] in
125055  /-- A desigualdade triangular do produto escalar, termo a termo. -/
125056  theorem norm_star_dotProduct_le (y w : n → ℂ) :
125057      ‖star y ⬝ᵥ w‖ ≤ ∑ i, ‖w i‖ * ‖y i‖ := by
125058    simp only [dotProduct, Pi.star_apply]
125059    refine (norm_sum_le _ _).trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
125060    rw [norm_mul, norm_star, mul_comm]
125061  
125062  omit [DecidableEq n] in
125063  /-- [KERNEL] CAUCHY–SCHWARZ: `|⟨y,w⟩|² ≤ ‖w‖²·‖y‖²` (forma real, por somas). -/
125064  theorem normSq_star_dotProduct_le (y w : n → ℂ) :
125065      Complex.normSq (star y ⬝ᵥ w)
125066        ≤ (∑ i, Complex.normSq (w i)) * ∑ i, Complex.normSq (y i) := by
125067    have h1 := norm_star_dotProduct_le y w
125068    have h2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
125069      (fun i => ‖w i‖) (fun i => ‖y i‖)
125070    have h3 : ‖star y ⬝ᵥ w‖ ^ 2 ≤ (∑ i, ‖w i‖ * ‖y i‖) ^ 2 :=
125071      pow_le_pow_left₀ (norm_nonneg _) h1 2
125072    calc Complex.normSq (star y ⬝ᵥ w)
125073        = ‖star y ⬝ᵥ w‖ ^ 2 := Complex.normSq_eq_norm_sq _
125074      _ ≤ (∑ i, ‖w i‖ * ‖y i‖) ^ 2 := h3
125075      _ ≤ (∑ i, ‖w i‖ ^ 2) * ∑ i, ‖y i‖ ^ 2 := h2
125076      _ = (∑ i, Complex.normSq (w i)) * ∑ i, Complex.normSq (y i) := by
125077          simp only [Complex.normSq_eq_norm_sq]
125078  
125079  omit [DecidableEq n] in
125080  /-- [KERNEL] CAUCHY–SCHWARZ com peso `n` — a forma exata da cota da MASA:
125081      `|⟨y,w⟩|² ≤ n·Σᵢ |wᵢ|²|yᵢ|²`. -/
125082  theorem normSq_star_dotProduct_le_card (y w : n → ℂ) :
125083      Complex.normSq (star y ⬝ᵥ w)
125084        ≤ (Fintype.card n : ℝ) * ∑ i, Complex.normSq (w i) * Complex.normSq (y i) := by
125085    have h1 := norm_star_dotProduct_le y w
125086    have h2 : (∑ i, ‖w i‖ * ‖y i‖) ^ 2
125087        ≤ (Fintype.card n : ℝ) * ∑ i, (‖w i‖ * ‖y i‖) ^ 2 := by
125088      simpa using sq_sum_le_card_mul_sum_sq
125089        (s := (Finset.univ : Finset n)) (f := fun i => ‖w i‖ * ‖y i‖)
125090    have h3 : ‖star y ⬝ᵥ w‖ ^ 2 ≤ (∑ i, ‖w i‖ * ‖y i‖) ^ 2 :=
125091      pow_le_pow_left₀ (norm_nonneg _) h1 2
125092    calc Complex.normSq (star y ⬝ᵥ w)
125093        = ‖star y ⬝ᵥ w‖ ^ 2 := Complex.normSq_eq_norm_sq _
125094      _ ≤ (∑ i, ‖w i‖ * ‖y i‖) ^ 2 := h3
125095      _ ≤ (Fintype.card n : ℝ) * ∑ i, (‖w i‖ * ‖y i‖) ^ 2 := h2
125096      _ = (Fintype.card n : ℝ) * ∑ i, Complex.normSq (w i) * Complex.normSq (y i) := by
125097          simp only [mul_pow, Complex.normSq_eq_norm_sq]
125098  
125099  /-! ## P1: dominância do traço -/
125100  
125101  /-- [KERNEL] Caso rank-um de P1: `(Tr w w⋆)·1 − w w⋆ ⪰ 0` (Cauchy–Schwarz). -/
125102  theorem trace_smul_one_sub_vecMulVec_posSemidef (w : n → ℂ) :
125103      ((vecMulVec w (star w)).trace • (1 : Matrix n n ℂ)
125104        - vecMulVec w (star w)).PosSemidef := by
125105    have htr : (vecMulVec w (star w)).trace
125106        = ((∑ i, Complex.normSq (w i) : ℝ) : ℂ) := by
125107      rw [trace_vecMulVec]
125108      push_cast
125109      simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.mul_conj]
125110    rw [htr]
125111    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun y => ?_
125112    · have hsc : (0 : ℂ) ≤ ((∑ i, Complex.normSq (w i) : ℝ) : ℂ) := by
125113        rw [Complex.zero_le_real]
125114        exact Finset.sum_nonneg fun i _ => Complex.normSq_nonneg _
125115      exact (Matrix.PosSemidef.one.smul hsc).1.sub
125116        (posSemidef_vecMulVec_self_star w).1
125117    · rw [sub_mulVec, dotProduct_sub, smul_mulVec, one_mulVec, dotProduct_smul,
125118        smul_eq_mul, star_dotProduct_self, star_dotProduct_vecMulVec_mulVec]
125119      have h0 : (0 : ℝ) ≤ (∑ i, Complex.normSq (w i)) * (∑ i, Complex.normSq (y i))
125120          - Complex.normSq (star y ⬝ᵥ w) :=
125121        sub_nonneg.mpr (normSq_star_dotProduct_le y w)
125122      exact_mod_cast h0
125123  
125124  /-- [KERNEL] P1 — DOMINÂNCIA DO TRAÇO: `x ⪰ 0 ⟹ (Tr x)·1 − x ⪰ 0`. Na ordem
125125      de Loewner lê-se `x ≤ (Tr x)·1`: os autovalores de um psd somam ao traço,
125126      logo nenhum deles o excede. Rota rank-um: `x = Σ vₖvₖ⋆` + Cauchy–Schwarz
125127      termo a termo. -/
125128  theorem trace_smul_one_sub_posSemidef {x : Matrix n n ℂ} (hx : x.PosSemidef) :
125129      (x.trace • (1 : Matrix n n ℂ) - x).PosSemidef := by
125130    obtain ⟨m, v, rfl⟩ := posSemidef_iff_eq_sum_vecMulVec.mp hx
125131    rw [trace_sum, Finset.sum_smul, ← Finset.sum_sub_distrib]
125132    exact posSemidef_sum _ fun k _ => trace_smul_one_sub_vecMulVec_posSemidef (v k)
125133  
125134  /-! ## P2: a cota de Pimsner–Popa da MASA diagonal -/
125135  
125136  /-- [KERNEL] Caso rank-um de P2: `n·E_D(w w⋆) − w w⋆ ⪰ 0` — Cauchy–Schwarz
125137      com peso `n` na diagonal. -/
125138  theorem card_smul_diagExpect_sub_vecMulVec_posSemidef (w : n → ℂ) :
125139      ((Fintype.card n : ℂ) • diagExpect (vecMulVec w (star w))
125140        - vecMulVec w (star w)).PosSemidef := by
125141    have hdiag : diagExpect (vecMulVec w (star w))
125142        = diagonal (fun i => ((Complex.normSq (w i) : ℝ) : ℂ)) := by
125143      have hfun : (vecMulVec w (star w)).diag
125144          = fun i => ((Complex.normSq (w i) : ℝ) : ℂ) := by
125145        funext i
125146        simp only [diag_vecMulVec, Pi.mul_apply, Pi.star_apply, Complex.star_def,
125147          Complex.mul_conj]
125148      simp only [diagExpect, hfun]
125149    rw [hdiag]
125150    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun y => ?_
125151    · have hdpsd : (diagonal (fun i => ((Complex.normSq (w i) : ℝ) : ℂ))).PosSemidef :=
125152        posSemidef_diagonal_iff.mpr fun i => by
125153          show (0 : ℂ) ≤ ((Complex.normSq (w i) : ℝ) : ℂ)
125154          rw [Complex.zero_le_real]
125155          exact Complex.normSq_nonneg _
125156      have hcard : (0 : ℂ) ≤ (Fintype.card n : ℂ) := by
125157        exact_mod_cast Nat.zero_le (Fintype.card n)
125158      exact (hdpsd.smul hcard).1.sub (posSemidef_vecMulVec_self_star w).1
125159    · rw [sub_mulVec, dotProduct_sub, smul_mulVec, dotProduct_smul, smul_eq_mul,
125160        star_dotProduct_diagonal_normSq_mulVec, star_dotProduct_vecMulVec_mulVec]
125161      have h0 : (0 : ℝ) ≤ (Fintype.card n : ℝ)
125162            * (∑ i, Complex.normSq (w i) * Complex.normSq (y i))
125163          - Complex.normSq (star y ⬝ᵥ w) :=
125164        sub_nonneg.mpr (normSq_star_dotProduct_le_card y w)
125165      exact_mod_cast h0
125166  
125167  /-- [KERNEL] P2 — A COTA DE PIMSNER–POPA DA MASA: `x ⪰ 0 ⟹ n·E_D(x) − x ⪰ 0`.
125168      A esperança diagonal comprime no máximo por um fator `n`: é a
125169      desigualdade `E(x) ≥ λ·x` com `λ = 1/n`, a assinatura métrica da
125170      inclusão `D ⊆ Mₙ(ℂ)`. -/
125171  theorem card_smul_diagExpect_sub_posSemidef {x : Matrix n n ℂ} (hx : x.PosSemidef) :
125172      ((Fintype.card n : ℂ) • diagExpect x - x).PosSemidef := by
125173    obtain ⟨m, v, rfl⟩ := posSemidef_iff_eq_sum_vecMulVec.mp hx
125174    have hsplit : diagExpect (∑ k, vecMulVec (v k) (star (v k)))
125175        = ∑ k, diagExpect (vecMulVec (v k) (star (v k))) := by
125176      have h := map_sum (eD (n := n)) (fun k => vecMulVec (v k) (star (v k)))
125177        Finset.univ
125178      simp only [eD_apply] at h
125179      exact h
125180    rw [hsplit, Finset.smul_sum, ← Finset.sum_sub_distrib]
125181    exact posSemidef_sum _ fun k _ =>
125182      card_smul_diagExpect_sub_vecMulVec_posSemidef (v k)
125183  
125184  /-! ## P3: otimalidade — testemunhas que refutam qualquer `c > 1/n` -/
125185  
125186  /-- [KERNEL] OTIMALIDADE para `E_ℂ`: se `c > 1/n`, a matriz unidade
125187      `E_{i₀i₀}` é psd mas `E_ℂ(E_{i₀i₀}) − c·E_{i₀i₀}` NÃO é — o valor
125188      quadrático no vetor `e_{i₀}` é `1/n − c < 0`. -/
125189  theorem exists_witness_trExpect [Nonempty n] {c : ℝ}
125190      (hc : 1 / (Fintype.card n : ℝ) < c) :
125191      ∃ w : Matrix n n ℂ, w.PosSemidef ∧ ¬(trExpect w - (c : ℂ) • w).PosSemidef := by
125192    have i0 : n := Classical.arbitrary n
125193    have hstar : star (Pi.single i0 1 : n → ℂ) = (Pi.single i0 1 : n → ℂ) := by
125194      rw [Pi.star_single, star_one]
125195    refine ⟨Matrix.single i0 i0 1, ?_, fun hpsd => ?_⟩
125196    · rw [single_eq_single_vecMulVec_single]
125197      nth_rw 2 [← hstar]
125198      exact posSemidef_vecMulVec_self_star _
125199    · have hval := hpsd.dotProduct_mulVec_nonneg (Pi.single i0 (1 : ℂ))
125200      have hw : Matrix.single i0 i0 (1 : ℂ) *ᵥ Pi.single i0 (1 : ℂ)
125201          = Pi.single i0 (1 : ℂ) := by
125202        rw [single_mulVec_eq]
125203        simp
125204      have htrE : trExpect (Matrix.single i0 i0 (1 : ℂ))
125205          = ((1 : ℂ) / (Fintype.card n : ℂ)) • (1 : Matrix n n ℂ) := by
125206        simp only [trExpect, trace_single_eq_same]
125207      have hcompute : star (Pi.single i0 (1 : ℂ)) ⬝ᵥ
125208          ((trExpect (Matrix.single i0 i0 1) - (c : ℂ) • Matrix.single i0 i0 1)
125209            *ᵥ Pi.single i0 (1 : ℂ))
125210          = ((1 / (Fintype.card n : ℝ) - c : ℝ) : ℂ) := by
125211        rw [hstar, htrE, sub_mulVec, smul_mulVec, smul_mulVec, one_mulVec, hw,
125212          dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_eq_mul,
125213          smul_eq_mul, dotProduct_single, Pi.single_eq_same]
125214        push_cast
125215        ring
125216      rw [hcompute, Complex.zero_le_real] at hval
125217      linarith
125218  
125219  /-- [KERNEL] OTIMALIDADE para `E_D`: se `c > 1/n`, a matriz de uns
125220      `J = vecMulVec 1 1` é psd mas `E_D(J) − c·J` NÃO é — o valor quadrático
125221      no vetor constante `1` é `n·(1 − c·n) < 0`. -/
125222  theorem exists_witness_diagExpect [Nonempty n] {c : ℝ}
125223      (hc : 1 / (Fintype.card n : ℝ) < c) :
125224      ∃ w : Matrix n n ℂ, w.PosSemidef ∧ ¬(diagExpect w - (c : ℂ) • w).PosSemidef := by
125225    have hstar1 : star (1 : n → ℂ) = 1 := star_one _
125226    refine ⟨vecMulVec 1 1, ?_, fun hpsd => ?_⟩
125227    · nth_rw 2 [← hstar1]
125228      exact posSemidef_vecMulVec_self_star _
125229    · have hval := hpsd.dotProduct_mulVec_nonneg (1 : n → ℂ)
125230      have hd : diagExpect (vecMulVec (1 : n → ℂ) 1) = 1 := by
125231        have hfun : (vecMulVec (1 : n → ℂ) 1).diag = 1 := by
125232          funext i
125233          simp only [diag_vecMulVec, Pi.mul_apply, Pi.one_apply, mul_one]
125234        simp only [diagExpect, hfun, diagonal_one']
125235      have hJ : vecMulVec (1 : n → ℂ) 1 *ᵥ (1 : n → ℂ)
125236          = (Fintype.card n : ℂ) • 1 := by
125237        rw [vecMulVec_mulVec, op_smul_eq_smul, one_dotProduct_one]
125238      have hcompute : star (1 : n → ℂ) ⬝ᵥ
125239          ((diagExpect (vecMulVec 1 1) - (c : ℂ) • vecMulVec 1 1) *ᵥ (1 : n → ℂ))
125240          = (((Fintype.card n : ℝ) * (1 - c * (Fintype.card n : ℝ)) : ℝ) : ℂ) := by
125241        rw [hstar1, hd, sub_mulVec, smul_mulVec, hJ, one_mulVec, dotProduct_sub,
125242          dotProduct_smul, dotProduct_smul, one_dotProduct_one, smul_eq_mul,
125243          smul_eq_mul]
125244        push_cast
125245        ring
125246      rw [hcompute, Complex.zero_le_real] at hval
125247      have hcard : (0 : ℝ) < (Fintype.card n : ℝ) := by
125248        exact_mod_cast Fintype.card_pos
125249      have h1 : (1 : ℝ) < c * (Fintype.card n : ℝ) := (div_lt_iff₀ hcard).mp hc
125250      have hneg : (Fintype.card n : ℝ) * (1 - c * (Fintype.card n : ℝ)) < 0 :=
125251        mul_neg_of_pos_of_neg hcard (by linarith)
125252      linarith
125253  
125254  /-! ## P4: `IsGreatest`, `ppBest` e o índice computado -/
125255  
125256  /-- [KERNEL] `c` é COTA DE PIMSNER–POPA de `E` quando `E(x) − c·x ⪰ 0` para
125257      todo `x ⪰ 0` — a desigualdade `E(x) ≥ c·x` de Pimsner–Popa, em versão
125258      concreta matricial (espelha `IsPPLowerBound` do kernel da casa). -/
125259  def IsPPBound (E : Matrix n n ℂ → Matrix n n ℂ) (c : ℝ) : Prop :=
125260    ∀ x : Matrix n n ℂ, x.PosSemidef → (E x - (c : ℂ) • x).PosSemidef
125261  
125262  /-- [KERNEL] `1/n` é cota de Pimsner–Popa de `E_ℂ` (P1 reescalado). -/
125263  theorem isPPBound_trExpect [Nonempty n] :
125264      IsPPBound (trExpect (n := n)) (1 / (Fintype.card n : ℝ)) := by
125265    intro x hx
125266    have key : trExpect x - (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ) • x
125267        = (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ)
125268            • (x.trace • (1 : Matrix n n ℂ) - x) := by
125269      have hsc : (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ)
125270          = 1 / (Fintype.card n : ℂ) := by
125271        push_cast
125272        ring
125273      rw [hsc]
125274      simp only [trExpect, smul_sub, smul_smul]
125275      rw [show x.trace / (Fintype.card n : ℂ)
125276          = 1 / (Fintype.card n : ℂ) * x.trace by ring]
125277    rw [key]
125278    refine (trace_smul_one_sub_posSemidef hx).smul ?_
125279    rw [Complex.zero_le_real]
125280    positivity
125281  
125282  /-- [KERNEL] `1/n` é cota de Pimsner–Popa de `E_D` (P2 reescalado). -/
125283  theorem isPPBound_diagExpect [Nonempty n] :
125284      IsPPBound (diagExpect (n := n)) (1 / (Fintype.card n : ℝ)) := by
125285    intro x hx
125286    have hcard0 : ((Fintype.card n : ℂ)) ≠ 0 :=
125287      Nat.cast_ne_zero.mpr Fintype.card_ne_zero
125288    have key : diagExpect x - (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ) • x
125289        = (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ)
125290            • ((Fintype.card n : ℂ) • diagExpect x - x) := by
125291      have hsc : (((1 / (Fintype.card n : ℝ)) : ℝ) : ℂ)
125292          = 1 / (Fintype.card n : ℂ) := by
125293        push_cast
125294        ring
125295      rw [hsc, smul_sub, smul_smul, one_div, inv_mul_cancel₀ hcard0, one_smul]
125296    rw [key]
125297    refine (card_smul_diagExpect_sub_posSemidef hx).smul ?_
125298    rw [Complex.zero_le_real]
125299    positivity
125300  
125301  /-- Nenhuma cota de `E_ℂ` excede `1/n` (contrapositiva de P3). -/
125302  theorem le_of_isPPBound_trExpect [Nonempty n] {c : ℝ}
125303      (hc : IsPPBound (trExpect (n := n)) c) : c ≤ 1 / (Fintype.card n : ℝ) := by
125304    by_contra hlt
125305    rw [not_le] at hlt
125306    obtain ⟨w, hw, hnot⟩ := exists_witness_trExpect hlt
125307    exact hnot (hc w hw)
125308  
125309  /-- Nenhuma cota de `E_D` excede `1/n` (contrapositiva de P3). -/
125310  theorem le_of_isPPBound_diagExpect [Nonempty n] {c : ℝ}
125311      (hc : IsPPBound (diagExpect (n := n)) c) : c ≤ 1 / (Fintype.card n : ℝ) := by
125312    by_contra hlt
125313    rw [not_le] at hlt
125314    obtain ⟨w, hw, hnot⟩ := exists_witness_diagExpect hlt
125315    exact hnot (hc w hw)
125316  
125317  /-- [KERNEL] `1/n` é a MAIOR cota de Pimsner–Popa de `E_ℂ`. -/
125318  theorem isGreatest_ppBound_trExpect [Nonempty n] :
125319      IsGreatest {c : ℝ | IsPPBound (trExpect (n := n)) c}
125320        (1 / (Fintype.card n : ℝ)) :=
125321    ⟨isPPBound_trExpect, fun _ hc => le_of_isPPBound_trExpect hc⟩
125322  
125323  /-- [KERNEL] `1/n` é a MAIOR cota de Pimsner–Popa de `E_D`. -/
125324  theorem isGreatest_ppBound_diagExpect [Nonempty n] :
125325      IsGreatest {c : ℝ | IsPPBound (diagExpect (n := n)) c}
125326        (1 / (Fintype.card n : ℝ)) :=
125327    ⟨isPPBound_diagExpect, fun _ hc => le_of_isPPBound_diagExpect hc⟩
125328  
125329  variable (n) in
125330  /-- A MELHOR COTA de Pimsner–Popa de `E_ℂ` (espelha `ppBest` do kernel:
125331      supremo do conjunto das cotas). -/
125332  def ppBestTr : ℝ := sSup {c : ℝ | IsPPBound (trExpect (n := n)) c}
125333  
125334  variable (n) in
125335  /-- A MELHOR COTA de Pimsner–Popa de `E_D`. -/
125336  def ppBestDiag : ℝ := sSup {c : ℝ | IsPPBound (diagExpect (n := n)) c}
125337  
125338  /-- [KERNEL] `ppBestTr = 1/n` — via `IsGreatest.csSup_eq`. -/
125339  theorem ppBestTr_eq_one_div_card [Nonempty n] :
125340      ppBestTr n = 1 / (Fintype.card n : ℝ) :=
125341    isGreatest_ppBound_trExpect.csSup_eq
125342  
125343  /-- [KERNEL] `ppBestDiag = 1/n` — via `IsGreatest.csSup_eq`. -/
125344  theorem ppBestDiag_eq_one_div_card [Nonempty n] :
125345      ppBestDiag n = 1 / (Fintype.card n : ℝ) :=
125346    isGreatest_ppBound_diagExpect.csSup_eq
125347  
125348  variable (n) in
125349  /-- O ÍNDICE de Pimsner–Popa de `E_ℂ`: `1/ppBest` (espelha `ppIndex` do
125350      kernel). -/
125351  def ppIndexTr : ℝ := 1 / ppBestTr n
125352  
125353  variable (n) in
125354  /-- O ÍNDICE de Pimsner–Popa de `E_D`: `1/ppBest`. -/
125355  def ppIndexDiag : ℝ := 1 / ppBestDiag n
125356  
125357  /-- [KERNEL] O ÍNDICE COMPUTADO: `[Mₙ(ℂ) : ℂ]_PP = 1/ppBestTr = n`. -/
125358  theorem ppIndexTr_eq_card [Nonempty n] : ppIndexTr n = (Fintype.card n : ℝ) := by
125359    unfold ppIndexTr
125360    rw [ppBestTr_eq_one_div_card, one_div_one_div]
125361  
125362  /-- [KERNEL] O ÍNDICE COMPUTADO: `[Mₙ(ℂ) : D]_PP = 1/ppBestDiag = n` — o
125363      índice da MASA diagonal é a dimensão, o mesmo valor da inclusão escalar:
125364      duas leituras do mesmo `n`. -/
125365  theorem ppIndexDiag_eq_card [Nonempty n] :
125366      ppIndexDiag n = (Fintype.card n : ℝ) := by
125367    unfold ppIndexDiag
125368    rw [ppBestDiag_eq_one_div_card, one_div_one_div]
125369  
125370  end
125371  
125372  end TGLExt
125373  ''',
125374      "TGLExt/PageInformation.lean":
125375  r'''import TGLExt.Ergodicity
125376  
125377  set_option autoImplicit false
125378  set_option linter.unusedSectionVars false
125379  
125380  /-!
125381  # Page e a informação: o balanço da radiação, a conservação unitária e a
125382    perda monotônica do canal   [TGLExt — v50, gate 9]
125383  
125384  O gate: entropia de horizonte, evaporação SEM violar a unitariedade
125385  global, comportamento de Page, e a informação preservada entre
125386  M, C(M) e o canto P_F·C(M)·P_F. O que este arquivo PROVA [KERNEL]:
125387  
125388  * ★ **A RADIAÇÃO SABE EXATAMENTE O QUANTO O BURACO SABE**
125389    (`pure_reductions_trace_eq` + `pure_reductions_balance`): para um
125390    estado global PURO ψ (matriz M retangular via Schmidt), as duas
125391    reduções ρ_A = MMᴴ e ρ_B = MᴴM têm o MESMO traço e a MESMA pureza —
125392    Tr((MMᴴ)²) = Tr((MᴴM)²). É esta simetria que FORÇA a virada de Page:
125393    a entropia da radiação é limitada pelo lado MENOR;
125394  * ★ **UNITÁRIOS GLOBAIS CONSERVAM A INFORMAÇÃO**
125395    (`purity_unitary_invariant`): pureza(UxUᴴ) = pureza(x) — a evolução
125396    global não destrói um bit;
125397  * ★ **O CANAL DISSIPATIVO PERDE PUREZA MONOTONICAMENTE**
125398    (`purityR_eq` + `dephase_purityR_le`): a pureza de Frobenius é a soma
125399    dos |x_ij|², e o dephasing (v43) a NÃO AUMENTA — a irreversibilidade
125400    EFETIVA do canal, coexistindo com a unitariedade global: o mecanismo
125401    exato pelo qual a evaporação parece térmica sem perder informação;
125402  * ★ **A ENTROPIA É MÁXIMA NO ESPELHO** (`entropy_max_at_half` +
125403    `entropy_eq_max_iff_half`): binEntropy(p) ≤ binEntropy(½) com
125404    igualdade SSE p = ½ — o MESMO ponto auto-conjugado da flutuação
125405    máxima (v49): no espelho x = 1−x, a moeda é justa E a ignorância é
125406    plena (máximo = log 2 nats = 1 bit — a distinção inteira; NÃO
125407    confundir com S_∂ = ½ nat, que é outro objeto: a entropia da
125408    fronteira, não da moeda).
125409  
125410  **HONESTIDADE.** Este é o mecanismo algébrico de Page na face finita:
125411  balanço puro, conservação unitária, monotonia do canal, máximo no
125412  espelho. O que NÃO está aqui e segue com estatuto: S_BH = A/4G como
125413  TEOREMA (a casa tem AreaScale [κ=2G, face=G] e S_∂=½ nat; a composição
125414  plena é leitura/futuro); a curva de Page para um MODELO de horizonte
125415  III₁ genuíno (OPEN); o mapa de como a informação atravessa
125416  M → C(M) → canto em regime dinâmico (OPEN). A curva de Page NUMÉRICA
125417  (subida, virada na METADE, descida; S_A = S_B exato) vive no runtime.
125418  β JAMAIS entra aqui. Sem sorry, sem axiom. Negativo honesto é resultado.
125419  -/
125420  
125421  namespace TGLExt
125422  
125423  open Matrix
125424  
125425  noncomputable section
125426  
125427  variable {n : Type} [Fintype n] [DecidableEq n]
125428  variable {a b : Type} [Fintype a] [Fintype b] [DecidableEq a] [DecidableEq b]
125429  
125430  /-! ## A — pureza: o contador de informação -/
125431  
125432  /-- A PUREZA (norma de Frobenius ao quadrado): `pureza(x) = Tr(x·xᴴ)` —
125433      para densidades hermitianas, `Tr(ρ²)`: o contador quadrático de
125434      informação (1 = puro; 1/d = máxima ignorância). -/
125435  def purity (x : Matrix n n ℂ) : ℂ := (x * xᴴ).trace
125436  
125437  /-- [KERNEL] ★ UNITÁRIOS CONSERVAM A INFORMAÇÃO:
125438      `pureza(U·x·Uᴴ) = pureza(x)` — a evolução global não perde um bit. -/
125439  theorem purity_unitary_invariant (U x : Matrix n n ℂ)
125440      (hU : U ∈ unitary (Matrix n n ℂ)) :
125441      purity (U * x * Uᴴ) = purity x := by
125442    have h1 : Uᴴ * U = 1 := by
125443      rw [← Matrix.star_eq_conjTranspose]
125444      exact (Unitary.mem_iff.mp hU).1
125445    unfold purity
125446    have hexp : (U * x * Uᴴ) * (U * x * Uᴴ)ᴴ = U * (x * xᴴ) * Uᴴ := by
125447      simp only [conjTranspose_mul, conjTranspose_conjTranspose, ← mul_assoc]
125448      rw [mul_assoc (U * x) Uᴴ U, h1, mul_one]
125449    rw [hexp, Matrix.trace_mul_cycle, ← mul_assoc, h1, one_mul]
125450  
125451  /-! ## B — o balanço de Schmidt: as duas reduções sabem o mesmo -/
125452  
125453  /-- [KERNEL] O BALANÇO DOS TRAÇOS: `Tr(M·Mᴴ) = Tr(Mᴴ·M)` — as duas
125454      reduções do estado puro têm o mesmo peso total. -/
125455  theorem pure_reductions_trace_eq (M : Matrix a b ℂ) :
125456      (M * Mᴴ).trace = (Mᴴ * M).trace :=
125457    Matrix.trace_mul_comm M Mᴴ
125458  
125459  /-- [KERNEL] ★ O BALANÇO DE PAGE: `Tr((M·Mᴴ)²) = Tr((Mᴴ·M)²)` — as duas
125460      reduções do estado global PURO têm a MESMA pureza (o mesmo espectro
125461      de Schmidt): a radiação sabe EXATAMENTE o quanto o buraco sabe. É
125462      esta simetria que força a virada de Page: S_rad é limitada pelo lado
125463      menor, sobe até a metade e desce. -/
125464  theorem pure_reductions_balance (M : Matrix a b ℂ) :
125465      ((M * Mᴴ) * (M * Mᴴ)).trace = ((Mᴴ * M) * (Mᴴ * M)).trace := by
125466    calc ((M * Mᴴ) * (M * Mᴴ)).trace
125467        = (M * (Mᴴ * M * Mᴴ)).trace := by simp only [Matrix.mul_assoc]
125468      _ = ((Mᴴ * M * Mᴴ) * M).trace := Matrix.trace_mul_comm M _
125469      _ = ((Mᴴ * M) * (Mᴴ * M)).trace := by simp only [Matrix.mul_assoc]
125470  
125471  /-! ## C — o canal perde pureza monotonicamente (a irreversibilidade efetiva) -/
125472  
125473  /-- A PUREZA REAL (soma dos módulos-quadrados das entradas): a forma
125474      entrada-a-entrada da norma de Frobenius². -/
125475  def purityR (x : Matrix n n ℂ) : ℝ :=
125476    ∑ i : n, ∑ j : n, Complex.normSq (x i j)
125477  
125478  /-- [KERNEL] A ponte: `pureza(x) = Σᵢⱼ |xᵢⱼ|²` — o traço de x·xᴴ é a soma
125479      dos módulos-quadrados (a forma de Frobenius da casa). -/
125480  theorem purityR_eq (x : Matrix n n ℂ) : purity x = (purityR x : ℂ) := by
125481    unfold purity purityR
125482    rw [Matrix.trace]
125483    push_cast
125484    refine Finset.sum_congr rfl fun i _ => ?_
125485    simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.conjTranspose_apply]
125486    refine Finset.sum_congr rfl fun j _ => ?_
125487    rw [Complex.star_def, Complex.mul_conj]
125488  
125489  /-- [KERNEL] ★ O CANAL PERDE PUREZA: para taxas e tempo não-negativos,
125490      `pureza(D_t(x)) ≤ pureza(x)` — o dephasing (v43) NUNCA cria
125491      informação: a irreversibilidade EFETIVA do canal, que coexiste com a
125492      conservação unitária global (`purity_unitary_invariant`) — o
125493      mecanismo de Page: térmico por fora, unitário por dentro. -/
125494  theorem dephase_purityR_le (g : n → n → ℝ) (t : ℝ) (ht : 0 ≤ t)
125495      (hg : ∀ i j, 0 ≤ g i j) (x : Matrix n n ℂ) :
125496      purityR (dephase g t x) ≤ purityR x := by
125497    unfold purityR
125498    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
125499    have hentry : dephase g t x i j = (Real.exp (-(t * g i j)) : ℂ) * x i j := rfl
125500    rw [hentry, Complex.normSq_mul]
125501    have h1 : Complex.normSq ((Real.exp (-(t * g i j)) : ℂ))
125502        = Real.exp (-(t * g i j)) ^ 2 := by
125503      rw [Complex.normSq_ofReal, sq]
125504    rw [h1]
125505    have h2 : Real.exp (-(t * g i j)) ≤ 1 := by
125506      rw [Real.exp_le_one_iff]
125507      have := mul_nonneg ht (hg i j)
125508      linarith
125509    have h3 : 0 < Real.exp (-(t * g i j)) := Real.exp_pos _
125510    have h4 : Real.exp (-(t * g i j)) ^ 2 ≤ 1 := by nlinarith
125511    nlinarith [Complex.normSq_nonneg (x i j)]
125512  
125513  /-! ## D — a entropia é máxima no espelho (o mesmo ½ da flutuação) -/
125514  
125515  /-- [KERNEL] ★ A ENTROPIA BINÁRIA É MÁXIMA NA MEIA: `H(p) ≤ H(½)` — a
125516      ignorância é plena exatamente no ponto auto-conjugado (o MESMO ½ da
125517      flutuação máxima, v49). O valor é log 2 nats = 1 bit: a distinção
125518      inteira. -/
125519  theorem entropy_max_at_half (p : ℝ) :
125520      Real.binEntropy p ≤ Real.binEntropy 2⁻¹ := by
125521    have h : Real.binEntropy 2⁻¹ = Real.log 2 := by simp
125522    rw [h]
125523    exact Real.binEntropy_le_log_two
125524  
125525  /-- [KERNEL] ★ E SOMENTE NA MEIA: `H(p) = H(½) ⟺ p = ½` — o máximo da
125526      entropia caracteriza o espelho x = 1−x, como o máximo da flutuação
125527      (v49): duas leis, o mesmo ponto fixo. -/
125528  theorem entropy_eq_max_iff_half (p : ℝ) :
125529      Real.binEntropy p = Real.binEntropy 2⁻¹ ↔ p = 2⁻¹ := by
125530    have h : Real.binEntropy 2⁻¹ = Real.log 2 := by simp
125531    rw [h]
125532    exact Real.binEntropy_eq_log_two
125533  
125534  end
125535  
125536  end TGLExt
125537  ''',
125538      "TGLExt/PsiEmergence.lean":
125539  r'''import Mathlib
125540  import TGLExt.FiniteGNSNoCompletion
125541  import TGLExt.HilbertHome
125542  
125543  set_option autoImplicit false
````
