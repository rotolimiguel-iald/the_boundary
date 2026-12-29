<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 90 de 484 · reading edition, part 90 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 121.054 a 122.531 do um.py; bytes [7026750, 7096399) da fonte (o original exato desta faixa: `curl -L -r 7026750-7096398 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0089.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0091.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0090.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
121054        (∫ κ : ℝ, 2 * phi0sq κ) = 2 := by
121055    constructor
121056    · exact phi0sq_integrable.const_mul 2
121057    · rw [MeasureTheory.integral_const_mul, zero_mode_weight_is_one]
121058      norm_num
121059  
121060  /-- [KERNEL] ★ o núcleo do resolvente ∈ L² (Resposta 9/F1c, insumo 2):
121061      (ξ²+5/4)⁻¹ é integrável (comparação com (1+ξ²)⁻¹). Com o insumo 1,
121062      M_{√V}(H₊+1)^{−1/2} é Hilbert–Schmidt [KNOWN, operatorial] ⟹ V é
121063      relativamente τ̃-compacto no canto amplificado. -/
121064  theorem resolvent_kernel_is_L2 :
121065      MeasureTheory.Integrable (fun ξ : ℝ => (ξ ^ 2 + 5 / 4)⁻¹) := by
121066    apply MeasureTheory.Integrable.mono integrable_inv_one_add_sq
121067    · apply Continuous.aestronglyMeasurable
121068      apply Continuous.inv₀
121069      · exact (continuous_pow 2).add continuous_const
121070      · intro x
121071        positivity
121072    · refine MeasureTheory.ae_of_all _ (fun x => ?_)
121073      rw [Real.norm_eq_abs, Real.norm_eq_abs,
121074        abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]
121075      have h1 : (0:ℝ) < 1 + x ^ 2 := by positivity
121076      have h2 : (1:ℝ) + x ^ 2 ≤ x ^ 2 + 5 / 4 := by nlinarith
121077      gcongr
121078  
121079  /- ═══════ 6. O TEOREMA MESTRE COMPOSTO ═══════ -/
121080  
121081  /-- [KERNEL] ★★★ A EMERGÊNCIA REDUZIDA ÀS HIPÓTESES NOMEADAS (o teorema
121082      mestre da Resposta 9, face composta): dado H1 (o certificado nível 4
121083      SusyRelativeData — o gap interno relativo dos Three Locks: a face
121084      MIGUEL) e H2 (o four-frame E invertível: a face CARTAN), seguem
121085      (1) 0 < τ(ker) < ∞ [Breuer]; (2) τ(ker)/τ(ker) = 1 [o Nome pesa 1];
121086      (3) coframe DUAL e métrica soldada com assinatura de Lorentz. A face
121087      EINSTEIN (H3, primeira lei modular/Clausius) está em kernel desde a
121088      v51 (ModularFirstLaw) e compõe no runtime. Lean prova
121089      H1 ∧ H2 ∧ H3 ⟹ E — NÃO que a natureza realiza H1–H3: a construção
121090      concreta deve provar as hipóteses; a natureza decide a teoria. -/
121091  theorem emergence_reduced_to_named_hypotheses
121092      {L : Type} [Lattice L] [BoundedOrder L] {T : SubadditiveTraceData L}
121093      (S : SusyRelativeData L T)
121094      (E : Matrix (Fin 4) (Fin 4) ℝ) (hE : IsUnit E.det) :
121095      (0 < T.tau S.ker ∧ T.tau S.ker < ⊤) ∧
121096        T.tau S.ker / T.tau S.ker = 1 ∧
121097        (E⁻¹ * E = 1 ∧ LorentzByCongruence (solderMetric4 E⁻¹)) := by
121098    refine ⟨susy_relative_gives_breuer S, ?_,
121099      four_frame_gives_lorentz_metric E hE⟩
121100    exact breuer_weight_normalizes_name S.toBreuerGapData
121101  
121102  end
121103  
121104  end TGLExt
121105  ''',
121106      "TGLExt/Ergodicity.lean":
121107  r'''import TGLExt.Cocycle
121108  
121109  set_option autoImplicit false
121110  
121111  /-!
121112  # T1 na face finita: dephasing ergódico → esperança diagonal
121113    [TGLExt — a sombra finita da ergodicidade]
121114  
121115  HONESTIDADE. Este arquivo é a SOMBRA FINITA da ergodicidade (v11 da casa:
121116  `T_t → E_0`, setor fixo = centralizador, o traço emerge). O que fica
121117  provado [KERNEL], com estados e taxas GENÉRICOS:
121118  
121119  * (G0) FIXO PELO FLUXO: `Commute ρ x → σₜ(x) = x` — quem comuta com o
121120    estado é estacionário sob o fluxo modular;
121121  * (G1) O CENTRALIZADOR DA DIAGONAL NÃO-DEGENERADA: `log ρ_D`, `ρ_D^{it}`
121122    e `σₜ` de `ρ_D = diag(d)` em forma fechada, e o IFF ALGÉBRICO
121123    `(∀ t, σₜ(x) = x) ↔ x = E_D(x)` — o setor fixo do fluxo É o
121124    centralizador (sem derivadas: o golpe é `t★ = π/(log dᵢ − log dⱼ)`,
121125    `e^{iπ} = −1`);
121126  * (G2) O TRAÇO EMERGE NO CENTRALIZADOR: `ω(x·y) = ω(y·x)` para `x` que
121127    comuta com `ρ` — o selo tracial do setor fixo vira teorema;
121128  * (G3) O SEMIGRUPO DE DEPHASING E A CONVERGÊNCIA ERGÓDICA:
121129    `(T_t x)ᵢⱼ = e^{−t·g i j}·xᵢⱼ` é semigrupo (`T_0 = id`,
121130    `T_{s+t} = T_s ∘ T_t`), fixa a diagonal, PRESERVA a diagonal, e
121131    `T_t(x) → E_D(x)` em `t → ∞` — o TEOREMA ERGÓDICO COM LIMITE; com
121132    `g := modularGap d = |log dᵢ − log dⱼ|` fecha a LIGAÇÃO MODULAR.
121133  
121134  O que NÃO está aqui (e SEGUE onde está): o MIXING FORTE contínuo sob a
121135  classe de Davies (N3) e a ergodicidade III₁ genuína (GLOBAL_LIFT) — o
121136  teorema aberto do programa; a subordinação Poisson–Cauchy segue
121137  certificada FORA do kernel. β JAMAIS entra no Lean: as taxas `g` são
121138  GENÉRICAS — a taxa física `β·|log λᵢ − log λⱼ|` (classe de Davies) é
121139  leitura de RUNTIME. Sem sorry, sem axiom. Negativo honesto é resultado.
121140  -/
121141  
121142  namespace TGLExt
121143  
121144  open Matrix NormedSpace Filter
121145  
121146  noncomputable section
121147  
121148  variable {n : Type} [Fintype n] [DecidableEq n]
121149  
121150  /-! ## G0 — fixo pelo fluxo: o comutante do estado é estacionário -/
121151  
121152  /-- [KERNEL] FIXO PELO FLUXO: se `x` comuta com `ρ`, então `σₜ(x) = x`
121153      para todo `t` — o comutante do estado é o setor ESTACIONÁRIO do
121154      movimento modular. Rota: `Commute ρ x → Commute (log ρ) x`
121155      (`Commute.cfc_real`) `→ Commute ρ^{it} x` (`smul` + `exp`), e então
121156      `ρ^{it}·x·ρ^{-it} = x·ρ^{it}·ρ^{-it} = x`. -/
121157  theorem sigma_fixed_of_commute (rho x : Matrix n n ℂ) (h : Commute rho x) (t : ℝ) :
121158      sigma rho t x = x := by
121159    have h1 : Commute (logRho rho) x := h.cfc_real Real.log
121160    have h2 : Commute (modPow rho t) x := by
121161      unfold modPow
121162      exact (h1.smul_left ((t : ℂ) * Complex.I)).exp_left
121163    simp only [sigma]
121164    rw [h2.eq, mul_assoc, modPow_mul_neg, mul_one]
121165  
121166  /-! ## G1 — o centralizador da diagonal não-degenerada -/
121167  
121168  /-- O estado diagonal `ρ_D = diag(d)` com pesos reais `d` — o modelo
121169      finito do estado de referência não-degenerado. -/
121170  def rhoD (d : n → ℝ) : Matrix n n ℂ := diagonal fun i => (d i : ℂ)
121171  
121172  section LogDiagonal
121173  
121174  open scoped Matrix.Norms.L2Operator
121175  
121176  /-- Ancoragem exponencial: `exp(diag(log d)) = ρ_D` para pesos positivos
121177      (`Matrix.exp_diagonal` + `Real.exp_log`, entrada a entrada). -/
121178  theorem exp_diagonal_log (d : n → ℝ) (hd : ∀ i, 0 < d i) :
121179      exp (diagonal fun i => (Real.log (d i) : ℂ)) = rhoD d := by
121180    unfold rhoD
121181    rw [Matrix.exp_diagonal]
121182    congr 1
121183    funext i
121184    simp only [Pi.coe_exp]
121185    rw [← Complex.exp_eq_exp_ℂ, ← Complex.ofReal_exp, Real.exp_log (hd i)]
121186  
121187  /-- [KERNEL] (G1a) O GERADOR DA DIAGONAL: `log(ρ_D) = diag(log d)` — o
121188      cálculo funcional contínuo desce à diagonal. Rota inversa por
121189      exponencial: `log(exp D) = D` (`CFC.log_exp`) com `D = diag(log d)`
121190      autoadjunta (entradas reais). -/
121191  theorem logRho_diagonal (d : n → ℝ) (hd : ∀ i, 0 < d i) :
121192      logRho (rhoD d) = diagonal fun i => (Real.log (d i) : ℂ) := by
121193    have hv : IsSelfAdjoint (fun i => (Real.log (d i) : ℂ)) := by
121194      rw [isSelfAdjoint_iff]
121195      funext i
121196      simp
121197    have hsa : IsSelfAdjoint (diagonal fun i => (Real.log (d i) : ℂ)) :=
121198      (isHermitian_diagonal_of_self_adjoint _ hv).isSelfAdjoint
121199    rw [← exp_diagonal_log d hd]
121200    exact CFC.log_exp _ hsa
121201  
121202  end LogDiagonal
121203  
121204  /-- [KERNEL] (G1b) O UNITÁRIO MODULAR DA DIAGONAL:
121205      `ρ_D^{it} = diag(e^{it·log dᵢ})` — o fluxo da diagonal é fase pura,
121206      modo a modo (`exp_diagonal` sobre `logRho_diagonal`). -/
121207  theorem modPow_diagonal (d : n → ℝ) (hd : ∀ i, 0 < d i) (t : ℝ) :
121208      modPow (rhoD d) t
121209        = diagonal fun i => Complex.exp ((t : ℂ) * Complex.I * (Real.log (d i) : ℂ)) := by
121210    unfold modPow
121211    rw [logRho_diagonal d hd, ← diagonal_smul, Matrix.exp_diagonal]
121212    congr 1
121213    funext i
121214    simp only [Pi.coe_exp, Pi.smul_apply, smul_eq_mul, ← Complex.exp_eq_exp_ℂ]
121215  
121216  /-- [KERNEL] (G1c) O FLUXO DA DIAGONAL, ENTRADA A ENTRADA:
121217      `σₜ(x)ᵢⱼ = e^{it(log dᵢ − log dⱼ)}·xᵢⱼ` — cada entrada fora da
121218      diagonal gira com a DIFERENÇA MODULAR dos pesos; a diagonal não gira. -/
121219  theorem sigma_diagonal_apply (d : n → ℝ) (hd : ∀ i, 0 < d i) (t : ℝ)
121220      (x : Matrix n n ℂ) (i j : n) :
121221      sigma (rhoD d) t x i j
121222        = Complex.exp ((t : ℂ) * Complex.I
121223            * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))) * x i j := by
121224    have harg : (t : ℂ) * Complex.I * (Real.log (d i) : ℂ)
121225        + ((-t : ℝ) : ℂ) * Complex.I * (Real.log (d j) : ℂ)
121226        = (t : ℂ) * Complex.I * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ)) := by
121227      push_cast
121228      ring
121229    simp only [sigma, modPow_diagonal d hd, diagonal_mul, mul_diagonal]
121230    rw [mul_right_comm, ← Complex.exp_add, harg]
121231  
121232  /-- [KERNEL] (G1d) O IFF DO CENTRALIZADOR: para a diagonal
121233      NÃO-DEGENERADA (pesos positivos e injetivos), o setor fixo do fluxo
121234      modular é EXATAMENTE a subálgebra diagonal:
121235      `(∀ t, σₜ(x) = x) ↔ x = E_D(x)`.
121236      (⇒) sem derivadas: para `i ≠ j`, `log dᵢ ≠ log dⱼ` (log injetivo em
121237      positivos); em `t★ = π/(log dᵢ − log dⱼ)` o fator vira
121238      `e^{iπ} = −1`, logo `xᵢⱼ = −xᵢⱼ = 0`. (⇐) de G0: a diagonal comuta
121239      com a diagonal. -/
121240  theorem sigma_fixed_iff_diag (d : n → ℝ) (hd : ∀ i, 0 < d i)
121241      (hinj : Function.Injective d) (x : Matrix n n ℂ) :
121242      (∀ t, sigma (rhoD d) t x = x) ↔ x = diagExpect x := by
121243    constructor
121244    · intro h
121245      ext i j
121246      by_cases hij : i = j
121247      · subst hij
121248        simp [diagExpect, diag_apply]
121249      · have hlog : Real.log (d i) ≠ Real.log (d j) := fun hc =>
121250          hij (hinj (Real.log_injOn_pos (Set.mem_Ioi.mpr (hd i))
121251            (Set.mem_Ioi.mpr (hd j)) hc))
121252        have hr : Real.log (d i) - Real.log (d j) ≠ 0 := sub_ne_zero.mpr hlog
121253        have hkey : Complex.exp (((Real.pi / (Real.log (d i) - Real.log (d j)) : ℝ) : ℂ)
121254            * Complex.I * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))) * x i j
121255            = x i j := by
121256          rw [← sigma_diagonal_apply d hd (Real.pi / (Real.log (d i) - Real.log (d j))) x i j]
121257          exact Matrix.ext_iff.mpr (h _) i j
121258        have harg : ((Real.pi / (Real.log (d i) - Real.log (d j)) : ℝ) : ℂ)
121259            * Complex.I * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))
121260            = (Real.pi : ℂ) * Complex.I := by
121261          rw [mul_right_comm, ← Complex.ofReal_sub, ← Complex.ofReal_mul,
121262            div_mul_cancel₀ _ hr]
121263        rw [harg, Complex.exp_pi_mul_I, neg_one_mul] at hkey
121264        have hx0 : x i j = 0 := add_self_eq_zero.mp (neg_eq_iff_add_eq_zero.mp hkey)
121265        rw [hx0]
121266        exact (diagonal_apply_ne _ hij).symm
121267    · intro hx t
121268      rw [hx]
121269      exact sigma_fixed_of_commute _ _ (commute_diagonal _ _) t
121270  
121271  /-! ## G2 — o traço emerge no centralizador -/
121272  
121273  omit [DecidableEq n] in
121274  /-- [KERNEL] (G2) O TRAÇO EMERGE: no centralizador o estado de Gibbs é
121275      TRACIAL — `ω(x·y) = ω(y·x)` sempre que `x` comuta com `ρ`
121276      (`Tr(ρxy) = Tr(xρy) = Tr(ρyx)` pelo ciclo do traço). O selo do setor
121277      fixo vira teorema: sobre o centralizador, ω esquece a modularidade. -/
121278  theorem gibbs_tracial_on_centralizer (rho x y : Matrix n n ℂ) (hx : Commute rho x) :
121279      gibbs rho (x * y) = gibbs rho (y * x) := by
121280    simp only [gibbs]
121281    rw [← mul_assoc, hx.eq, mul_assoc, Matrix.trace_mul_comm, ← mul_assoc]
121282  
121283  /-! ## G3 — o semigrupo de dephasing e a convergência ergódica -/
121284  
121285  /-- O SEMIGRUPO DE DEPHASING com taxas genéricas `g`:
121286      `(T_t x)ᵢⱼ = e^{−t·g i j}·xᵢⱼ` — amortecimento entrada a entrada
121287      (Schur puro; `x` genérico, sem positividade). A taxa FÍSICA da classe
121288      de Davies é `β·|log λᵢ − log λⱼ|`; β é leitura de runtime, JAMAIS
121289      entra aqui. -/
121290  def dephase (g : n → n → ℝ) (t : ℝ) (x : Matrix n n ℂ) : Matrix n n ℂ :=
121291    Matrix.of fun i j => (Real.exp (-(t * g i j)) : ℂ) * x i j
121292  
121293  omit [Fintype n] [DecidableEq n] in
121294  /-- (G3a) `T_0 = id`: em tempo zero nada amorteceu. -/
121295  theorem dephase_zero (g : n → n → ℝ) (x : Matrix n n ℂ) : dephase g 0 x = x := by
121296    ext i j
121297    simp [dephase]
121298  
121299  omit [Fintype n] [DecidableEq n] in
121300  /-- [KERNEL] (G3b) LEI DE SEMIGRUPO: `T_{s+t} = T_s ∘ T_t` — o dephasing
121301      compõe somando tempos (`e^{−(s+t)g} = e^{−sg}·e^{−tg}`). -/
121302  theorem dephase_add (g : n → n → ℝ) (s t : ℝ) (x : Matrix n n ℂ) :
121303      dephase g (s + t) x = dephase g s (dephase g t x) := by
121304    ext i j
121305    have harg : -((s + t) * g i j) = -(s * g i j) + -(t * g i j) := by ring
121306    simp only [dephase, Matrix.of_apply]
121307    rw [harg, Real.exp_add, Complex.ofReal_mul, mul_assoc]
121308  
121309  omit [Fintype n] in
121310  /-- [KERNEL] (G3c) O SETOR FIXO NÃO MOVE: `T_t(E_D(x)) = E_D(x)` — a
121311      diagonal é ponto fixo do dephasing (`g i i = 0` na diagonal;
121312      fora dela já é zero). -/
121313  theorem dephase_fixes_diagonal (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0) (t : ℝ)
121314      (x : Matrix n n ℂ) : dephase g t (diagExpect x) = diagExpect x := by
121315    ext i j
121316    by_cases hij : i = j
121317    · subst hij
121318      simp [dephase, diagExpect, hg0 i, diag_apply]
121319    · simp [dephase, diagExpect, diagonal_apply_ne _ hij]
121320  
121321  omit [Fintype n] in
121322  /-- [KERNEL] (G3d) A DIAGONAL É INVARIANTE: `E_D(T_t(x)) = E_D(x)` — o
121323      dephasing não transporta peso para dentro nem para fora do setor
121324      fixo (compatibilidade `T_t`–`E_D`, a face finita da esperança
121325      condicional invariante). -/
121326  theorem diag_invariant (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0) (t : ℝ)
121327      (x : Matrix n n ℂ) : diagExpect (dephase g t x) = diagExpect x := by
121328    ext i j
121329    by_cases hij : i = j
121330    · subst hij
121331      simp [diagExpect, dephase, hg0 i, diag_apply]
121332    · simp [diagExpect, diagonal_apply_ne _ hij]
121333  
121334  omit [Fintype n] in
121335  /-- [KERNEL] (G3e) O TEOREMA ERGÓDICO COM LIMITE: com taxas positivas
121336      fora da diagonal, `T_t(x) → E_D(x)` quando `t → ∞` — o dephasing
121337      CONVERGE para a esperança condicional diagonal. A sombra finita de
121338      `T_t → E_0` (v11 da casa): decaimento real `e^{−tg} → 0` entrada a
121339      entrada, levado a ℂ por continuidade. -/
121340  theorem dephase_tendsto_expectation (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0)
121341      (hgpos : ∀ i j, i ≠ j → 0 < g i j) (x : Matrix n n ℂ) :
121342      Tendsto (fun t => dephase g t x) atTop (nhds (diagExpect x)) := by
121343    refine tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j => ?_
121344    by_cases hij : i = j
121345    · subst hij
121346      have hconst : (fun t : ℝ => dephase g t x i i) = fun _ => x i i := by
121347        funext t
121348        simp [dephase, hg0 i]
121349      have hdiag : diagExpect x i i = x i i := by
121350        simp [diagExpect, diag_apply]
121351      rw [hconst, hdiag]
121352      exact tendsto_const_nhds
121353    · have hzero : diagExpect x i j = 0 := diagonal_apply_ne _ hij
121354      rw [hzero]
121355      have h1 : Tendsto (fun t : ℝ => t * g i j) atTop atTop :=
121356        Tendsto.atTop_mul_const (hgpos i j hij) tendsto_id
121357      have h2 : Tendsto (fun t : ℝ => Real.exp (-(t * g i j))) atTop (nhds 0) :=
121358        Real.tendsto_exp_neg_atTop_nhds_zero.comp h1
121359      have h3 : Tendsto (fun t : ℝ => (Real.exp (-(t * g i j)) : ℂ)) atTop (nhds 0) := by
121360        simpa using h2.ofReal
121361      simpa [dephase] using h3.mul_const (x i j)
121362  
121363  /-! ## G3f — a ligação modular: a taxa é o gap dos logaritmos -/
121364  
121365  /-- O GAP MODULAR da diagonal: `modularGap d i j = |log dᵢ − log dⱼ|` — a
121366      forma GENÉRICA da taxa de Davies. A taxa física é `β·modularGap`
121367      (reparametrização de runtime; β jamais entra no Lean). -/
121368  def modularGap (d : n → ℝ) (i j : n) : ℝ := |Real.log (d i) - Real.log (d j)|
121369  
121370  omit [Fintype n] [DecidableEq n] in
121371  /-- O gap modular zera na diagonal. -/
121372  theorem modularGap_diag_zero (d : n → ℝ) (i : n) : modularGap d i i = 0 := by
121373    simp [modularGap]
121374  
121375  omit [Fintype n] [DecidableEq n] in
121376  /-- Para pesos positivos e injetivos, o gap modular é POSITIVO fora da
121377      diagonal (log é injetivo em positivos). -/
121378  theorem modularGap_pos (d : n → ℝ) (hd : ∀ i, 0 < d i)
121379      (hinj : Function.Injective d) {i j : n} (hij : i ≠ j) :
121380      0 < modularGap d i j := by
121381    unfold modularGap
121382    rw [abs_pos]
121383    exact sub_ne_zero.mpr fun hc =>
121384      hij (hinj (Real.log_injOn_pos (Set.mem_Ioi.mpr (hd i)) (Set.mem_Ioi.mpr (hd j)) hc))
121385  
121386  omit [Fintype n] in
121387  /-- [KERNEL] (G3f) CONVERGÊNCIA ERGÓDICA MODULAR: com a taxa
121388      `g = modularGap d` da diagonal não-degenerada, o dephasing converge
121389      para a esperança diagonal — G3e com o gap dos logaritmos. A taxa
121390      física da classe de Davies é `β·modularGap` (β = leitura de runtime). -/
121391  theorem ergodic_convergence_modular (d : n → ℝ) (hd : ∀ i, 0 < d i)
121392      (hinj : Function.Injective d) (x : Matrix n n ℂ) :
121393      Tendsto (fun t => dephase (modularGap d) t x) atTop (nhds (diagExpect x)) :=
121394    dephase_tendsto_expectation (modularGap d) (modularGap_diag_zero d)
121395      (fun _ _ hij => modularGap_pos d hd hinj hij) x
121396  
121397  end
121398  
121399  end TGLExt
121400  ''',
121401      "TGLExt/FiniteCrossedProduct.lean":
121402  r'''import TGLExt.Cocycle
121403  
121404  set_option autoImplicit false
121405  set_option linter.unusedSectionVars false
121406  
121407  /-!
121408  # O produto cruzado finito G ⋉ Mₙ e o cociclo dual   [TGLExt — v43]
121409  
121410  O brinquedo do core de Takesaki: a face finita da COVARIÂNCIA ALÉM DOS
121411  UNITÁRIOS INTERNOS — a pedra nomeada pelo §119 para o teorema aberto
121412  GLOBAL_LIFT. Sobre `H = ℂ^{G×n}` realizamos, POR ENTRADAS:
121413  
121414  * `lam g` — os unitários do grupo (representação regular esquerda ⊗ 1),
121415    com lei de grupo, `λ_1 = 1`, `(λ_g)ᴴ = λ_{g⁻¹}` e unitariedade;
121416  * `piRep u a` — o embedding diagonal-torcido `π(a)_{g,h} = δ_{g,h}·α_{g⁻¹}(a)`
121417    de `Mₙ(ℂ)` no produto cruzado, *-monomorfismo unital
121418    (`α_g = Ad(u g)` com `u : G →* unitaryGroup`; em `Mₙ` TODO *-automorfismo
121419    é interno [KNOWN, Skolem–Noether] — a forma é WLOG na sombra finita;
121420    o ponto do produto cruzado é que `λ_g ∉ π(A)`);
121421  * a RELAÇÃO DE COVARIÂNCIA `λ_g·π(a)·λ_gᴴ = π(α_g(a))`;
121422  * a esperança condicional `Ecomp` (compressão bloco-diagonal): fixa `π(A)`,
121423    MATA `λ_g` (g ≠ 1), e `φ̂∘E = φ̂` — o critério de Takesaki
121424    (σ-invariância ⟺ esperança compatível) CONSTRUTIVO na sombra;
121425  * o ESTADO DUAL `φ̂ = gibbs (π ρ)` com `φ̂ = φ∘E` exato
121426    (`gibbs_piRep_dual`, sem fator de normalização);
121427  * o TRANSPORTE MODULAR por π: `log(πρ) = π(log ρ)`, `(πρ)^{it} = π(ρ^{it})`,
121428    `σ^{πρ}_t∘π = π∘σ^ρ_t` (D1) e a NATURALIDADE DUAL do cociclo
121429    `[Dπφ : Dπψ]_t = π([Dφ : Dψ]_t)` (D3);
121430  * ★ o TEOREMA DO PESO DUAL (D2, a lei da pedra — Takesaki Vol. II X.1.17 /
121431    Haagerup 1978, aqui KERNEL na sombra finita):
121432  
121433        `σ^{φ̂}_t(λ_g) = λ_g · π( [D(φ∘α_g) : Dφ]_t )`
121434  
121435    o fluxo modular do estado dual move um unitário DE FORA de `π(A)` e o
121436    desvio é EXATAMENTE o cociclo de Connes do estado transportado — a
121437    covariância do cociclo sob a ação do grupo, além dos internos de `π(A)`;
121438  * a COVARIÂNCIA DO COCICLO sob `λ_g` (`cocycle_covariance_beyond_inner`);
121439  * a AÇÃO DUAL `β_χ = Ad(D_χ)`: fixa `π(A)` ponto a ponto, torce
121440    `λ_g ↦ χ(g)·λ_g`, comuta com o fluxo dual e preserva o estado dual;
121441  * o corolário honesto da DEGENERESCÊNCIA: se `α_g(ρ) = ρ`, a lei colapsa
121442    em `σ^{φ̂}_t(λ_g) = λ_g` — o caso não-trivial EXIGE φ não α-invariante
121443    (o runtime numérico verifica a não-trivialidade; aqui fica o mecanismo).
121444  
121445  **HONESTIDADE.** Isto é a SOMBRA FINITA da maquinaria de pesos duais de
121446  Takesaki. NÃO fecha o GLOBAL_LIFT: III₁ genuína sem projeções minimais,
121447  o core `M ⋊_σ ℝ` com a escala do traço, as hipóteses U/T1/T3 e a ponte
121448  covariância ⟹ `G_μν + Λg_μν = 8πG·𝒫_μν[K_∂]` SEGUEM O TEOREMA ABERTO.
121449  No grupo finito NÃO há escala de traço (não confundir com o core ℝ e o
121450  no-go `dualInvariant_PF_no_go`). PosDef entra só onde o cálculo funcional
121451  exige. β JAMAIS entra: ρ, u, χ genéricos. Sem sorry, sem axiom.
121452  Negativo honesto é resultado.
121453  -/
121454  
121455  namespace TGLExt
121456  
121457  open Matrix NormedSpace
121458  open scoped ComplexOrder MatrixOrder
121459  
121460  noncomputable section
121461  
121462  variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
121463  variable {n : Type} [Fintype n] [DecidableEq n]
121464  
121465  /-! ## A ação α_g = Ad(u g) — interna em Mₙ, WLOG [KNOWN: Skolem–Noether] -/
121466  
121467  variable (u : G →* Matrix.unitaryGroup n ℂ)
121468  
121469  /-- A ação de `G` por *-automorfismos de `Mₙ(ℂ)`: `α_g(a) = (u g)·a·(u g)*`. -/
121470  def alphaAct (g : G) (a : Matrix n n ℂ) : Matrix n n ℂ :=
121471    (u g : Matrix n n ℂ) * a * star ((u g : Matrix n n ℂ))
121472  
121473  /-- [KERNEL] `α` é ação: `α_{xy} = α_x ∘ α_y`. -/
121474  theorem alphaAct_mul (x y : G) (a : Matrix n n ℂ) :
121475      alphaAct u (x * y) a = alphaAct u x (alphaAct u y a) := by
121476    simp only [alphaAct, map_mul, Submonoid.coe_mul, star_mul, mul_assoc]
121477  
121478  /-- [KERNEL] `α_1 = id`. -/
121479  theorem alphaAct_id (a : Matrix n n ℂ) : alphaAct u 1 a = a := by
121480    simp [alphaAct]
121481  
121482  /-- [KERNEL] `α_{g⁻¹} ∘ α_g = id`. -/
121483  theorem alphaAct_inv_cancel (g : G) (a : Matrix n n ℂ) :
121484      alphaAct u g⁻¹ (alphaAct u g a) = a := by
121485    rw [← alphaAct_mul, inv_mul_cancel, alphaAct_id]
121486  
121487  /-- [KERNEL] `α_g` é multiplicativo. -/
121488  theorem alphaAct_matmul (x : G) (a b : Matrix n n ℂ) :
121489      alphaAct u x (a * b) = alphaAct u x a * alphaAct u x b := by
121490    have h : star ((u x : Matrix n n ℂ)) * (u x : Matrix n n ℂ) = 1 :=
121491      Unitary.coe_star_mul_self (u x)
121492    simp only [alphaAct, mul_assoc]
121493    rw [← mul_assoc (star ((u x : Matrix n n ℂ))) ((u x : Matrix n n ℂ)), h, one_mul]
121494  
121495  /-- [KERNEL] `α_g(1) = 1`. -/
121496  theorem alphaAct_one (x : G) : alphaAct u x (1 : Matrix n n ℂ) = 1 := by
121497    simp only [alphaAct, mul_one]
121498    exact Unitary.coe_mul_star_self (u x)
121499  
121500  /-- [KERNEL] `α_g` respeita a estrela. -/
121501  theorem alphaAct_star (x : G) (a : Matrix n n ℂ) :
121502      alphaAct u x (aᴴ) = (alphaAct u x a)ᴴ := by
121503    simp only [alphaAct, ← star_eq_conjTranspose, star_mul, star_star, mul_assoc]
121504  
121505  /-- `α_g` é aditivo. -/
121506  theorem alphaAct_add (x : G) (a b : Matrix n n ℂ) :
121507      alphaAct u x (a + b) = alphaAct u x a + alphaAct u x b := by
121508    simp only [alphaAct, Matrix.mul_add, Matrix.add_mul]
121509  
121510  /-- `α_g` é ℂ-homogêneo. -/
121511  theorem alphaAct_smul (x : G) (c : ℂ) (a : Matrix n n ℂ) :
121512      alphaAct u x (c • a) = c • alphaAct u x a := by
121513    simp only [alphaAct, Matrix.mul_smul, Matrix.smul_mul]
121514  
121515  /-- A coerção do inverso: `↑(u g⁻¹) = (↑(u g))*` — o hom para o grupo
121516      unitário leva inverso em estrela. -/
121517  theorem coe_u_inv (g : G) :
121518      ((u g⁻¹ : Matrix n n ℂ)) = star ((u g : Matrix n n ℂ)) := by
121519    rw [map_inv, ← Unitary.star_eq_inv]
121520    exact Unitary.coe_star
121521  
121522  /-- [KERNEL] `α_g` PRESERVA O TRAÇO (todo automorfismo interno o faz —
121523      é isto que torna a densidade dual bem-definida sem escala). -/
121524  theorem alphaAct_trace (g : G) (a : Matrix n n ℂ) :
121525      (alphaAct u g a).trace = a.trace := by
121526    have h : star ((u g : Matrix n n ℂ)) * ((u g : Matrix n n ℂ)) = 1 :=
121527      Unitary.coe_star_mul_self (u g)
121528    rw [alphaAct, trace_mul_comm, ← mul_assoc, h, one_mul]
121529  
121530  /-- [KERNEL] `α_g` preserva positividade-definida. -/
121531  theorem alphaAct_posDef {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (g : G) :
121532      (alphaAct u g ρ).PosDef := by
121533    have hinj : Function.Injective ((u g : Matrix n n ℂ)).vecMul := by
121534      intro x y hxy
121535      have h2 := congrArg (fun v => Matrix.vecMul v (star ((u g : Matrix n n ℂ)))) hxy
121536      simpa [Matrix.vecMul_vecMul, Unitary.coe_mul_star_self (u g)] using h2
121537    have h := hρ.mul_mul_conjTranspose_same (B := (u g : Matrix n n ℂ)) hinj
121538    simpa [alphaAct, Matrix.star_eq_conjTranspose] using h
121539  
121540  /-- [KERNEL] `α_g` comuta com o fluxo modular: `α_g(ρ^{it}) = (α_g ρ)^{it}`
121541      (a face pequena do transporte — via `modPow_conj` do v42). -/
121542  theorem alphaAct_modPow {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (g : G) (t : ℝ) :
121543      alphaAct u g (modPow ρ t) = modPow (alphaAct u g ρ) t := by
121544    have hV : (u g : Matrix n n ℂ) ∈ unitary (Matrix n n ℂ) := (u g).2
121545    have h := modPow_conj ρ ((u g : Matrix n n ℂ)) hV hρ t
121546    simp only [alphaAct, Matrix.star_eq_conjTranspose]
121547    exact h.symm
121548  
121549  /-- [KERNEL] `α_g` comuta com o cociclo: `α_g([Dφ:Dψ]_t) = [D(α_gφ):D(α_gψ)]_t`
121550      — E6 do v42 relido como equivariância da ação. -/
121551  theorem alphaAct_cocycle {φ ψ : Matrix n n ℂ} (hφ : φ.PosDef) (hψ : ψ.PosDef)
121552      (g : G) (t : ℝ) :
121553      alphaAct u g (cocycle φ ψ t) = cocycle (alphaAct u g φ) (alphaAct u g ψ) t := by
121554    rw [cocycle, alphaAct_matmul, alphaAct_modPow u hφ, alphaAct_modPow u hψ, cocycle]
121555  
121556  /-! ## Os unitários do grupo λ_g (regular esquerda ⊗ 1, por entradas) -/
121557  
121558  /-- `(λ_g)_{(h,i),(k,j)} = δ_{h,g·k}·δ_{i,j}` — a representação regular
121559      esquerda de `G` amplificada por `Mₙ`. -/
121560  def lam (g : G) : Matrix (G × n) (G × n) ℂ :=
121561    Matrix.of fun p q => if p.1 = g * q.1 ∧ p.2 = q.2 then 1 else 0
121562  
121563  @[simp] theorem lam_apply (g : G) (p q : G × n) :
121564      lam g p q = if p.1 = g * q.1 ∧ p.2 = q.2 then 1 else 0 := rfl
121565  
121566  /-- [KERNEL] `λ_1 = 1`. -/
121567  theorem lam_one : lam (G := G) (n := n) 1 = 1 := by
121568    ext p q
121569    simp [lam_apply, Matrix.one_apply, Prod.ext_iff]
121570  
121571  /-- [KERNEL] LEI DE GRUPO: `λ_g·λ_h = λ_{gh}`. -/
121572  theorem lam_mul (g h : G) : lam (n := n) g * lam h = lam (g * h) := by
121573    ext p q
121574    rw [Matrix.mul_apply, Finset.sum_eq_single ((h * q.1, q.2) : G × n)]
121575    · simp [lam_apply, mul_assoc]
121576    · rintro ⟨c, m⟩ - hne
121577      have hc : ¬(c = h * q.1 ∧ m = q.2) := by
121578        rintro ⟨rfl, rfl⟩; exact hne rfl
121579      simp [lam_apply, hc]
121580    · intro habs
121581      exact absurd (Finset.mem_univ _) habs
121582  
121583  /-- [KERNEL] `(λ_g)ᴴ = λ_{g⁻¹}`. -/
121584  theorem lam_conjTranspose (g : G) : (lam (n := n) g)ᴴ = lam g⁻¹ := by
121585    ext p q
121586    have hiff : (q.1 = g * p.1 ∧ q.2 = p.2) ↔ (p.1 = g⁻¹ * q.1 ∧ p.2 = q.2) := by
121587      constructor
121588      · rintro ⟨h1, h2⟩; exact ⟨by rw [h1, inv_mul_cancel_left], h2.symm⟩
121589      · rintro ⟨h1, h2⟩; exact ⟨by rw [h1, mul_inv_cancel_left], h2.symm⟩
121590    simp only [conjTranspose_apply, lam_apply, hiff]
121591    split_ifs <;> simp
121592  
121593  /-- [KERNEL] `λ_g` é UNITÁRIO. -/
121594  theorem lam_mem_unitary (g : G) :
121595      lam (n := n) g ∈ unitary (Matrix (G × n) (G × n) ℂ) := by
121596    constructor
121597    · rw [star_eq_conjTranspose, lam_conjTranspose, lam_mul, inv_mul_cancel, lam_one]
121598    · rw [star_eq_conjTranspose, lam_conjTranspose, lam_mul, mul_inv_cancel, lam_one]
121599  
121600  /-- Multiplicar por `λ_g` à esquerda desloca o índice-linha por `g⁻¹`. -/
121601  theorem lam_mul_apply (g : G) (M : Matrix (G × n) (G × n) ℂ) (p q : G × n) :
121602      (lam (n := n) g * M) p q = M (g⁻¹ * p.1, p.2) q := by
121603    rw [Matrix.mul_apply, Finset.sum_eq_single ((g⁻¹ * p.1, p.2) : G × n)]
121604    · simp [lam_apply]
121605    · rintro ⟨c, m⟩ - hne
121606      have hc : ¬(p.1 = g * c ∧ p.2 = m) := by
121607        rintro ⟨h1, rfl⟩
121608        exact hne (Prod.ext (by rw [h1, inv_mul_cancel_left]) rfl)
121609      simp [lam_apply, hc]
121610    · intro habs
121611      exact absurd (Finset.mem_univ _) habs
121612  
121613  /-- Multiplicar por `λ_g` à direita desloca o índice-coluna por `g`. -/
121614  theorem mul_lam_apply (g : G) (M : Matrix (G × n) (G × n) ℂ) (p q : G × n) :
121615      (M * lam (n := n) g) p q = M p (g * q.1, q.2) := by
121616    rw [Matrix.mul_apply, Finset.sum_eq_single ((g * q.1, q.2) : G × n)]
121617    · simp [lam_apply]
121618    · rintro ⟨c, m⟩ - hne
121619      have hc : ¬(c = g * q.1 ∧ m = q.2) := by
121620        rintro ⟨rfl, rfl⟩; exact hne rfl
121621      simp [lam_apply, hc]
121622    · intro habs
121623      exact absurd (Finset.mem_univ _) habs
121624  
121625  /-! ## O embedding diagonal-torcido π -/
121626  
121627  /-- `π(a)_{(g,i),(h,j)} = δ_{g,h}·(α_{g⁻¹}(a))_{i,j}` — o embedding
121628      regular-covariante de `Mₙ(ℂ)` no produto cruzado. -/
121629  def piRep (a : Matrix n n ℂ) : Matrix (G × n) (G × n) ℂ :=
121630    Matrix.of fun p q => if p.1 = q.1 then alphaAct u p.1⁻¹ a p.2 q.2 else 0
121631  
121632  @[simp] theorem piRep_apply (a : Matrix n n ℂ) (p q : G × n) :
121633      piRep u a p q = if p.1 = q.1 then alphaAct u p.1⁻¹ a p.2 q.2 else 0 := rfl
121634  
121635  /-- [KERNEL] `π` é multiplicativo. -/
121636  theorem piRep_mul (a b : Matrix n n ℂ) :
121637      piRep u (a * b) = piRep u a * piRep u b := by
121638    ext p q
121639    rw [Matrix.mul_apply, Fintype.sum_prod_type, Finset.sum_eq_single p.1]
121640    · simp only [piRep_apply]
121641      rcases eq_or_ne p.1 q.1 with h | h
121642      · simp only [if_pos h, alphaAct_matmul, Matrix.mul_apply, if_true]
121643      · simp [if_neg h]
121644    · intro c _ hc
121645      have : p.1 ≠ c := fun hh => hc hh.symm
121646      simp [piRep_apply, this]
121647    · intro habs
121648      exact absurd (Finset.mem_univ _) habs
121649  
121650  /-- [KERNEL] `π` é unital. -/
121651  theorem piRep_one : piRep u (1 : Matrix n n ℂ) = 1 := by
121652    ext p q
121653    by_cases hg : p.1 = q.1 <;> by_cases hn : p.2 = q.2 <;>
121654      simp [piRep_apply, alphaAct_one, Matrix.one_apply, Prod.ext_iff, hg, hn]
121655  
121656  /-- [KERNEL] `π` respeita a estrela. -/
121657  theorem piRep_star (a : Matrix n n ℂ) :
121658      piRep u (aᴴ) = (piRep u a)ᴴ := by
121659    ext p q
121660    simp only [conjTranspose_apply, piRep_apply, alphaAct_star]
121661    rcases eq_or_ne p.1 q.1 with h | h
121662    · rw [if_pos h, if_pos h.symm, h]
121663    · rw [if_neg h, if_neg (Ne.symm h), star_zero]
121664  
121665  /-- `π(0) = 0`. -/
121666  theorem piRep_zero : piRep u (0 : Matrix n n ℂ) = 0 := by
121667    ext p q
121668    have h0 : ∀ g : G, alphaAct u g (0 : Matrix n n ℂ) = 0 := by
121669      intro g; simp [alphaAct]
121670    simp [piRep_apply, h0]
121671  
121672  /-- `π` é aditivo. -/
121673  theorem piRep_add (a b : Matrix n n ℂ) :
121674      piRep u (a + b) = piRep u a + piRep u b := by
121675    ext p q
121676    simp only [piRep_apply, Matrix.add_apply, alphaAct_add]
121677    split_ifs <;> simp
121678  
121679  /-- `π` é ℂ-homogêneo. -/
121680  theorem piRep_smul (c : ℂ) (a : Matrix n n ℂ) :
121681      piRep u (c • a) = c • piRep u a := by
121682    ext p q
121683    simp only [piRep_apply, Matrix.smul_apply, alphaAct_smul]
121684    split_ifs <;> simp
121685  
121686  /-- [KERNEL] `π` é INJETIVO: o embedding é genuíno (avaliação no bloco
121687      da identidade do grupo). -/
121688  theorem piRep_injective : Function.Injective (piRep (n := n) u) := by
121689    intro a b hab
121690    ext i j
121691    have h := Matrix.ext_iff.mpr hab ((1 : G), i) ((1 : G), j)
121692    simpa [piRep_apply, inv_one, alphaAct_id] using h
121693  
121694  /-! ## A relação de covariância — a gramática do produto cruzado -/
121695  
121696  /-- [KERNEL] A RELAÇÃO DE COVARIÂNCIA: `λ_g·π(a)·λ_gᴴ = π(α_g(a))` —
121697      conjugar pelo unitário do grupo implementa a ação na base. -/
121698  theorem lam_conj_piRep (g : G) (a : Matrix n n ℂ) :
121699      lam (n := n) g * piRep u a * (lam g)ᴴ = piRep u (alphaAct u g a) := by
121700    rw [lam_conjTranspose]
121701    ext p q
121702    rw [mul_lam_apply, lam_mul_apply]
121703    simp only [piRep_apply, mul_right_inj]
121704    rcases eq_or_ne p.1 q.1 with h | h
121705    · rw [if_pos h, if_pos h, _root_.mul_inv_rev, inv_inv, alphaAct_mul]
121706    · rw [if_neg h, if_neg h]
121707  
121708  /-- [KERNEL] Forma de comutação: `λ_g·π(a) = π(α_g(a))·λ_g`. -/
121709  theorem lam_mul_piRep (g : G) (a : Matrix n n ℂ) :
121710      lam (n := n) g * piRep u a = piRep u (alphaAct u g a) * lam g := by
121711    have hu : (lam (n := n) g)ᴴ * lam g = 1 := by
121712      rw [lam_conjTranspose, lam_mul, inv_mul_cancel, lam_one]
121713    calc lam (n := n) g * piRep u a
121714        = lam g * piRep u a * ((lam g)ᴴ * lam g) := by rw [hu, mul_one]
121715      _ = (lam g * piRep u a * (lam g)ᴴ) * lam g := by simp only [mul_assoc]
121716      _ = piRep u (alphaAct u g a) * lam g := by rw [lam_conj_piRep]
121717  
121718  /-- [KERNEL] Forma de comutação simétrica: `π(a)·λ_g = λ_g·π(α_{g⁻¹}(a))`. -/
121719  theorem piRep_mul_lam (g : G) (a : Matrix n n ℂ) :
121720      piRep u a * lam g = lam (n := n) g * piRep u (alphaAct u g⁻¹ a) := by
121721    have h := lam_mul_piRep u g (alphaAct u g⁻¹ a)
121722    rw [← alphaAct_mul, mul_inv_cancel, alphaAct_id] at h
121723    exact h.symm
121724  
121725  /-! ## A esperança condicional E e o estado dual φ̂ = φ∘E -/
121726  
121727  /-- A compressão bloco-diagonal `E(x)_{p,q} = δ_{p.1,q.1}·x_{p,q}` — a
121728      esperança condicional canônica do produto cruzado sobre `π(A)`
121729      (normalização: `E` já é unital; nada a dividir). -/
121730  def Ecomp (x : Matrix (G × n) (G × n) ℂ) : Matrix (G × n) (G × n) ℂ :=
121731    Matrix.of fun p q => if p.1 = q.1 then x p q else 0
121732  
121733  @[simp] theorem Ecomp_apply (x : Matrix (G × n) (G × n) ℂ) (p q : G × n) :
121734      Ecomp x p q = if p.1 = q.1 then x p q else 0 := rfl
121735  
121736  /-- [KERNEL] `E` é idempotente. -/
121737  theorem Ecomp_idem (x : Matrix (G × n) (G × n) ℂ) : Ecomp (Ecomp x) = Ecomp x := by
121738    ext p q
121739    simp only [Ecomp_apply]
121740    split_ifs <;> rfl
121741  
121742  /-- [KERNEL] `E` respeita a estrela. -/
121743  theorem Ecomp_conjTranspose (x : Matrix (G × n) (G × n) ℂ) :
121744      Ecomp (xᴴ) = (Ecomp x)ᴴ := by
121745    ext p q
121746    simp only [Ecomp_apply, conjTranspose_apply]
121747    rcases eq_or_ne p.1 q.1 with h | h
121748    · rw [if_pos h, if_pos h.symm]
121749    · rw [if_neg h, if_neg (Ne.symm h), star_zero]
121750  
121751  /-- [KERNEL] `E` FIXA a álgebra-base: `E∘π = π`. -/
121752  theorem Ecomp_piRep (a : Matrix n n ℂ) : Ecomp (piRep u a) = piRep u a := by
121753    ext p q
121754    simp only [Ecomp_apply, piRep_apply]
121755    split_ifs <;> rfl
121756  
121757  /-- [KERNEL] `E` MATA os unitários não-triviais do grupo: `E(λ_g) = 0`
121758      para `g ≠ 1` — a projeção sobre o setor de fibra nula. -/
121759  theorem Ecomp_lam (g : G) (hg : g ≠ 1) : Ecomp (lam (n := n) g) = 0 := by
121760    ext p q
121761    simp only [Ecomp_apply, lam_apply, Matrix.zero_apply]
121762    rcases eq_or_ne p.1 q.1 with h | h
121763    · rw [if_pos h]
121764      have hcond : ¬(p.1 = g * q.1 ∧ p.2 = q.2) := by
121765        rintro ⟨h1, -⟩
121766        rw [h] at h1
121767        exact hg (mul_eq_right.mp h1.symm)
121768      rw [if_neg hcond]
121769    · rw [if_neg h]
121770  
121771  /-- [KERNEL] O CRITÉRIO DE TAKESAKI, lado do estado: `φ̂∘E = φ̂` — o estado
121772      dual não vê o que a esperança descarta (a densidade `π(ρ)` é
121773      bloco-diagonal). Com D1 (`sigma_piRep`), o par (invariância do fluxo,
121774      esperança compatível) fica CONSTRUTIVO na sombra finita. -/
121775  theorem gibbs_Ecomp (ρ : Matrix n n ℂ) (x : Matrix (G × n) (G × n) ℂ) :
121776      gibbs (piRep u ρ) (Ecomp x) = gibbs (piRep u ρ) x := by
121777    simp only [gibbs, Matrix.trace, Matrix.diag, Matrix.mul_apply, Ecomp_apply,
121778      piRep_apply]
121779    refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
121780    rcases eq_or_ne p.1 q.1 with h | h
121781    · rw [if_pos h, if_pos h.symm]
121782    · rw [if_neg h, zero_mul, zero_mul]
121783  
121784  /-- O bloco diagonal `g` de uma matriz do produto cruzado. -/
121785  def blockAt (g : G) (x : Matrix (G × n) (G × n) ℂ) : Matrix n n ℂ :=
121786    Matrix.of fun i j => x (g, i) (g, j)
121787  
121788  @[simp] theorem blockAt_apply (g : G) (x : Matrix (G × n) (G × n) ℂ) (i j : n) :
121789      blockAt g x i j = x (g, i) (g, j) := rfl
121790  
121791  /-- A esperança condicional DESCIDA a `Mₙ`: `Ê(x) = Σ_g α_g(x_{gg})`
121792      (sem normalização: `Ê(1) = |G|·1`; a normalizada é `Ê/|G|`). -/
121793  def EhatDown (x : Matrix (G × n) (G × n) ℂ) : Matrix n n ℂ :=
121794    ∑ g : G, alphaAct u g (blockAt g x)
121795  
121796  /-- Truque do traço: `Tr(ρ·α_g(b)) = Tr(α_{g⁻¹}(ρ)·b)` — transportar a
121797      ação para a densidade. -/
121798  theorem trace_mul_alphaAct (g : G) (ρ b : Matrix n n ℂ) :
121799      (ρ * alphaAct u g b).trace = (alphaAct u g⁻¹ ρ * b).trace := by
121800    simp only [alphaAct, coe_u_inv, star_star, ← mul_assoc]
121801    rw [trace_mul_comm]
121802    simp only [← mul_assoc]
121803  
121804  /-- [KERNEL] O ESTADO DUAL É `φ∘E`, EXATO: `gibbs(π(ρ), x) = gibbs(ρ, Ê(x))`
121805      — sem fator de normalização; a identidade que faz de `gibbs (π ρ)` o
121806      peso dual de `gibbs ρ` na sombra finita. -/
121807  theorem gibbs_piRep_dual (ρ : Matrix n n ℂ) (x : Matrix (G × n) (G × n) ℂ) :
121808      gibbs (piRep u ρ) x = gibbs ρ (EhatDown u x) := by
121809    have hRHS : gibbs ρ (EhatDown u x)
121810        = ∑ g : G, (alphaAct u g⁻¹ ρ * blockAt g x).trace := by
121811      simp only [gibbs, EhatDown, Matrix.mul_sum, Matrix.trace_sum]
121812      exact Finset.sum_congr rfl fun g _ => trace_mul_alphaAct u g ρ (blockAt g x)
121813    rw [hRHS]
121814    simp only [gibbs, Matrix.trace, Matrix.diag, Matrix.mul_apply, piRep_apply,
121815      blockAt_apply]
121816    rw [Fintype.sum_prod_type]
121817    refine Finset.sum_congr rfl fun g _ => ?_
121818    refine Finset.sum_congr rfl fun i _ => ?_
121819    rw [Fintype.sum_prod_type, Finset.sum_eq_single g]
121820    · simp
121821    · intro c _ hc
121822      simp [Ne.symm hc]
121823    · intro habs
121824      exact absurd (Finset.mem_univ _) habs
121825  
121826  /-- [KERNEL] Contabilidade honesta do traço: `Tr(π(a)) = |G|·Tr(a)` —
121827      o peso dual não-normalizado carrega o fator |G| (escalar; cancela em
121828      toda potência imaginária). -/
121829  theorem trace_piRep (a : Matrix n n ℂ) :
121830      (piRep u a).trace = (Fintype.card G : ℂ) * a.trace := by
121831    have hdiag : ∀ p : G × n, piRep u a p p = alphaAct u p.1⁻¹ a p.2 p.2 := by
121832      intro p
121833      simp [piRep_apply]
121834    simp only [Matrix.trace, Matrix.diag, hdiag]
121835    rw [Fintype.sum_prod_type]
121836    have h : ∀ g : G, (∑ i : n, alphaAct u g⁻¹ a i i) = a.trace := by
121837      intro g
121838      simpa [Matrix.trace, Matrix.diag] using alphaAct_trace u g⁻¹ a
121839    rw [Finset.sum_congr rfl fun g _ => h g, Finset.sum_const, Finset.card_univ,
121840      nsmul_eq_mul]
121841    simp [Matrix.trace, Matrix.diag]
121842  
121843  /-- [KERNEL] O estado dual RESTRITO à base: `φ̂(π(a)) = |G|·φ(a)`. -/
121844  theorem gibbs_piRep_piRep (ρ a : Matrix n n ℂ) :
121845      gibbs (piRep u ρ) (piRep u a) = (Fintype.card G : ℂ) * gibbs ρ a := by
121846    simp only [gibbs]
121847    rw [← piRep_mul, trace_piRep]
121848  
121849  /-! ## O transporte modular por π — o coração da pedra -/
121850  
121851  /-- `π` como aplicação ℂ-linear (para a continuidade em dimensão finita). -/
121852  def piRepL : Matrix n n ℂ →ₗ[ℂ] Matrix (G × n) (G × n) ℂ where
121853    toFun := piRep u
121854    map_add' := piRep_add u
121855    map_smul' := piRep_smul u
121856  
121857  /-- `π` como *-homomorfismo unital de álgebras — o functor do peso dual. -/
121858  def piRepHom : Matrix n n ℂ →⋆ₐ[ℂ] Matrix (G × n) (G × n) ℂ where
121859    toFun := piRep u
121860    map_one' := piRep_one u
121861    map_mul' := piRep_mul u
121862    map_zero' := piRep_zero u
121863    map_add' := piRep_add u
121864    commutes' := fun c => by
121865      rw [Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one,
121866        piRep_smul, piRep_one]
121867    map_star' := fun a => by
121868      rw [Matrix.star_eq_conjTranspose, Matrix.star_eq_conjTranspose, piRep_star]
121869  
121870  @[simp] theorem piRepHom_apply (a : Matrix n n ℂ) : piRepHom u a = piRep u a := rfl
121871  
121872  /-- `π` é contínuo (linear em dimensão finita). -/
121873  theorem piRep_continuous : Continuous (piRep (n := n) u) :=
121874    (piRepL u).continuous_of_finiteDimensional
121875  
121876  /-- `π` preserva autoadjunção. -/
121877  theorem piRep_isSelfAdjoint {a : Matrix n n ℂ} (ha : IsSelfAdjoint a) :
121878      IsSelfAdjoint (piRep u a) := by
121879    rw [IsSelfAdjoint, Matrix.star_eq_conjTranspose, ← piRep_star]
121880    exact congrArg (piRep u) ha
121881  
121882  /-- [KERNEL] TRANSPORTE DO GERADOR MODULAR: `log(π(ρ)) = π(log ρ)` — o
121883      cálculo funcional contínuo comuta com o embedding
121884      (`StarAlgHomClass.map_cfc`, a mesma alavanca do E6/v42). -/
121885  theorem logRho_piRep {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
121886      logRho (piRep u ρ) = piRep u (logRho ρ) := by
121887    have ha : IsSelfAdjoint ρ := hρ.isHermitian.isSelfAdjoint
121888    have hf : ContinuousOn Real.log (spectrum ℝ ρ) :=
121889      Real.continuousOn_log.mono fun x hx =>
121890        (hρ.isStrictlyPositive.spectrum_pos hx).ne'
121891    have hcont : Continuous (piRepHom u) := piRep_continuous u
121892    have hsa : IsSelfAdjoint (piRepHom u ρ) := piRep_isSelfAdjoint u ha
121893    have key := StarAlgHomClass.map_cfc (S := ℂ) (piRepHom u) Real.log ρ hf hcont ha hsa
121894    simp only [piRepHom_apply] at key
121895    exact key.symm
121896  
121897  /-- [KERNEL] `π` comuta com a exponencial (hom contínuo de anéis;
121898      instâncias normadas do escopo `Matrix.Norms.Operator` SÓ na prova —
121899      o mesmo truque do `MatrixExponential` da mathlib). -/
121900  theorem exp_piRep (x : Matrix n n ℂ) : piRep u (exp x) = exp (piRep u x) :=
121901    open scoped Matrix.Norms.Operator in
121902    map_exp (piRepHom u) (piRep_continuous u) x
121903  
121904  /-- [KERNEL] TRANSPORTE DO FLUXO MODULAR: `(π(ρ))^{it} = π(ρ^{it})` — o
121905      unitário modular do peso dual é a imagem do unitário modular da base. -/
121906  theorem modPow_piRep {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (t : ℝ) :
121907      modPow (piRep u ρ) t = piRep u (modPow ρ t) := by
121908    unfold modPow
121909    rw [logRho_piRep u hρ, ← piRep_smul, exp_piRep]
121910  
121911  /-- [KERNEL] D3 — NATURALIDADE DUAL DO COCICLO:
121912      `[D(π φ) : D(π ψ)]_t = π([Dφ : Dψ]_t)` — o functor do peso dual
121913      preserva cociclos de Connes, exatamente (escalares cancelam). -/
121914  theorem cocycle_piRep {φ ψ : Matrix n n ℂ} (hφ : φ.PosDef) (hψ : ψ.PosDef) (t : ℝ) :
121915      cocycle (piRep u φ) (piRep u ψ) t = piRep u (cocycle φ ψ t) := by
121916    unfold cocycle
121917    rw [modPow_piRep u hφ, modPow_piRep u hψ, ← piRep_mul]
121918  
121919  /-- [KERNEL] D1 — O FLUXO DUAL RESTRITO À BASE É O FLUXO DA BASE:
121920      `σ^{π(ρ)}_t(π(a)) = π(σ^ρ_t(a))` — com `gibbs_Ecomp`, o critério de
121921      Takesaki (σ-invariância de π(A) + esperança compatível) construtivo. -/
121922  theorem sigma_piRep {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (t : ℝ) (a : Matrix n n ℂ) :
121923      sigma (piRep u ρ) t (piRep u a) = piRep u (sigma ρ t a) := by
121924    unfold sigma
121925    rw [modPow_piRep u hρ, modPow_piRep u hρ, ← piRep_mul, ← piRep_mul]
121926  
121927  /-! ## ★ O TEOREMA DO PESO DUAL — a lei da pedra -/
121928  
121929  /-- [KERNEL] O TEOREMA DO PESO DUAL, forma esquerda:
121930      `σ^{φ̂}_t(λ_g) = π([Dφ : D(φ∘α_{g⁻¹})]_t)·λ_g` (em densidades:
121931      `π([Dρ : D(α_g ρ)]_t)·λ_g`). O fluxo modular do estado dual move o
121932      unitário do grupo — que NÃO pertence a `π(A)` — e o desvio é o
121933      cociclo de Connes. -/
121934  theorem dual_weight_left {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (g : G) (t : ℝ) :
121935      sigma (piRep u ρ) t (lam g)
121936        = piRep u (cocycle ρ (alphaAct u g ρ) t) * lam g := by
121937    unfold sigma
121938    rw [modPow_piRep u hρ, modPow_piRep u hρ]
121939    have hshift : lam (n := n) g * piRep u (modPow ρ (-t))
121940        = piRep u (modPow (alphaAct u g ρ) (-t)) * lam g := by
121941      rw [lam_mul_piRep, alphaAct_modPow u hρ]
121942    calc piRep u (modPow ρ t) * lam g * piRep u (modPow ρ (-t))
121943        = piRep u (modPow ρ t) * (lam g * piRep u (modPow ρ (-t))) := by
121944          simp only [mul_assoc]
121945      _ = piRep u (modPow ρ t) * (piRep u (modPow (alphaAct u g ρ) (-t)) * lam g) := by
121946          rw [hshift]
121947      _ = piRep u (modPow ρ t) * piRep u (modPow (alphaAct u g ρ) (-t)) * lam g := by
121948          simp only [mul_assoc]
121949      _ = piRep u (cocycle ρ (alphaAct u g ρ) t) * lam g := by
121950          rw [← piRep_mul, cocycle]
121951  
121952  /-- [KERNEL] ★ O TEOREMA DO PESO DUAL (forma de Takesaki, Vol. II X.1.17):
121953  
121954      `σ^{φ̂}_t(λ_g) = λ_g · π([D(φ∘α_g) : Dφ]_t)`
121955  
121956      com a densidade de `φ∘α_g` sendo `α_{g⁻¹}(ρ)`. A COVARIÂNCIA ALÉM DOS
121957      UNITÁRIOS INTERNOS na sombra finita: a dinâmica modular do produto
121958      cruzado é MEDIDA pelo cociclo de Connes do estado transportado pela
121959      ação. O levantamento a III₁ genuína SEGUE O TEOREMA ABERTO. -/
121960  theorem dual_weight {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (g : G) (t : ℝ) :
121961      sigma (piRep u ρ) t (lam g)
121962        = lam (n := n) g * piRep u (cocycle (alphaAct u g⁻¹ ρ) ρ t) := by
121963    rw [dual_weight_left u hρ g t, piRep_mul_lam]
121964    congr 2
121965    calc alphaAct u g⁻¹ (cocycle ρ (alphaAct u g ρ) t)
121966        = alphaAct u g⁻¹ (modPow ρ t) *
121967            alphaAct u g⁻¹ (modPow (alphaAct u g ρ) (-t)) := by
121968          rw [cocycle, alphaAct_matmul]
121969      _ = modPow (alphaAct u g⁻¹ ρ) t *
121970            alphaAct u g⁻¹ (alphaAct u g (modPow ρ (-t))) := by
121971          rw [alphaAct_modPow u hρ, alphaAct_modPow u hρ]
121972      _ = modPow (alphaAct u g⁻¹ ρ) t * modPow ρ (-t) := by
121973          rw [alphaAct_inv_cancel]
121974      _ = cocycle (alphaAct u g⁻¹ ρ) ρ t := rfl
121975  
121976  /-- [KERNEL] O corolário honesto da DEGENERESCÊNCIA: se o estado é
121977      α_g-invariante, a lei colapsa (`σ^{φ̂}_t(λ_g) = λ_g`) — o caso
121978      não-trivial EXIGE `α_g(ρ) ≠ ρ` (verificado no runtime numérico). -/
121979  theorem dual_flow_fixes_lam_of_invariant {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
121980      (g : G) (hinv : alphaAct u g ρ = ρ) (t : ℝ) :
121981      sigma (piRep u ρ) t (lam g) = lam g := by
121982    rw [dual_weight_left u hρ g t, hinv, cocycle_self, piRep_one, one_mul]
121983  
121984  /-- [KERNEL] COVARIÂNCIA DO COCICLO ALÉM DOS UNITÁRIOS INTERNOS DE π(A):
121985      transportar os estados pela ação de `G` conjuga o cociclo do produto
121986      cruzado pelo unitário do grupo `λ_g ∉ π(A)` — a versão-λ do E6/v42. -/
121987  theorem cocycle_covariance_beyond_inner {φ ψ : Matrix n n ℂ}
121988      (hφ : φ.PosDef) (hψ : ψ.PosDef) (g : G) (t : ℝ) :
121989      cocycle (piRep u (alphaAct u g φ)) (piRep u (alphaAct u g ψ)) t
121990        = lam (n := n) g * cocycle (piRep u φ) (piRep u ψ) t * (lam g)ᴴ := by
121991    rw [cocycle_piRep u (alphaAct_posDef u hφ g) (alphaAct_posDef u hψ g) t,
121992      ← alphaAct_cocycle u hφ hψ, ← lam_conj_piRep, cocycle_piRep u hφ hψ]
121993  
121994  /-! ## A ação dual β_χ (não-interna relativa a π(A)) -/
121995  
121996  variable (chi : G →* ℂ)
121997  
121998  /-- A matriz diagonal do caractere: `D_χ = diag(χ(g)·1ₙ)` — o implementador
121999      da ação dual `β_χ` no espaço amplificado. -/
122000  def Dchi : Matrix (G × n) (G × n) ℂ :=
122001    Matrix.diagonal fun p => chi p.1
122002  
122003  /-- [KERNEL] A LEI DA AÇÃO DUAL: `D_χ·λ_g = χ(g)·(λ_g·D_χ)`. -/
122004  theorem Dchi_mul_lam (g : G) :
122005      Dchi (n := n) chi * lam g = chi g • (lam g * Dchi chi) := by
122006    ext p q
122007    rw [Dchi, Matrix.diagonal_mul, Matrix.smul_apply, Matrix.mul_diagonal]
122008    simp only [lam_apply]
122009    split_ifs with h
122010    · rw [h.1, map_mul]
122011      simp [mul_comm]
122012    · simp
122013  
122014  /-- [KERNEL] `D_χ` COMUTA com toda a álgebra-base `π(A)`: a ação dual fixa
122015      `π(A)` ponto a ponto (sem exigir unimodularidade). -/
122016  theorem Dchi_comm_piRep (a : Matrix n n ℂ) :
122017      Dchi (n := n) chi * piRep u a = piRep u a * Dchi chi := by
122018    ext p q
122019    simp only [Dchi, Matrix.diagonal_mul, Matrix.mul_diagonal, piRep_apply]
122020    rcases eq_or_ne p.1 q.1 with h | h
122021    · simp only [h]
122022      ring
122023    · simp only [if_neg h, mul_zero, zero_mul]
122024  
122025  /-- [KERNEL] χ unimodular ⟹ `D_χ` é UNITÁRIA. -/
122026  theorem Dchi_mem_unitary (hchi : ∀ g, star (chi g) * chi g = 1) :
122027      Dchi (n := n) chi ∈ unitary (Matrix (G × n) (G × n) ℂ) := by
122028    have h1 : star (Dchi (n := n) chi) * Dchi chi = 1 := by
122029      rw [Matrix.star_eq_conjTranspose, Dchi, diagonal_conjTranspose,
122030        diagonal_mul_diagonal, ← Matrix.diagonal_one]
122031      congr 1
122032      funext p
122033      simpa using hchi p.1
122034    exact ⟨h1, mul_eq_one_comm.mp h1⟩
122035  
122036  /-- [KERNEL] A AÇÃO DUAL TORCE OS UNITÁRIOS DO GRUPO:
122037      `β_χ(λ_g) = D_χ·λ_g·D_χᴴ = χ(g)·λ_g` — o espelho do peso dual: quem
122038      fixa a base inteira ainda VÊ o setor do grupo, pelo caractere. -/
122039  theorem Dchi_conj_lam (hchi : ∀ g, star (chi g) * chi g = 1) (g : G) :
122040      Dchi (n := n) chi * lam g * (Dchi chi)ᴴ = chi g • lam g := by
122041    have h1 : Dchi (n := n) chi * (Dchi chi)ᴴ = 1 := by
122042      have h := (Dchi_mem_unitary (n := n) chi hchi).2
122043      rwa [Matrix.star_eq_conjTranspose] at h
122044    have hD : lam (n := n) g * Dchi chi * (Dchi chi)ᴴ = lam g := by
122045      rw [mul_assoc, h1, mul_one]
122046    calc Dchi (n := n) chi * lam g * (Dchi chi)ᴴ
122047        = (chi g • (lam g * Dchi chi)) * (Dchi chi)ᴴ := by rw [Dchi_mul_lam]
122048      _ = chi g • (lam g * Dchi chi * (Dchi chi)ᴴ) := by
122049          rw [Matrix.smul_mul]
122050      _ = chi g • lam g := by rw [hD]
122051  
122052  /-- [KERNEL] `β_χ` FIXA `π(A)` (forma conjugada). -/
122053  theorem Dchi_conj_piRep (hchi : ∀ g, star (chi g) * chi g = 1)
122054      (a : Matrix n n ℂ) :
122055      Dchi (n := n) chi * piRep u a * (Dchi chi)ᴴ = piRep u a := by
122056    have h1 : Dchi (n := n) chi * (Dchi chi)ᴴ = 1 := by
122057      have h := (Dchi_mem_unitary (n := n) chi hchi).2
122058      rwa [Matrix.star_eq_conjTranspose] at h
122059    rw [Dchi_comm_piRep, mul_assoc, h1, mul_one]
122060  
122061  /-- [KERNEL] A AÇÃO DUAL COMUTA COM O FLUXO DUAL: `D_χ·(πρ)^{it} = (πρ)^{it}·D_χ`
122062      — `β_χ` é simetria da dinâmica modular do peso dual (no grupo finito
122063      NÃO há escala de traço; o análogo-ℝ com escala é o core, ABERTO). -/
122064  theorem Dchi_comm_modPow {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (t : ℝ) :
122065      Dchi (n := n) chi * modPow (piRep u ρ) t = modPow (piRep u ρ) t * Dchi chi := by
122066    rw [modPow_piRep u hρ]
122067    exact Dchi_comm_piRep u chi (modPow ρ t)
122068  
122069  /-- [KERNEL] O ESTADO DUAL É INVARIANTE PELA AÇÃO DUAL: `φ̂∘β_χ = φ̂`. -/
122070  theorem gibbs_Dchi (hchi : ∀ g, star (chi g) * chi g = 1)
122071      (ρ : Matrix n n ℂ) (x : Matrix (G × n) (G × n) ℂ) :
122072      gibbs (piRep u ρ) (Dchi (n := n) chi * x * (Dchi chi)ᴴ)
122073        = gibbs (piRep u ρ) x := by
122074    have hDD : (Dchi (n := n) chi)ᴴ * Dchi chi = 1 := by
122075      have h := (Dchi_mem_unitary (n := n) chi hchi).1
122076      rwa [Matrix.star_eq_conjTranspose] at h
122077    simp only [gibbs]
122078    calc (piRep u ρ * (Dchi (n := n) chi * x * (Dchi chi)ᴴ)).trace
122079        = (piRep u ρ * Dchi chi * (x * (Dchi chi)ᴴ)).trace := by
122080          simp only [mul_assoc]
122081      _ = (Dchi (n := n) chi * (piRep u ρ * (x * (Dchi chi)ᴴ))).trace := by
122082          rw [← Dchi_comm_piRep]
122083          simp only [mul_assoc]
122084      _ = (piRep u ρ * (x * ((Dchi chi)ᴴ * Dchi chi))).trace := by
122085          rw [trace_mul_comm]
122086          simp only [mul_assoc]
122087      _ = (piRep u ρ * x).trace := by rw [hDD, mul_one]
122088  
122089  end
122090  
122091  end TGLExt
122092  ''',
122093      "TGLExt/FiniteGNSNoCompletion.lean":
122094  r'''import TGLExt.GNSBridge
122095  
122096  set_option autoImplicit false
122097  set_option linter.unusedSectionVars false
122098  
122099  /-!
122100  # O GNS finito SEM completamento: o NOME funcional empacotado como TERMO
122101    [TGLExt — v54, o espec do especialista compilado nesta máquina]
122102  
122103  O memorando do especialista (`NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md`)
122104  identifica o NOME como o par tipado 𝔑 = (M, φ) e pede a pedra que
122105  empacota, SEM o completamento genérico (o `PreGNS` da mathlib já é
122106  completo em dimensão finita), a cadeia que `FiniteTomita.lean` prova:
122107  
122108  * `FiniteNameGNS ρ` — a estrutura RÍGIDA: cada campo é PROVA de
122109    proposição concreta sobre a realização FIXA `H = Mₙ(ℂ)`, `π = Lmul`,
122110    `Ω = √ρ` (nenhum campo é `Prop`-como-dado; a lição do v22/v23 vale);
122111  * ★ `nameFiniteGNS` — o TERMO (primeiro o termo; `Nonempty` só como
122112    corolário — a regra da casa);
122113  * ★ `boundaryState_eq_vector_state` — o funcional TIPADO do v53
122114    (`Matrix n n ℂ →ₚ[ℂ] ℂ`) É o estado vetorial da realização concreta:
122115    `boundaryState ρ = ⟨Ω, (·)Ω⟩`. Com isso o negativo nomeado
122116    `gns_matrix_instance_whnf_timeout` fica DESFEITO NA FACE FINITA —
122117    ele permanece APENAS como atrito de composição com a API genérica
122118    da mathlib (`gnsStarAlgHom` via completamento), não como lacuna
122119    matemática: a realização GNS finita está construída e verificada.
122120  
122121  HONESTIDADE. A fonte formal do especialista não chegou a este disco
122122  (era link de sandbox do ambiente dele); esta pedra foi REESCRITA aqui
122123  a partir do espec e compilada nesta máquina. β JAMAIS entra: ρ
122124  genérico. Sem sorry, sem axiom. Negativo honesto é resultado.
122125  -/
122126  
122127  namespace TGLExt
122128  
122129  open Matrix
122130  open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator
122131  
122132  noncomputable section
122133  
122134  variable {n : Type} [Fintype n] [DecidableEq n]
122135  
122136  /-- [KERNEL] `S` FIXA O VETOR GNS: `SΩ = Ω` — a involução de Tomita ancora
122137      no Nome (a face que faltava ao tripé `ΔΩ = JΩ = Ω` do Degrau 0). -/
122138  theorem Sop_omega (ρ : Matrix n n ℂ) (hρ : ρ.PosDef) :
122139      Sop ρ (Omega ρ) = Omega ρ := by
122140    unfold Sop
122141    rw [omega_conjTranspose, Matrix.nonsing_inv_mul _ (omega_det_isUnit ρ hρ),
122142      one_mul]
122143  
122144  /-- O NOME FUNCIONAL EMPACOTADO: a realização GNS finita concreta de
122145      `𝔑 = (Mₙ(ℂ), ω_ρ)`. Estrutura RÍGIDA — cada campo é prova de proposição
122146      concreta sobre `Lmul`/`Omega ρ`/`Sop ρ`/`Delta ρ`/`gibbs ρ` (nada é
122147      `Prop`-como-dado): estado vetorial, ciclicidade, separação, Tomita,
122148      polar, modular, positividade, KMS e o tripé de pontos fixos do vetor. -/
122149  structure FiniteNameGNS (ρ : Matrix n n ℂ) where
122150    /-- `ω(1) = 1`: o funcional é normalizado (o Um inscrito). -/
122151    state_normalized : gibbs ρ 1 = 1
122152    /-- `ω ≥ 0` sobre positivos: o funcional respeita a ordem. -/
122153    state_positive : ∀ x : Matrix n n ℂ, x.PosSemidef → 0 ≤ gibbs ρ x
122154    /-- `ω(a) = ⟨Ω, aΩ⟩`: o estado é VETORIAL na realização concreta. -/
122155    state_is_vector : ∀ a : Matrix n n ℂ,
122156      gibbs ρ a = frob (Omega ρ) (Lmul a (Omega ρ))
122157    /-- Ω é CÍCLICO: `MΩ = H`. -/
122158    cyclic : ∀ y : Matrix n n ℂ, ∃ x, Lmul x (Omega ρ) = y
122159    /-- Ω é SEPARADOR: `xΩ = 0 ⟹ x = 0`. -/
122160    separating : ∀ x : Matrix n n ℂ, Lmul x (Omega ρ) = 0 → x = 0
122161    /-- A equação de TOMITA: `S(xΩ) = xᴴΩ`. -/
122162    tomita : ∀ x : Matrix n n ℂ, Sop ρ (Lmul x (Omega ρ)) = Lmul xᴴ (Omega ρ)
122163    /-- Decomposição POLAR: `S = J ∘ Δ^{1/2}`. -/
122164    polar : ∀ y : Matrix n n ℂ, Jconj (DeltaHalf ρ y) = Sop ρ y
122165    /-- `Δ^{1/2} ∘ Δ^{1/2} = Δ`: a raiz modular é raiz. -/
122166    modular_sq : ∀ y : Matrix n n ℂ, DeltaHalf ρ (DeltaHalf ρ y) = Delta ρ y
122167    /-- `⟨y, Δy⟩ ≥ 0`: o operador modular é positivo. -/
122168    modular_positive : ∀ y : Matrix n n ℂ, 0 ≤ frob y (Delta ρ y)
122169    /-- KMS: `ω(ab) = ω(b·Δ(a))` — o equilíbrio modular. -/
122170    kms : ∀ a b : Matrix n n ℂ, gibbs ρ (a * b) = gibbs ρ (b * Delta ρ a)
122171    /-- `ΔΩ = Ω`: o vetor GNS é ponto fixo do modular. -/
122172    vector_modular_fixed : Delta ρ (Omega ρ) = Omega ρ
122173    /-- `JΩ = Ω`: o vetor GNS é ponto fixo da conjugação. -/
122174    vector_conj_fixed : Jconj (Omega ρ) = Omega ρ
122175    /-- `SΩ = Ω`: o vetor GNS é ponto fixo da involução de Tomita. -/
122176    vector_tomita_fixed : Sop ρ (Omega ρ) = Omega ρ
122177  
122178  /-- ★ O TERMO: `nameFiniteGNS` — o GNS finito CONSTRUÍDO, sem completamento,
122179      para todo estado fiel normalizado. Primeiro o termo; a existência é
122180      corolário (`nameFiniteGNS_exists`). -/
122181  noncomputable def nameFiniteGNS (ρ : Matrix n n ℂ) (hρ : ρ.PosDef)
122182      (hτ : ρ.trace = 1) : FiniteNameGNS ρ where
122183    state_normalized := gibbs_one ρ hτ
122184    state_positive := fun _ hx => gibbs_nonneg hρ.posSemidef hx
122185    state_is_vector := gibbs_eq_frob_omega ρ hρ
122186    cyclic := omega_cyclic ρ hρ
122187    separating := omega_separating ρ hρ
122188    tomita := Sop_tomita ρ hρ
122189    polar := J_deltaHalf ρ
122190    modular_sq := deltaHalf_deltaHalf ρ hρ
122191    modular_positive := frob_delta_nonneg ρ hρ
122192    kms := gibbs_kms ρ hρ
122193    vector_modular_fixed := delta_omega ρ hρ
122194    vector_conj_fixed := J_omega ρ
122195    vector_tomita_fixed := Sop_omega ρ hρ
122196  
122197  /-- [KERNEL] ★ EXISTÊNCIA (corolário do termo, jamais o contrário):
122198      todo NOME fiel normalizado TEM realização GNS finita completa. -/
122199  theorem nameFiniteGNS_exists (ρ : Matrix n n ℂ) (hρ : ρ.PosDef)
122200      (hτ : ρ.trace = 1) : Nonempty (FiniteNameGNS ρ) :=
122201    ⟨nameFiniteGNS ρ hρ hτ⟩
122202  
122203  /-- [KERNEL] ★ A PONTE FECHA NA FACE FINITA: o funcional TIPADO do v53
122204      (`boundaryState`, no vocabulário `→ₚ[ℂ]` da mathlib) É o estado
122205      vetorial da realização GNS concreta — `φ(a) = ⟨Ω, aΩ⟩`. O negativo
122206      `gns_matrix_instance_whnf_timeout` fica desfeito aqui: o que resta
122207      dele é só a composição com a API genérica (completamento), nomeada. -/
122208  theorem boundaryState_eq_vector_state (ρ : Matrix n n ℂ) (hρ : ρ.PosDef)
122209      (a : Matrix n n ℂ) :
122210      boundaryState ρ hρ.posSemidef a = frob (Omega ρ) (Lmul a (Omega ρ)) := by
122211    rw [boundaryState_apply]
122212    exact gibbs_eq_frob_omega ρ hρ a
122213  
122214  end
122215  
122216  end TGLExt
122217  ''',
122218      "TGLExt/FiniteTomita.lean":
122219  r'''import TGLExt.LeftRight
122220  
122221  set_option autoImplicit false
122222  
122223  /-!
122224  # Tomita–Takesaki finito-dimensional   [TGLExt — Degrau 0]
122225  
122226  O núcleo algébrico do teorema de Tomita–Takesaki em `H = Mₙ(ℂ)` com a forma
122227  de Frobenius, para um estado de Gibbs `ρ` positivo-definido:
122228  
122229  * `Ω := √ρ` (CFC) é cíclico e separador para a multiplicação à esquerda;
122230  * `S(xΩ) = xᴴΩ` com `S y = Ω⁻¹ yᴴ Ω`, e `S² = id`;
122231  * decomposição polar `S = J ∘ Δ^{1/2}` com `J z = zᴴ` (LeftRight.lean) e
122232    `Δ^{1/2} y = Ω y Ω⁻¹`, `Δ y = ρ y ρ⁻¹`;
122233  * `Δ ≥ 0` na forma de Frobenius; `ΔΩ = Ω`; `JΩ = Ω`;
122234  * KMS na forma de Gibbs: `ω(ab) = ω(b·Δ(a))` — a continuação analítica
122235    `t = −i` do fluxo modular, SEM potências imaginárias (`ρ^{it}` fica para
122236    a pedra futura `ModularFlow.lean`).
122237  
122238  β NÃO entra aqui: isto é infraestrutura pura, ρ genérico. Sem sorry, sem
122239  axiom. Negativo honesto é resultado.
122240  -/
122241  
122242  namespace TGLExt
122243  
122244  open Matrix
122245  open scoped ComplexOrder MatrixOrder
122246  
122247  noncomputable section
122248  
122249  variable {n : Type} [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ)
122250  
122251  /-- O vetor GNS do estado de Gibbs: `Ω = √ρ` (raiz psd via cálculo funcional). -/
122252  def Omega : Matrix n n ℂ := CFC.sqrt ρ
122253  
122254  /-- O operador de Tomita `S y = Ω⁻¹ yᴴ Ω` (a extensão total de `xΩ ↦ xᴴΩ`). -/
122255  def Sop (y : Matrix n n ℂ) : Matrix n n ℂ := (Omega ρ)⁻¹ * yᴴ * Omega ρ
122256  
122257  /-- A raiz do operador modular: `Δ^{1/2} y = Ω y Ω⁻¹`. -/
122258  def DeltaHalf (y : Matrix n n ℂ) : Matrix n n ℂ := Omega ρ * y * (Omega ρ)⁻¹
122259  
122260  /-- O operador modular: `Δ y = ρ y ρ⁻¹`. -/
122261  def Delta (y : Matrix n n ℂ) : Matrix n n ℂ := ρ * y * ρ⁻¹
122262  
122263  /-- O estado de Gibbs `ω(a) = Tr(ρ a)`. -/
122264  def gibbs (a : Matrix n n ℂ) : ℂ := (ρ * a).trace
122265  
122266  /-! ## Bloco 0 — fatos sobre Ω (a régua: cada fato compila antes do seguinte) -/
122267  
122268  omit [Fintype n] [DecidableEq n] in
122269  theorem rho_nonneg (hρ : ρ.PosDef) : (0 : Matrix n n ℂ) ≤ ρ :=
122270    hρ.posSemidef.nonneg
122271  
122272  /-- [KERNEL] `Ω · Ω = ρ`: a raiz é raiz. -/
122273  theorem omega_mul_self (hρ : ρ.PosDef) : Omega ρ * Omega ρ = ρ :=
122274    CFC.sqrt_mul_sqrt_self ρ (rho_nonneg ρ hρ)
122275  
122276  /-- [KERNEL] `Ωᴴ = Ω`: a raiz psd é hermitiana. -/
122277  theorem omega_conjTranspose : (Omega ρ)ᴴ = Omega ρ :=
122278    (CFC.sqrt_nonneg ρ).posSemidef.isHermitian
122279  
122280  /-- [KERNEL] `Ω` é positiva-definida quando `ρ` o é. -/
122281  theorem omega_posDef (hρ : ρ.PosDef) : (Omega ρ).PosDef :=
122282    (CFC.sqrt_nonneg ρ).posSemidef.posDef_iff_isUnit.mpr
122283      ((CFC.isUnit_sqrt_iff ρ (rho_nonneg ρ hρ)).mpr hρ.isUnit)
122284  
122285  theorem omega_det_isUnit (hρ : ρ.PosDef) : IsUnit (Omega ρ).det :=
122286    (Omega ρ).isUnit_iff_isUnit_det.mp (omega_posDef ρ hρ).isUnit
122287  
122288  theorem rho_det_isUnit (hρ : ρ.PosDef) : IsUnit ρ.det :=
122289    ρ.isUnit_iff_isUnit_det.mp hρ.isUnit
122290  
122291  /-- [KERNEL] `ρ` comuta com sua raiz (pura álgebra: `ρΩ = ΩΩΩ = Ωρ`). -/
122292  theorem rho_comm_omega (hρ : ρ.PosDef) : ρ * Omega ρ = Omega ρ * ρ := by
122293    have h := omega_mul_self ρ hρ
122294    calc ρ * Omega ρ = Omega ρ * Omega ρ * Omega ρ := by rw [h]
122295      _ = Omega ρ * (Omega ρ * Omega ρ) := mul_assoc _ _ _
122296      _ = Omega ρ * ρ := by rw [h]
122297  
122298  /-- [KERNEL] `ρ⁻¹ = Ω⁻¹ Ω⁻¹`. -/
122299  theorem rho_inv_eq (hρ : ρ.PosDef) : ρ⁻¹ = (Omega ρ)⁻¹ * (Omega ρ)⁻¹ := by
122300    have h := omega_mul_self ρ hρ
122301    calc ρ⁻¹ = (Omega ρ * Omega ρ)⁻¹ := by rw [h]
122302      _ = (Omega ρ)⁻¹ * (Omega ρ)⁻¹ := Matrix.mul_inv_rev _ _
122303  
122304  /-- [KERNEL] `(Ω⁻¹)ᴴ = Ω⁻¹`. -/
122305  theorem omega_inv_conjTranspose : ((Omega ρ)⁻¹)ᴴ = (Omega ρ)⁻¹ := by
122306    rw [Matrix.conjTranspose_nonsing_inv, omega_conjTranspose]
122307  
122308  /-! ## Ω é cíclico e separador -/
122309  
122310  /-- [KERNEL] Ω é CÍCLICO: todo vetor de H é `xΩ` (dimensão finita + Ω invertível). -/
122311  theorem omega_cyclic (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122312      ∃ x, Lmul x (Omega ρ) = y :=
122313    ⟨y * (Omega ρ)⁻¹, by
122314      simp only [Lmul_apply]
122315      rw [mul_assoc, Matrix.nonsing_inv_mul _ (omega_det_isUnit ρ hρ), mul_one]⟩
122316  
122317  /-- [KERNEL] Ω é SEPARADOR: `xΩ = 0 ⟹ x = 0`. -/
122318  theorem omega_separating (hρ : ρ.PosDef) (x : Matrix n n ℂ)
122319      (h : Lmul x (Omega ρ) = 0) : x = 0 := by
122320    simp only [Lmul_apply] at h
122321    have h2 : x * Omega ρ * (Omega ρ)⁻¹ = 0 * (Omega ρ)⁻¹ := by rw [h]
122322    rwa [Matrix.mul_nonsing_inv_cancel_right _ _ (omega_det_isUnit ρ hρ), zero_mul] at h2
122323  
122324  /-! ## O operador de Tomita e a decomposição polar -/
122325  
122326  /-- [KERNEL] A EQUAÇÃO DE TOMITA: `S(xΩ) = xᴴΩ` — o operador que troca
122327      a face interna pela externa sobre o vetor GNS. -/
122328  theorem Sop_tomita (hρ : ρ.PosDef) (x : Matrix n n ℂ) :
122329      Sop ρ (Lmul x (Omega ρ)) = Lmul xᴴ (Omega ρ) := by
122330    simp only [Sop, Lmul_apply, conjTranspose_mul, omega_conjTranspose]
122331    rw [Matrix.nonsing_inv_mul_cancel_left _ _ (omega_det_isUnit ρ hρ)]
122332  
122333  /-- [KERNEL] `S` é involutivo: `S² = id`. -/
122334  theorem Sop_involutive (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122335      Sop ρ (Sop ρ y) = y := by
122336    simp only [Sop, conjTranspose_mul, Matrix.conjTranspose_nonsing_inv,
122337      omega_conjTranspose, conjTranspose_conjTranspose]
122338    rw [Matrix.nonsing_inv_mul_cancel_left _ _ (omega_det_isUnit ρ hρ),
122339      mul_assoc, Matrix.nonsing_inv_mul _ (omega_det_isUnit ρ hρ), mul_one]
122340  
122341  /-- [KERNEL] DECOMPOSIÇÃO POLAR: `J ∘ Δ^{1/2} = S` — a conjugação de
122342      LeftRight.lean composta com a raiz modular É o operador de Tomita. -/
122343  theorem J_deltaHalf (y : Matrix n n ℂ) : Jconj (DeltaHalf ρ y) = Sop ρ y := by
122344    simp only [Jconj, DeltaHalf, Sop, conjTranspose_mul,
122345      Matrix.conjTranspose_nonsing_inv, omega_conjTranspose, mul_assoc]
122346  
122347  /-- [KERNEL] `Δ^{1/2} ∘ Δ^{1/2} = Δ` (não usa invertibilidade!). -/
122348  theorem deltaHalf_deltaHalf (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122349      DeltaHalf ρ (DeltaHalf ρ y) = Delta ρ y := by
122350    calc DeltaHalf ρ (DeltaHalf ρ y)
122351        = Omega ρ * (Omega ρ * y * (Omega ρ)⁻¹) * (Omega ρ)⁻¹ := rfl
122352      _ = Omega ρ * Omega ρ * y * ((Omega ρ)⁻¹ * (Omega ρ)⁻¹) := by
122353          simp only [mul_assoc]
122354      _ = ρ * y * ρ⁻¹ := by rw [omega_mul_self ρ hρ, ← rho_inv_eq ρ hρ, mul_assoc]
122355  
122356  /-- [KERNEL] `ΔΩ = Ω`: o vetor GNS é ponto fixo do operador modular. -/
122357  theorem delta_omega (hρ : ρ.PosDef) : Delta ρ (Omega ρ) = Omega ρ := by
122358    show ρ * Omega ρ * ρ⁻¹ = Omega ρ
122359    rw [rho_comm_omega ρ hρ, Matrix.mul_nonsing_inv_cancel_right _ _ (rho_det_isUnit ρ hρ)]
122360  
122361  /-- [KERNEL] `JΩ = Ω`: o vetor GNS é ponto fixo da conjugação. -/
122362  theorem J_omega : Jconj (Omega ρ) = Omega ρ :=
122363    omega_conjTranspose ρ
122364  
122365  /-! ## Positividade de Δ -/
122366  
122367  /-- [KERNEL] `⟨y, Δy⟩ = ⟨Δ^{1/2}y, Δ^{1/2}y⟩`: Δ é o quadrado da sua raiz
122368      também na forma de Frobenius. -/
122369  theorem frob_delta_eq (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122370      frob y (Delta ρ y) = frob (DeltaHalf ρ y) (DeltaHalf ρ y) := by
122371    have hS : (DeltaHalf ρ y)ᴴ = (Omega ρ)⁻¹ * yᴴ * Omega ρ := J_deltaHalf ρ y
122372    simp only [frob]
122373    rw [hS]
122374    simp only [Delta, DeltaHalf, mul_assoc]
122375    conv_rhs => rw [Matrix.trace_mul_comm]
122376    simp only [mul_assoc]
122377    rw [← mul_assoc (Omega ρ) (Omega ρ), omega_mul_self ρ hρ, ← rho_inv_eq ρ hρ]
122378  
122379  /-- [KERNEL] POSITIVIDADE do operador modular: `0 ≤ ⟨y, Δy⟩` (ordem de ℂ). -/
122380  theorem frob_delta_nonneg (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122381      0 ≤ frob y (Delta ρ y) := by
122382    rw [frob_delta_eq ρ hρ y]
122383    exact (Matrix.posSemidef_conjTranspose_mul_self (DeltaHalf ρ y)).trace_nonneg
122384  
122385  /-- [KERNEL] A mesma positividade em partes real/imaginária explícitas. -/
122386  theorem frob_delta_re_im (hρ : ρ.PosDef) (y : Matrix n n ℂ) :
122387      0 ≤ (frob y (Delta ρ y)).re ∧ (frob y (Delta ρ y)).im = 0 := by
122388    have h := frob_delta_nonneg ρ hρ y
122389    rw [Complex.nonneg_iff] at h
122390    exact ⟨h.1, h.2.symm⟩
122391  
122392  /-! ## KMS na forma de Gibbs -/
122393  
122394  /-- [KERNEL] KMS: `ω(ab) = ω(b·Δ(a))` — a condição de equilíbrio modular
122395      na forma algébrica (a continuação `t = −i` do fluxo, sem `ρ^{it}`).
122396      Pura ciclicidade do traço + cancelamento não-singular. -/
122397  theorem gibbs_kms (hρ : ρ.PosDef) (a b : Matrix n n ℂ) :
122398      gibbs ρ (a * b) = gibbs ρ (b * Delta ρ a) := by
122399    simp only [gibbs, Delta]
122400    conv_rhs => rw [Matrix.trace_mul_comm]
122401    simp only [mul_assoc]
122402    rw [Matrix.nonsing_inv_mul _ (rho_det_isUnit ρ hρ), mul_one]
122403    conv_rhs => rw [Matrix.trace_mul_comm]
122404    simp only [mul_assoc]
122405  
122406  /-- `ω(1) = 1` sse `Tr ρ = 1` — a normalização de estado é EXTERNA aos
122407      teoremas 3–6 (nota honesta: nenhum deles a usa). -/
122408  theorem gibbs_one (hτ : ρ.trace = 1) : gibbs ρ 1 = 1 := by
122409    simp only [gibbs, mul_one, hτ]
122410  
122411  /-- [KERNEL] `ω(a) = ⟨Ω, aΩ⟩`: o estado de Gibbs é o estado vetorial do
122412      vetor GNS — a ponte entre LeftRight.lean e este arquivo. -/
122413  theorem gibbs_eq_frob_omega (hρ : ρ.PosDef) (a : Matrix n n ℂ) :
122414      gibbs ρ a = frob (Omega ρ) (Lmul a (Omega ρ)) := by
122415    simp only [gibbs, frob, Lmul_apply, omega_conjTranspose]
122416    conv_rhs => rw [Matrix.trace_mul_comm]
122417    rw [mul_assoc, omega_mul_self ρ hρ, Matrix.trace_mul_comm]
122418  
122419  end
122420  
122421  end TGLExt
122422  ''',
122423      "TGLExt/GNSBridge.lean":
122424  r'''import TGLExt.VariationalInhabitant
122425  
122426  set_option autoImplicit false
122427  set_option linter.unusedSectionVars false
122428  
122429  /-!
122430  # A ponte GNS: o estado é o primitivo — a representação vem dele
122431    [TGLExt — v53, a FLEXÃO começa (Degrau 3)]
122432  
122433  A derivação do operador (v52) estabeleceu: o habitante é o FUNCIONAL; a
122434  observação é o pareamento; a representação vem do estado. A mathlib
122435  JÁ TEM a construção GNS (`PositiveLinearMap.GNS`, `gnsStarAlgHom`) e o
122436  `StandardSubspace` (com Tomita/KMS declarados como TODO do próprio
122437  arquivo da mathlib). Este arquivo constrói a PONTE:
122438  
122439  * ★ **O ESTADO DA FRONTEIRA É UM FUNCIONAL POSITIVO** (`gibbs_nonneg` +
122440    `gibbs_monotone` + `boundaryState`): `gibbs ρ` com `ρ ⪰ 0` é linear e
122441    MONÓTONO na ordem de Loewner — o par (léxico, expressão) tipado como
122442    `Matrix n n ℂ →ₚ[ℂ] ℂ`;
122443  * **A INSTANCIAÇÃO DO GNS: NEGATIVO HONESTO NOMEADO** — o GNS da
122444    mathlib existe e o funcional está pronto, mas a instanciação sobre
122445    `Matrix n n ℂ` trava no elaborador (whnf timeout na defeq da pilha de
122446    instâncias C*/completamento): FALHA NOMEADA
122447    `gns_matrix_instance_whnf_timeout` — atrito de ENGENHARIA, não de
122448    matemática. Rotas para a próxima pedra: instância global upstream, ou
122449    GNS finito sem completamento (PreGNS já é completo em dim finita).
122450  
122451  **HONESTIDADE.** O conteúdo REAL desta pedra: o estado da fronteira
122452  como funcional linear positivo TIPADO (`→ₚ[ℂ]` — o habitante no
122453  predual, v52, agora no tipo da mathlib) com positividade e monotonia
122454  [KERNEL]. A composição com o GNS contínuo fica bloqueada e NOMEADA.
122455  O que segue: Tomita/KMS no GNS (o TODO declarado da própria mathlib —
122456  `StandardSubspace`), produto cruzado contínuo, fatores. β JAMAIS
122457  entra: ρ genérico. Sem sorry, sem axiom. Negativo honesto é resultado.
122458  -/
122459  
122460  namespace TGLExt
122461  
122462  open Matrix
122463  open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator
122464  
122465  noncomputable section
122466  
122467  variable {n : Type} [Fintype n] [DecidableEq n]
122468  
122469  /-- A instância-pacote C* das matrizes, montada dos pais escopados
122470      (`Matrix.Norms.L2Operator`): o GNS da mathlib a exige inteira; os
122471      campos são EXATAMENTE as instâncias diretas (defeq por construção). -/
122472  scoped instance : NonUnitalCStarAlgebra (Matrix n n ℂ) := fast_instance% { }
122473  
122474  /-! ## A — o estado da fronteira é um funcional positivo -/
122475  
122476  /-- [KERNEL] ★ POSITIVIDADE: `gibbs ρ x ≥ 0` para `ρ, x ⪰ 0` — o estado
122477      da fronteira respeita a ordem (rota: `√ρ·x·√ρ ⪰ 0` + ciclo do
122478      traço + `√ρ·√ρ = ρ`). -/
122479  theorem gibbs_nonneg {ρ x : Matrix n n ℂ} (hρ : ρ.PosSemidef)
122480      (hx : x.PosSemidef) : 0 ≤ gibbs ρ x := by
122481    have hΩ : (Omega ρ)ᴴ = Omega ρ := omega_conjTranspose ρ
122482    have hpsd : (Omega ρ * x * (Omega ρ)ᴴ).PosSemidef :=
122483      hx.mul_mul_conjTranspose_same (Omega ρ)
122484    rw [hΩ] at hpsd
122485    have hnn : (0 : Matrix n n ℂ) ≤ ρ := nonneg_iff_posSemidef.mpr hρ
122486    have hsq : Omega ρ * Omega ρ = ρ := CFC.sqrt_mul_sqrt_self ρ hnn
122487    have htr : (Omega ρ * x * Omega ρ).trace = gibbs ρ x := by
122488      unfold gibbs
122489      rw [Matrix.trace_mul_cycle, hsq]
122490    rw [← htr]
122491    exact hpsd.trace_nonneg
122492  
122493  /-- [KERNEL] ★ MONOTONIA: `a ≤ b ⟹ gibbs ρ a ≤ gibbs ρ b` (ordem de
122494      Loewner) — o funcional da fronteira é ORDENADO: um estado genuíno. -/
122495  theorem gibbs_monotone {ρ : Matrix n n ℂ} (hρ : ρ.PosSemidef)
122496      {a b : Matrix n n ℂ} (hab : a ≤ b) : gibbs ρ a ≤ gibbs ρ b := by
122497    have hdiff : (b - a).PosSemidef := le_iff.mp hab
122498    have hsub : gibbs ρ (b - a) = gibbs ρ b - gibbs ρ a := by
122499      unfold gibbs
122500      rw [Matrix.mul_sub, Matrix.trace_sub]
122501    have h0 := gibbs_nonneg hρ hdiff
122502    rw [hsub] at h0
122503    exact sub_nonneg.mp h0
122504  
122505  /-! ## B — o funcional tipado e o GNS como termo -/
122506  
122507  /-- ★ O ESTADO DA FRONTEIRA como funcional linear positivo
122508      (`Matrix n n ℂ →ₚ[ℂ] ℂ`) — o habitante no PREDUAL, tipado. -/
122509  noncomputable def boundaryState (ρ : Matrix n n ℂ) (hρ : ρ.PosSemidef) :
122510      Matrix n n ℂ →ₚ[ℂ] ℂ :=
122511    { toFun := gibbs ρ
122512      map_add' := pairing_bilinear_right ρ
122513      map_smul' := fun c a => by simp [gibbs]
122514      monotone' := fun a b hab => gibbs_monotone hρ hab }
122515  
122516  @[simp] theorem boundaryState_apply (ρ : Matrix n n ℂ) (hρ : ρ.PosSemidef)
122517      (a : Matrix n n ℂ) : boundaryState ρ hρ a = gibbs ρ a := rfl
122518  
122519  /-! ## C — a instanciação do GNS: atrito de engenharia NOMEADO
122520  
122521  O GNS da mathlib (`PositiveLinearMap.GNS`, `gnsStarAlgHom`) existe e o
122522  funcional da fronteira está tipado acima — mas a instanciação sobre
122523  `Matrix n n ℂ` TRAVA nesta rev: `whnf timeout` (1M heartbeats, mesmo com
122524  `fast_instance%`) na defeq entre a instância-pacote C* e as diretas,
122525  através da pilha do completamento. FALHA NOMEADA:
122526  `gns_matrix_instance_whnf_timeout` — atrito de ENGENHARIA (arquitetura
122527  de instâncias), não de matemática: o funcional é positivo [KERNEL], a
122528  construção existe [mathlib], a composição está bloqueada no elaborador.
122529  Rotas para a próxima pedra: instância global upstream, ou GNS
122530  reimplementado para o caso finito (sem completamento — o PreGNS já é
122531  completo em dimensão finita). Negativo honesto é resultado. -/
````
