<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 91 de 542 · reading edition, part 91 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 122.532 a 124.013 do um.py; bytes [7103558, 7173172) da fonte (o original exato desta faixa: `curl -L -r 7103558-7173171 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0090.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0092.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0091.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
122532  
122533  end
122534  
122535  end TGLExt
122536  ''',
122537      "TGLExt/GeometryFluctuation.lean":
122538  r'''import TGLExt.GravitonPolarization
122539  import TGLExt.Ergodicity
122540  
122541  set_option autoImplicit false
122542  set_option linter.unusedSectionVars false
122543  
122544  /-!
122545  # As flutuações quânticas da geometria   [TGLExt — v49, gate 6]
122546  
122547  O gate: "a geometria deve possuir observáveis quânticos, não apenas
122548  valores médios" — flutuações Var_{ω}(ĝ), não-comutatividade onde a
122549  estrutura o exige, e o limite clássico √Var/⟨ĝ⟩ → 0. O que este arquivo
122550  PROVA [KERNEL]:
122551  
122552  * ★ **A VARIÂNCIA DO OBSERVÁVEL GEOMÉTRICO É O DEFEITO DE TRANSPORTE**
122553    (`variance_of_projection`): para qualquer projeção P e estado ω,
122554    Var_ω(P) = p(1−p) com p = ω(P) — EXATAMENTE o defeito Δ = β(1−β) do
122555    v26 ("a variância da moeda da inscrição"): a flutuação quântica da
122556    geometria É a resistência do transporte;
122557  * **A INSTÂNCIA DA FRONTEIRA** (`boundary_mean`/`boundary_variance`): no
122558    canal da matriz-S (v41), o observável de reflexão E₁₁ tem média
122559    sin²θ e variância sin²θ·cos²θ (runtime: média β, variância β(1−β));
122560  * ★ **A MEIA-NAT É A FLUTUAÇÃO MÁXIMA** (`variance_le_quarter` +
122561    `variance_eq_quarter_iff`): p(1−p) ≤ ¼ com igualdade SE E SOMENTE SE
122562    p = ½ — o ponto auto-conjugado x = 1−x (o fundamento-raiz derivado,
122563    §88.27.47) é PRECISAMENTE onde a geometria flutua ao máximo: a moeda
122564    da fronteira é justa no espelho;
122565  * ★ **A GEOMETRIA É GENUINAMENTE QUÂNTICA** (`polarization_commutator` +
122566    `polarizations_noncommute`): [h₊, h×] = 2·J ≠ 0 — as duas polarizações
122567    NÃO comutam, e o comutador fecha NO GERADOR DE HELICIDADE (o J da
122568    rotação transversal, v48): a álgebra dos observáveis geométricos
122569    fecha sobre o gerador do próprio spin-2;
122570  * ★ **O LIMITE CLÁSSICO É A LEI DOS GRANDES NÚMEROS** (`sqrt_ratio_eq` +
122571    `classical_limit`): a flutuação relativa de M modos agregados é
122572    √(M·v)/(M·m) = (√v/m)/√M → 0 — a geometria clássica emerge da
122573    quântica por agregação macroscópica, com taxa 1/√M.
122574  
122575  **HONESTIDADE.** Este é o ESQUELETO algébrico-assintótico do gate 6:
122576  variância, cota, máximo, não-comutatividade e limite clássico — em
122577  kernel. O que NÃO está aqui e segue OPEN: os operadores ĝ_μν/Â(Σ) na
122578  REDE AQFT contínua com comutadores ditados pela causalidade (a
122579  testemunha plena), e a dinâmica das flutuações (gate 5/8). No runtime
122580  (e só lá): p = β no canal da fronteira, Var = β(1−β) = Δ do v26.
122581  β JAMAIS entra aqui. Sem sorry, sem axiom. Negativo honesto é resultado.
122582  -/
122583  
122584  namespace TGLExt
122585  
122586  open Matrix Filter
122587  
122588  noncomputable section
122589  
122590  variable {n : Type} [Fintype n] [DecidableEq n]
122591  
122592  /-! ## A — a variância do observável-projeção é o defeito de transporte -/
122593  
122594  /-- [KERNEL] ★ VAR = p(1−p): para toda PROJEÇÃO P e estado ω = gibbs ρ,
122595      a variância ω(P²) − ω(P)² = ω(P)·(1 − ω(P)) — o DEFEITO DE TRANSPORTE
122596      do v26 como a flutuação quântica do observável geométrico. -/
122597  theorem variance_of_projection (ρ P : Matrix n n ℂ) (hP : P * P = P) :
122598      gibbs ρ (P * P) - (gibbs ρ P) ^ 2 = gibbs ρ P * (1 - gibbs ρ P) := by
122599    rw [hP]
122600    ring
122601  
122602  /-! ## B — a instância da fronteira: média sin²θ, variância sin²θ·cos²θ -/
122603  
122604  /-- O observável de REFLEXÃO do canal: `E₁₁ = |1⟩⟨1|`. -/
122605  def reflObs : Matrix (Fin 2) (Fin 2) ℂ := Matrix.single 1 1 1
122606  
122607  /-- `E₁₁` é projeção. -/
122608  theorem reflObs_proj : reflObs * reflObs = reflObs := by
122609    unfold reflObs
122610    ext i j
122611    fin_cases i <;> fin_cases j <;>
122612      simp [Matrix.mul_apply, Matrix.single]
122613  
122614  /-- O estado do canal lê a entrada 11: `ω_out(E₁₁) = (ρ_out)₁₁`. -/
122615  theorem gibbs_reflObs (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
122616      gibbs ρ reflObs = ρ 1 1 := by
122617    unfold gibbs reflObs
122618    rw [Matrix.trace_fin_two]
122619    simp [Matrix.mul_apply, Matrix.single]
122620  
122621  /-- [KERNEL] A MÉDIA DA FRONTEIRA: `⟨E₁₁⟩ = sin²θ` no estado de saída do
122622      canal (runtime: β — o peso refletido). -/
122623  theorem boundary_mean (θ : ℝ) :
122624      gibbs (rhoOut θ) reflObs = (Real.sin θ : ℂ) ^ 2 := by
122625    rw [gibbs_reflObs, rhoOut_one_one]
122626  
122627  /-- [KERNEL] ★ A VARIÂNCIA DA FRONTEIRA: `Var(E₁₁) = sin²θ·cos²θ` — no
122628      runtime, β(1−β) = o defeito de transporte Δ do v26: A FLUTUAÇÃO
122629      QUÂNTICA DA GEOMETRIA DE FRONTEIRA É A RESISTÊNCIA DO TRANSPORTE. -/
122630  theorem boundary_variance (θ : ℝ) :
122631      gibbs (rhoOut θ) (reflObs * reflObs) - (gibbs (rhoOut θ) reflObs) ^ 2
122632        = (Real.sin θ : ℂ) ^ 2 * (Real.cos θ : ℂ) ^ 2 := by
122633    rw [variance_of_projection (rhoOut θ) reflObs reflObs_proj, boundary_mean]
122634    have hr : 1 - Real.sin θ ^ 2 = Real.cos θ ^ 2 := by
122635      nlinarith [Real.sin_sq_add_cos_sq θ]
122636    have h : (1 : ℂ) - (Real.sin θ : ℂ) ^ 2 = (Real.cos θ : ℂ) ^ 2 := by
122637      exact_mod_cast hr
122638    rw [h]
122639  
122640  /-! ## C — a Meia-Nat é a flutuação máxima -/
122641  
122642  /-- [KERNEL] A COTA UNIVERSAL DA FLUTUAÇÃO: `p(1−p) ≤ ¼` — nenhum
122643      observável-projeção flutua mais que um quarto. -/
122644  theorem variance_le_quarter (p : ℝ) : p * (1 - p) ≤ 1 / 4 := by
122645    nlinarith [sq_nonneg (p - 1 / 2)]
122646  
122647  /-- [KERNEL] ★ A MEIA-NAT É O MÁXIMO: `p(1−p) = ¼ ⟺ p = ½` — a flutuação
122648      é máxima EXATAMENTE no ponto auto-conjugado x = 1−x (o fundamento-raiz
122649      derivado): a moeda da fronteira é justa no espelho. -/
122650  theorem variance_eq_quarter_iff (p : ℝ) : p * (1 - p) = 1 / 4 ↔ p = 1 / 2 := by
122651    constructor
122652    · intro h
122653      nlinarith [sq_nonneg (p - 1 / 2)]
122654    · intro h
122655      rw [h]
122656      norm_num
122657  
122658  /-! ## D — a geometria é genuinamente quântica: [h₊, h×] = 2·J -/
122659  
122660  /-- O gerador de helicidade `J = [[0,1],[−1,0]]` (o gerador de `rot`). -/
122661  def rotGen : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; -1, 0]
122662  
122663  /-- [KERNEL] ★ O COMUTADOR DAS POLARIZAÇÕES É O GERADOR DE HELICIDADE:
122664      `[h₊, h×] = 2·J` — os observáveis geométricos NÃO comutam, e fecham
122665      sobre o gerador do próprio spin-2 (a rotação transversal, v48). -/
122666  theorem polarization_commutator :
122667      polPlus * polCross - polCross * polPlus = (2 : ℝ) • rotGen := by
122668    unfold polPlus polCross rotGen
122669    ext i j
122670    fin_cases i <;> fin_cases j <;> simp <;> norm_num
122671  
122672  /-- [KERNEL] A NÃO-COMUTATIVIDADE: `h₊·h× ≠ h×·h₊` — a geometria
122673      transversal é QUÂNTICA (observáveis incompatíveis). -/
122674  theorem polarizations_noncommute : polPlus * polCross ≠ polCross * polPlus := by
122675    intro h
122676    have h2 : polPlus * polCross - polCross * polPlus = 0 := by
122677      rw [h]
122678      exact sub_self _
122679    rw [polarization_commutator] at h2
122680    have h3 := Matrix.ext_iff.mpr h2 0 1
122681    simp [rotGen] at h3
122682  
122683  /-! ## E — o limite clássico é a lei dos grandes números -/
122684  
122685  /-- [KERNEL] A IDENTIDADE DA AGREGAÇÃO: a flutuação relativa de M modos é
122686      `√(M·v)/(M·m) = (√v/m)/√M` — vale para TODO M (inclusive M = 0, onde
122687      ambos os lados são 0 na convenção de divisão). -/
122688  theorem sqrt_ratio_eq (v m : ℝ) (M : ℕ) :
122689      Real.sqrt ((M : ℝ) * v) / ((M : ℝ) * m)
122690        = (Real.sqrt v / m) / Real.sqrt (M : ℝ) := by
122691    rcases Nat.eq_zero_or_pos M with h | h
122692    · subst h
122693      simp
122694    · have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast h
122695      have hs : Real.sqrt ((M : ℝ) * v)
122696          = Real.sqrt (M : ℝ) * Real.sqrt v := Real.sqrt_mul (le_of_lt hMpos) v
122697      have hself : Real.sqrt (M : ℝ) * Real.sqrt (M : ℝ) = (M : ℝ) :=
122698        Real.mul_self_sqrt (le_of_lt hMpos)
122699      have hsne : Real.sqrt (M : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hMpos).ne'
122700      rw [hs]
122701      rcases eq_or_ne m 0 with hm | hm
122702      · simp [hm]
122703      · field_simp
122704        rw [sq, hself]
122705        ring
122706  
122707  /-- [KERNEL] ★ O LIMITE CLÁSSICO: `(√v/m)/√M → 0` quando `M → ∞` — a
122708      flutuação relativa da geometria agregada morre com 1/√M: a geometria
122709      CLÁSSICA emerge da quântica por agregação macroscópica (a lei dos
122710      grandes números da moeda da inscrição). -/
122711  theorem classical_limit (c : ℝ) :
122712      Tendsto (fun M : ℕ => c / Real.sqrt (M : ℝ)) atTop (nhds 0) := by
122713    have h1 : Tendsto (fun M : ℕ => Real.sqrt (M : ℝ)) atTop atTop :=
122714      Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop
122715    have h2 : Tendsto (fun M : ℕ => (Real.sqrt (M : ℝ))⁻¹) atTop (nhds 0) :=
122716      tendsto_inv_atTop_zero.comp h1
122717    have h3 := h2.const_mul c
122718    simpa [div_eq_mul_inv] using h3
122719  
122720  /-- [KERNEL] O LIMITE CLÁSSICO NA FORMA FÍSICA: `√(M·v)/(M·m) → 0` — a
122721      composição das duas peças: a identidade da agregação + a lei dos
122722      grandes números. -/
122723  theorem classical_limit_physical (v m : ℝ) :
122724      Tendsto (fun M : ℕ => Real.sqrt ((M : ℝ) * v) / ((M : ℝ) * m))
122725        atTop (nhds 0) := by
122726    have h := classical_limit (Real.sqrt v / m)
122727    exact h.congr fun M => (sqrt_ratio_eq v m M).symm
122728  
122729  end
122730  
122731  end TGLExt
122732  ''',
122733      "TGLExt/GlobalLiftLadder.lean":
122734  r'''import TGLExt.Ergodicity
122735  import TGLExt.SMatrix
122736  
122737  set_option autoImplicit false
122738  set_option linter.unusedSectionVars false
122739  
122740  /-!
122741  # A escada do GLOBAL_LIFT: densidade diádica, a obstrução do traço
122742    discreto e o canal de medição no referencial-S   [TGLExt — v45]
122743  
122744  O esqueleto KERNELIZÁVEL da derivação do operador (13/07/2026) para o
122745  núcleo contínuo do GLOBAL_LIFT — a escada `ℤ → ⋃ₙ 2⁻ⁿℤ → ℝ`:
122746  
122747  * **A DENSIDADE DIÁDICA, QUANTITATIVA** (§1 da derivação): o ponto
122748    diádico mais próximo no estágio `n` erra no máximo `2⁻ⁿ/2`
122749    (`dyadic_approx`), os estágios são encaixados (`dyadic_stage_mono`) e
122750    a aproximação CONVERGE (`dyadic_tendsto`). No contínuo [KNOWN,
122751    Takesaki/Dykema]: a densidade + continuidade forte de λ dão
122752    `(⋃ₙ Cₙ)'' = M ⋊_σ ℝ` — a parte analítica fica EXTERNA (fecho forte
122753    de von Neumann não é formalizável hoje na mathlib).
122754  
122755  * **A OBSTRUÇÃO DO TRAÇO DISCRETO** (§2 — a joia): no estágio
122756    `h = 2⁻ⁿ`, o parâmetro dual `s_h = 2π·2ⁿ` fixa o reticulado ponto a
122757    ponto (`annihilator_fixes_stage`: `e^{−i·s_h·kh} = 1`); mas a lei de
122758    escala de Takesaki `τ∘θ_s = e^{−s}·τ` então força `τ = 0` em todo
122759    elemento fixo (`DualScalingData.fixed_tau_zero`, tipada geometry-free
122760    no estilo TransportData). **A semifinitude do traço é IMPOSSÍVEL em
122761    cada estágio discreto — ela só pode emergir no fecho contínuo.** A
122762    frase "o que faltava era exatamente o contínuo" virou teorema.
122763  
122764  * **O CANAL DE MEDIÇÃO MODULAR** (§4 — o encaixe das duas pontas):
122765    `T^S_t = Ad(Sᴴ)∘D_t∘Ad(S)` é SEMIGRUPO genuíno (`sFrame_add` — v41
122766    matriz-S + v43 dephasing compostos) e CONVERGE para a esperança
122767    comprimida (`sFrame_tendsto`); o endpoint da medição é a diagonal
122768    `(cos²θ, sin²θ)` (`dephased_rhoOut_*`) — a matriz-S gera a distinção,
122769    o dephasing a inscreve como peso.
122770  
122771  **HONESTIDADE.** θ e taxas GENÉRICOS; `sin²θ_M = β` e a taxa de Davies
122772  `β·gap` são leituras de RUNTIME — β JAMAIS entra aqui. O que NÃO está
122773  aqui e segue ABERTO: o fecho forte de von Neumann da escada (EXTERNO,
122774  [KNOWN-COMPOSED]); o iso de estágio `Cₙ ≅ M⋊_{σ_h}ℤ` [KNOWN, ação
122775  induzida]; T1-colapso ao KMS (exige centralizador trivial = ergodicidade
122776  do ESTADO — nomeada, condicional); a testemunha III₁ plena
122777  (`canonicalFullTGLWitness`) e o P_F covariante com `0 < τ(P_F) < ∞`
122778  (o resíduo físico preciso). Sem sorry, sem axiom. Negativo honesto é
122779  resultado.
122780  -/
122781  
122782  namespace TGLExt
122783  
122784  open Matrix NormedSpace Filter
122785  
122786  noncomputable section
122787  
122788  /-! ## A — a densidade diádica, quantitativa (§1) -/
122789  
122790  /-- O ponto diádico mais próximo de `t` no estágio `n`: `round(t·2ⁿ)/2ⁿ`. -/
122791  def dyadicNearest (t : ℝ) (n : ℕ) : ℝ := (round (t * 2 ^ n) : ℝ) / 2 ^ n
122792  
122793  /-- [KERNEL] A MALHA DIÁDICA ERRA NO MÁXIMO `2⁻ⁿ/2`: a forma
122794      QUANTITATIVA da densidade de `⋃ₙ 2⁻ⁿℤ` em ℝ — o degrau `n` da
122795      escada aproxima qualquer tempo real com erro `≤ h/2`. -/
122796  theorem dyadic_approx (t : ℝ) (n : ℕ) :
122797      |t - dyadicNearest t n| ≤ ((2 : ℝ) ^ n)⁻¹ / 2 := by
122798    have h2 : (0 : ℝ) < 2 ^ n := by positivity
122799    have key : t - dyadicNearest t n
122800        = (t * 2 ^ n - (round (t * 2 ^ n) : ℝ)) / 2 ^ n := by
122801      unfold dyadicNearest
122802      field_simp
122803    have h := abs_sub_round (t * 2 ^ n)
122804    have hfin : |t * 2 ^ n - (round (t * 2 ^ n) : ℝ)| / 2 ^ n ≤ (1 / 2) / 2 ^ n := by
122805      gcongr
122806    have hEq : (1 / 2 : ℝ) / 2 ^ n = ((2 : ℝ) ^ n)⁻¹ / 2 := by
122807      simp [div_eq_mul_inv, mul_comm]
122808    rw [key, abs_div, abs_of_pos h2]
122809    linarith
122810  
122811  /-- [KERNEL] OS ESTÁGIOS SÃO ENCAIXADOS: `k/2ⁿ = 2k/2ⁿ⁺¹` — cada ponto
122812      do degrau `n` vive no degrau `n+1` (a monotonia `Cₙ ⊂ Cₙ₊₁`). -/
122813  theorem dyadic_stage_mono (k : ℤ) (n : ℕ) :
122814      (k : ℝ) / 2 ^ n = ((2 * k : ℤ) : ℝ) / 2 ^ (n + 1) := by
122815    push_cast
122816    rw [pow_succ]
122817    field_simp
122818  
122819  /-- [KERNEL] A ESCADA CONVERGE: `dyadicNearest t n → t` — todo tempo
122820      real é limite da sua sombra diádica (a densidade como limite;
122821      no contínuo, com a continuidade forte de λ [KNOWN], isto é o que
122822      gera o core ℝ a partir dos degraus ℤ). -/
122823  theorem dyadic_tendsto (t : ℝ) :
122824      Tendsto (fun n : ℕ => dyadicNearest t n) atTop (nhds t) := by
122825    have hb : Tendsto (fun n : ℕ => ((2 : ℝ)⁻¹) ^ n * (1 / 2)) atTop (nhds 0) := by
122826      have h0 : (0 : ℝ) ≤ 2⁻¹ := by norm_num
122827      have h1 : (2 : ℝ)⁻¹ < 1 := by norm_num
122828      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const (1 / 2 : ℝ)
122829    have hle : ∀ n : ℕ, |dyadicNearest t n - t| ≤ ((2 : ℝ)⁻¹) ^ n * (1 / 2) := by
122830      intro n
122831      have h1 := dyadic_approx t n
122832      have hEq : ((2 : ℝ)⁻¹) ^ n * (1 / 2) = ((2 : ℝ) ^ n)⁻¹ / 2 := by
122833        simp [inv_pow, div_eq_mul_inv, mul_comm]
122834      rw [abs_sub_comm, hEq]
122835      exact h1
122836    rw [Metric.tendsto_atTop]
122837    intro eps heps
122838    rcases (Metric.tendsto_atTop.mp hb) eps heps with ⟨N, hN⟩
122839    refine ⟨N, fun n hn => ?_⟩
122840    have h1 := hN n hn
122841    have h2 : ((2 : ℝ)⁻¹) ^ n * (1 / 2) < eps := by
122842      have : |((2 : ℝ)⁻¹) ^ n * (1 / 2) - 0| < eps := by
122843        simpa [Real.dist_eq] using h1
122844      have hpos : (0 : ℝ) ≤ ((2 : ℝ)⁻¹) ^ n * (1 / 2) := by positivity
122845      rwa [sub_zero, abs_of_nonneg hpos] at this
122846    calc dist (dyadicNearest t n) t = |dyadicNearest t n - t| := Real.dist_eq _ _
122847      _ ≤ ((2 : ℝ)⁻¹) ^ n * (1 / 2) := hle n
122848      _ < eps := h2
122849  
122850  /-! ## B — o aniquilador do estágio e a obstrução do traço discreto (§2) -/
122851  
122852  /-- [KERNEL] O ANIQUILADOR DO ESTÁGIO: em `h = 2⁻ⁿ`, o parâmetro dual
122853      `s_h = 2π·2ⁿ` fixa TODO o reticulado: `e^{−i·s_h·(k·h)} = 1` para
122854      todo `k ∈ ℤ` — a ação dual em `s_h` age trivialmente no degrau `n`. -/
122855  theorem annihilator_fixes_stage (n : ℕ) (k : ℤ) :
122856      Complex.exp (-Complex.I * (2 * (Real.pi : ℂ) * 2 ^ n)
122857        * ((k : ℂ) * ((2 : ℂ) ^ n)⁻¹)) = 1 := by
122858    have h2 : ((2 : ℂ) ^ n) ≠ 0 := pow_ne_zero n two_ne_zero
122859    have harg : -Complex.I * (2 * (Real.pi : ℂ) * 2 ^ n) * ((k : ℂ) * ((2 : ℂ) ^ n)⁻¹)
122860        = ((-k : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
122861      push_cast
122862      field_simp
122863    rw [harg, Complex.exp_int_mul_two_pi_mul_I]
122864  
122865  /-- [KERNEL] ESCALA ≠ 1 MATA O VALOR FIXO (o passo algébrico da
122866      obstrução): se `x = c·x` com `c ≠ 1`, então `x = 0`. -/
122867  theorem scaling_fixed_eq_zero {c x : ℝ} (hc : c ≠ 1) (h : x = c * x) : x = 0 := by
122868    have h1 : (1 - c) * x = 0 := by linarith
122869    rcases mul_eq_zero.mp h1 with h2 | h2
122870    · exact absurd (by linarith : c = 1) hc
122871    · exact h2
122872  
122873  /-- OS DADOS DA ESCALA DUAL (geometry-free, estilo TransportData): um
122874      funcional `τ`, uma família `θ_s` e a LEI DE ESCALA de Takesaki
122875      `τ∘θ_s = e^{−s}·τ`. [Os campos são DADOS; no core real, `τ` é o
122876      traço canônico e `θ` a ação dual — KNOWN, Takesaki 1973.] -/
122877  structure DualScalingData (M : Type) where
122878    /-- O funcional (no core: o traço canônico). -/
122879    tau : M → ℝ
122880    /-- A família de transformações (no core: a ação dual `θ_s`). -/
122881    theta : ℝ → M → M
122882    /-- A LEI DE ESCALA de Takesaki: `τ(θ_s(m)) = e^{−s}·τ(m)`. -/
122883    scaling : ∀ (s : ℝ) (m : M), tau (theta s m) = Real.exp (-s) * tau m
122884  
122885  /-- [KERNEL] ★ A OBSTRUÇÃO DO ESTÁGIO DISCRETO: qualquer elemento fixado
122886      por `θ_{s₀}` com `s₀ > 0` tem `τ = 0`. Com o aniquilador
122887      `s₀ = 2π·2ⁿ` (que fixa o degrau `n` inteiro), NENHUM degrau discreto
122888      porta um elemento de traço finito positivo — **a semifinitude do
122889      traço só pode emergir no fecho contínuo**. O no-go
122890      `dualInvariant_PF_no_go` da casa deixa de ser obstáculo e vira
122891      bússola: o canto `P_F` deve ser fixado pelo fluxo INTERNALIZADO
122892      `Ad λ(s)` (τ-preservante), jamais pela ação dual. -/
122893  theorem DualScalingData.fixed_tau_zero {M : Type} (D : DualScalingData M)
122894      {s₀ : ℝ} (hs : 0 < s₀) {m : M} (hfix : D.theta s₀ m = m) : D.tau m = 0 := by
122895    have h := D.scaling s₀ m
122896    rw [hfix] at h
122897    have hlt : Real.exp (-s₀) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
122898    exact scaling_fixed_eq_zero (ne_of_lt hlt) h
122899  
122900  /-- [KERNEL] O corolário diádico: com `s₀ = 2π·2ⁿ`, todo elemento do
122901      degrau `n` fixado pela ação dual tem `τ = 0`. -/
122902  theorem DualScalingData.dyadic_stage_tau_zero {M : Type} (D : DualScalingData M)
122903      (n : ℕ) {m : M} (hfix : D.theta (2 * Real.pi * 2 ^ n) m = m) : D.tau m = 0 :=
122904    D.fixed_tau_zero (by positivity) hfix
122905  
122906  /-! ## C — o canal de medição no referencial-S (§4: v41 + v43 encaixados) -/
122907  
122908  /-- O SEMIGRUPO NO REFERENCIAL DA MATRIZ-S:
122909      `T^S_t = Ad(Sᴴ)∘D_t∘Ad(S)` — o encaixe exato das duas pontas já
122910      provadas no kernel (matriz-S v41 + dephasing v43). -/
122911  def sFrame (θ : ℝ) (g : Fin 2 → Fin 2 → ℝ) (t : ℝ)
122912      (x : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
122913    (Smat θ)ᴴ * dephase g t (Smat θ * x * (Smat θ)ᴴ) * Smat θ
122914  
122915  /-- `T^S_0 = id`. -/
122916  theorem sFrame_zero (θ : ℝ) (g : Fin 2 → Fin 2 → ℝ)
122917      (x : Matrix (Fin 2) (Fin 2) ℂ) : sFrame θ g 0 x = x := by
122918    unfold sFrame
122919    rw [dephase_zero]
122920    simp only [← mul_assoc]
122921    rw [Smat_conjTranspose_mul, one_mul, mul_assoc, Smat_conjTranspose_mul, mul_one]
122922  
122923  /-- [KERNEL] LEI DE SEMIGRUPO NO REFERENCIAL-S: `T^S_{s+t} = T^S_s∘T^S_t`
122924      — a composição v41+v43 é um semigrupo GENUÍNO (a família de medição
122925      `D_t∘Ad(S)` sozinha não é; o referencial-S conserta). -/
122926  theorem sFrame_add (θ : ℝ) (g : Fin 2 → Fin 2 → ℝ) (s t : ℝ)
122927      (x : Matrix (Fin 2) (Fin 2) ℂ) :
122928      sFrame θ g (s + t) x = sFrame θ g s (sFrame θ g t x) := by
122929    unfold sFrame
122930    have hinner : Smat θ * ((Smat θ)ᴴ * dephase g t (Smat θ * x * (Smat θ)ᴴ) * Smat θ)
122931          * (Smat θ)ᴴ
122932        = dephase g t (Smat θ * x * (Smat θ)ᴴ) := by
122933      simp only [← mul_assoc]
122934      rw [Smat_mul_conjTranspose, one_mul, mul_assoc, Smat_mul_conjTranspose, mul_one]
122935    rw [hinner, ← dephase_add]
122936  
122937  /-- [KERNEL] CONVERGÊNCIA NO REFERENCIAL-S:
122938      `T^S_t(x) → Ad(Sᴴ)∘E_D∘Ad(S)(x)` — o semigrupo composto converge
122939      para a esperança condicional comprimida pelo canal: U (matriz-S) +
122940      T1 (dephasing) = canal modular de medição. -/
122941  theorem sFrame_tendsto (θ : ℝ) (g : Fin 2 → Fin 2 → ℝ) (hg0 : ∀ i, g i i = 0)
122942      (hgpos : ∀ i j, i ≠ j → 0 < g i j) (x : Matrix (Fin 2) (Fin 2) ℂ) :
122943      Tendsto (fun t => sFrame θ g t x) atTop
122944        (nhds ((Smat θ)ᴴ * diagExpect (Smat θ * x * (Smat θ)ᴴ) * Smat θ)) := by
122945    have h := dephase_tendsto_expectation g hg0 hgpos (Smat θ * x * (Smat θ)ᴴ)
122946    have hcont : Continuous fun y : Matrix (Fin 2) (Fin 2) ℂ => (Smat θ)ᴴ * y * Smat θ :=
122947      (continuous_const.matrix_mul continuous_id).matrix_mul continuous_const
122948    exact ((hcont.tendsto _).comp h : _)
122949  
122950  /-- [KERNEL] O ENDPOINT DA MEDIÇÃO, peso transmitido:
122951      `E_D(ρ_out)₀₀ = cos²θ` (runtime: `1−β`). -/
122952  theorem dephased_rhoOut_zero_zero (θ : ℝ) :
122953      diagExpect (rhoOut θ) 0 0 = (Real.cos θ : ℂ) ^ 2 := by
122954    rw [show diagExpect (rhoOut θ) 0 0 = rhoOut θ 0 0 by
122955      simp [diagExpect, Matrix.diag_apply]]
122956    exact rhoOut_zero_zero θ
122957  
122958  /-- [KERNEL] O ENDPOINT DA MEDIÇÃO, peso refletido:
122959      `E_D(ρ_out)₁₁ = sin²θ` — NO RUNTIME (e só lá): `sin²θ_M = β`. A
122960      matriz-S gera a distinção; o dephasing a inscreve como peso. -/
122961  theorem dephased_rhoOut_one_one (θ : ℝ) :
122962      diagExpect (rhoOut θ) 1 1 = (Real.sin θ : ℂ) ^ 2 := by
122963    rw [show diagExpect (rhoOut θ) 1 1 = rhoOut θ 1 1 by
122964      simp [diagExpect, Matrix.diag_apply]]
122965    exact rhoOut_one_one θ
122966  
122967  /-- [KERNEL] O CANAL DE MEDIÇÃO MODULAR CONVERGE:
122968      `D_t(ρ_out(θ)) → E_D(ρ_out(θ))` — o estado puro de saída do canal
122969      v41 defasa (v43) para a mistura diagonal `(cos²θ, sin²θ)`. -/
122970  theorem measurement_channel_endpoint (θ : ℝ) (g : Fin 2 → Fin 2 → ℝ)
122971      (hg0 : ∀ i, g i i = 0) (hgpos : ∀ i j, i ≠ j → 0 < g i j) :
122972      Tendsto (fun t => dephase g t (rhoOut θ)) atTop
122973        (nhds (diagExpect (rhoOut θ))) :=
122974    dephase_tendsto_expectation g hg0 hgpos (rhoOut θ)
122975  
122976  end
122977  
122978  end TGLExt
122979  ''',
122980      "TGLExt/GravitonPolarization.lean":
122981  r'''import TGLExt.SMatrix
122982  
122983  set_option autoImplicit false
122984  set_option linter.unusedSectionVars false
122985  
122986  /-!
122987  # O gráviton observável: cinemática de spin-2 em kernel   [TGLExt — v48, gate 7]
122988  
122989  A leitura da casa (FECHAMENTO_MATRIZ_S_CORE_II.md): **gráviton fundamental
122990  = I** (o operador que conserva 1=1; atravessa σ_t, J, Δ sem deformar; custo
122991  zero) e **gráviton observável = δI_modular** (a excitação em torno da
122992  identidade). O que este arquivo PROVA [KERNEL]:
122993  
122994  * **DUAS POLARIZAÇÕES FÍSICAS**: o plano transversal carrega exatamente
122995    duas polarizações — `polPlus = diag(1,−1)` e `polCross = offdiag(1,1)`,
122996    simétricas e SEM TRAÇO; toda simétrica sem traço 2×2 é combinação delas
122997    (`polarization_decomposition`) e elas são independentes
122998    (`polarizations_independent`);
122999  * ★ **HELICIDADE ±2 COMO TEOREMA** (`rot_conj_polPlus/Cross`): sob a
123000    rotação transversal de ângulo θ, o dubleto (h₊, h×) gira em **2θ** —
123001    `Rᵀh₊R = cos(2θ)h₊ + sin(2θ)h×` — o DOBRO do ângulo: spin 2;
123002  * **O MODO-TRAÇO É INVARIANTE** (`rot_conj_one`): `Rᵀ·1·R = 1` — a
123003    identidade não gira (spin 0): o gráviton FUNDAMENTAL atravessa a
123004    rotação sem deformar, exatamente como atravessa o fluxo modular
123005    (`sigma_one`, kernel v43) — custo zero;
123006  * **INVARIÂNCIA DE GAUGE DO CONTEÚDO TT** (`gauge_transverse_zero`): para
123007    o vetor de onda NULO `k = (1,0,0,1)` (propagação causal:
123008    `minkNorm4_nullK`), a transformação de gauge linearizada
123009    `h ↦ h + k⊗ξ + ξ⊗k` NÃO toca o bloco transversal — as duas
123010    polarizações são o conteúdo físico invariante;
123011  * **O CÁLCULO DA EXCITAÇÃO** (`excite A x = Ax − xA`):
123012    `excite_one_zero` — **a identidade não se excita: δ_A(1) = 0, o
123013    gráviton fundamental não custa** (a face algébrica do H_eff = 0 e da
123014    masslessness); `excite_leibniz` — a excitação é DERIVAÇÃO (o mecanismo
123015    curvatura-por-comutador do E11/v16, razão medida 0,9970); e
123016    `Smat_sub_one` — o desvio da matriz-S da identidade é GERADO por G
123017    (`Smat θ − 1 = (cosθ−1)•1 + sinθ•G`): δI_modular no canal da fronteira
123018    tem gerador G com G² = −1.
123019  
123020  **HONESTIDADE.** Isto é a CINEMÁTICA de spin-2 (contagem, helicidade,
123021  gauge, excitação) — em kernel. O que NÃO está aqui e segue com estatuto:
123022  a DINÂMICA (equação de onda de □h̄=0 derivada da ação modular — gate 5,
123023  Lovelock/Jacobson E7 [CONDITIONAL]); o gráviton INTERAGENTE, fantasmas e
123024  renormalização (gate 8, OPEN); amplitudes (OPEN). No runtime (e só lá):
123025  sin²θ_M = β lê o custo da excitação de fronteira. β JAMAIS entra aqui.
123026  Sem sorry, sem axiom. Negativo honesto é resultado.
123027  -/
123028  
123029  namespace TGLExt
123030  
123031  open Matrix
123032  
123033  noncomputable section
123034  
123035  /-! ## A — as duas polarizações do plano transversal -/
123036  
123037  /-- A polarização `+`: `h₊ = diag(1, −1)`. -/
123038  def polPlus : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
123039  
123040  /-- A polarização `×`: `h× = offdiag(1, 1)`. -/
123041  def polCross : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
123042  
123043  /-- `h₊` é simétrica. -/
123044  theorem polPlus_symm : polPlusᵀ = polPlus := by
123045    unfold polPlus
123046    ext i j
123047    fin_cases i <;> fin_cases j <;> simp
123048  
123049  /-- `h×` é simétrica. -/
123050  theorem polCross_symm : polCrossᵀ = polCross := by
123051    unfold polCross
123052    ext i j
123053    fin_cases i <;> fin_cases j <;> simp
123054  
123055  /-- `h₊` é SEM TRAÇO. -/
123056  theorem polPlus_traceless : polPlus.trace = 0 := by
123057    simp [polPlus, Matrix.trace_fin_two]
123058  
123059  /-- `h×` é SEM TRAÇO. -/
123060  theorem polCross_traceless : polCross.trace = 0 := by
123061    simp [polCross, Matrix.trace_fin_two]
123062  
123063  /-- [KERNEL] ★ EXATAMENTE DUAS POLARIZAÇÕES: toda matriz 2×2 SIMÉTRICA e
123064      SEM TRAÇO é combinação de `h₊` e `h×` — o espaço físico transversal
123065      tem dimensão DOIS (os dois graus de liberdade do gráviton). -/
123066  theorem polarization_decomposition (h : Matrix (Fin 2) (Fin 2) ℝ)
123067      (hsym : hᵀ = h) (htr : h.trace = 0) :
123068      h = h 0 0 • polPlus + h 0 1 • polCross := by
123069    have h10 : h 1 0 = h 0 1 := by
123070      have := Matrix.ext_iff.mpr hsym 0 1
123071      simpa [Matrix.transpose_apply] using this
123072    have h11 : h 1 1 = -(h 0 0) := by
123073      have := htr
123074      rw [Matrix.trace_fin_two] at this
123075      linarith
123076    ext i j
123077    fin_cases i <;> fin_cases j <;>
123078      simp [polPlus, polCross, h10, h11]
123079  
123080  /-- [KERNEL] AS POLARIZAÇÕES SÃO INDEPENDENTES: `a•h₊ + b•h× = 0 ⟹ a = b = 0`. -/
123081  theorem polarizations_independent (a b : ℝ)
123082      (h : a • polPlus + b • polCross = 0) : a = 0 ∧ b = 0 := by
123083    have h00 := Matrix.ext_iff.mpr h 0 0
123084    have h01 := Matrix.ext_iff.mpr h 0 1
123085    simp [polPlus, polCross] at h00 h01
123086    exact ⟨h00, h01⟩
123087  
123088  /-! ## B — helicidade ±2: o dubleto gira no DOBRO do ângulo -/
123089  
123090  /-- A rotação transversal `R(θ) = [[cos, sin], [−sin, cos]]`. -/
123091  def rot (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
123092    !![Real.cos θ, Real.sin θ; -Real.sin θ, Real.cos θ]
123093  
123094  /-- Lei de grupo da rotação. -/
123095  theorem rot_add (a b : ℝ) : rot a * rot b = rot (a + b) := by
123096    unfold rot
123097    ext i j
123098    fin_cases i <;> fin_cases j <;>
123099      simp [Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;>
123100      ring
123101  
123102  /-- [KERNEL] ★ HELICIDADE +2, componente `+`:
123103      `R(θ)ᵀ·h₊·R(θ) = cos(2θ)·h₊ + sin(2θ)·h×` — a polarização gira no
123104      DOBRO do ângulo: SPIN 2 como teorema de kernel. -/
123105  theorem rot_conj_polPlus (θ : ℝ) :
123106      (rot θ)ᵀ * polPlus * rot θ
123107        = Real.cos (2 * θ) • polPlus + Real.sin (2 * θ) • polCross := by
123108    unfold rot polPlus polCross
123109    ext i j
123110    fin_cases i <;> fin_cases j <;>
123111      simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
123112        Real.cos_two_mul, Real.sin_two_mul] <;>
123113      nlinarith [Real.sin_sq_add_cos_sq θ]
123114  
123115  /-- [KERNEL] ★ HELICIDADE +2, componente `×`:
123116      `R(θ)ᵀ·h×·R(θ) = −sin(2θ)·h₊ + cos(2θ)·h×` — o dubleto (h₊, h×) é a
123117      representação de peso 2 do grupo de rotações transversais. -/
123118  theorem rot_conj_polCross (θ : ℝ) :
123119      (rot θ)ᵀ * polCross * rot θ
123120        = -Real.sin (2 * θ) • polPlus + Real.cos (2 * θ) • polCross := by
123121    unfold rot polPlus polCross
123122    ext i j
123123    fin_cases i <;> fin_cases j <;>
123124      simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
123125        Real.cos_two_mul, Real.sin_two_mul] <;>
123126      nlinarith [Real.sin_sq_add_cos_sq θ]
123127  
123128  /-- [KERNEL] O MODO-TRAÇO NÃO GIRA: `R(θ)ᵀ·1·R(θ) = 1` — a identidade é
123129      invariante (spin 0): o gráviton FUNDAMENTAL atravessa a rotação como
123130      atravessa o fluxo modular (`sigma_one`) — sem deformar, custo zero. -/
123131  theorem rot_conj_one (θ : ℝ) : (rot θ)ᵀ * 1 * rot θ = 1 := by
123132    unfold rot
123133    ext i j
123134    fin_cases i <;> fin_cases j <;>
123135      simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two] <;>
123136      nlinarith [Real.sin_sq_add_cos_sq θ]
123137  
123138  /-! ## C — gauge: o conteúdo transversal-sem-traço é físico -/
123139  
123140  /-- O vetor de onda NULO ao longo de z: `k = (1, 0, 0, 1)` (coordenadas
123141      (t,x,y,z); as transversais são os índices 1 e 2). -/
123142  def nullK : Fin 4 → ℝ := ![1, 0, 0, 1]
123143  
123144  /-- A norma de Minkowski em 3+1 (assinatura (+,−,−,−)). -/
123145  def minkNorm4 (k : Fin 4 → ℝ) : ℝ :=
123146    k 0 ^ 2 - k 1 ^ 2 - k 2 ^ 2 - k 3 ^ 2
123147  
123148  /-- [KERNEL] PROPAGAÇÃO CAUSAL: o vetor de onda é NULO — `⟨k,k⟩ = 0`
123149      (a face algébrica de `□h̄ = 0` para a onda plana). -/
123150  theorem minkNorm4_nullK : minkNorm4 nullK = 0 := by
123151    simp [minkNorm4, nullK]
123152  
123153  /-- A transformação de GAUGE linearizada da onda plana:
123154      `δh_μν = k_μ·ξ_ν + ξ_μ·k_ν` (a parte algébrica de `∂_μξ_ν + ∂_νξ_μ`). -/
123155  def gaugeSym (k ξ : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
123156    Matrix.of fun μ ν => k μ * ξ ν + ξ μ * k ν
123157  
123158  /-- A variação de gauge é simétrica. -/
123159  theorem gaugeSym_symmetric (k ξ : Fin 4 → ℝ) : (gaugeSym k ξ)ᵀ = gaugeSym k ξ := by
123160    ext μ ν
123161    show gaugeSym k ξ ν μ = gaugeSym k ξ μ ν
123162    simp only [gaugeSym, Matrix.of_apply]
123163    ring
123164  
123165  /-- [KERNEL] ★ O BLOCO TRANSVERSAL É INVARIANTE DE GAUGE: para o k nulo ao
123166      longo de z (sem componentes transversais), `δh_ij = 0` nos índices
123167      transversais `i, j ∈ {1, 2}` — NENHUMA transformação de gauge toca as
123168      duas polarizações físicas: h₊ e h× são o conteúdo observável. -/
123169  theorem gauge_transverse_zero (ξ : Fin 4 → ℝ) {i j : Fin 4}
123170      (hi : i = 1 ∨ i = 2) (hj : j = 1 ∨ j = 2) :
123171      gaugeSym nullK ξ i j = 0 := by
123172    have hki : nullK i = 0 := by
123173      rcases hi with h | h <;> subst h <;> simp [nullK]
123174    have hkj : nullK j = 0 := by
123175      rcases hj with h | h <;> subst h <;> simp [nullK]
123176    simp [gaugeSym, hki, hkj]
123177  
123178  /-! ## D — a excitação modular: δI = comutador; a identidade não custa -/
123179  
123180  variable {n : Type} [Fintype n] [DecidableEq n]
123181  
123182  /-- A EXCITAÇÃO de primeira ordem em torno da identidade gerada por `A`:
123183      `δ_A(x) = Ax − xA = [A, x]` (a variação de `Ad(e^{εA})` em `ε = 0`). -/
123184  def excite (A x : Matrix n n ℂ) : Matrix n n ℂ := A * x - x * A
123185  
123186  /-- [KERNEL] ★ A IDENTIDADE NÃO SE EXCITA: `δ_A(1) = 0` para TODO gerador
123187      `A` — o gráviton fundamental (= I) não custa: nenhuma excitação
123188      modular o move (a face algébrica do custo zero / masslessness). -/
123189  theorem excite_one_zero (A : Matrix n n ℂ) : excite A 1 = 0 := by
123190    simp [excite]
123191  
123192  /-- [KERNEL] A EXCITAÇÃO É DERIVAÇÃO (Leibniz):
123193      `δ_A(xy) = δ_A(x)·y + x·δ_A(y)` — o mecanismo curvatura-por-comutador
123194      (E11/v16: F ~ ½[M, h], razão medida 0,9970) é a regra de Leibniz da
123195      excitação modular. -/
123196  theorem excite_leibniz (A x y : Matrix n n ℂ) :
123197      excite A (x * y) = excite A x * y + x * excite A y := by
123198    simp only [excite]
123199    noncomm_ring
123200  
123201  /-- [KERNEL] δI NO CANAL DA FRONTEIRA: o desvio da matriz-S da identidade
123202      é GERADO por `G`: `S(θ) − 1 = (cosθ − 1)•1 + sinθ•G` — a excitação
123203      observável do canal (G² = −1, v41). No runtime: sin²θ_M = β lê o
123204      custo da excitação de fronteira. -/
123205  theorem Smat_sub_one (θ : ℝ) :
123206      Smat θ - 1 = ((Real.cos θ - 1 : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)
123207        + ((Real.sin θ : ℝ) : ℂ) • Grot := by
123208    unfold Smat
123209    push_cast
123210    module
123211  
123212  end
123213  
123214  end TGLExt
123215  ''',
123216      "TGLExt/HilbertHome.lean":
123217  r'''import TGLExt.CovariantCorner
123218  
123219  set_option autoImplicit false
123220  set_option linter.unusedSectionVars false
123221  
123222  /-!
123223  # A morada é o pacote de Hilbert: as quatro propriedades DERIVADAS
123224    [TGLExt — v56, a Resposta 6 do especialista auditada e kernelizada]
123225  
123226  A Resposta 6 (`RESPOSTA_Q6_MORADA_PACOTE_HILBERT.md`) reorganiza o
123227  levantamento: a MORADA é o pacote de fibras de Hilbert L²(C_𝒪, τ_𝒪); o NOME
123228  é a seção Ω; o VERBO é o transporte da conexão; o HABITANTE é o subpacote
123229  ker 𝒟 (não um ponto espectral); o CANTO é a projeção ortogonal derivada
123230  P_F(𝒪) = proj_{ker 𝒟_𝒪}; e as quatro condições do teorema do canto SEGUEM
123231  dos entrelaçamentos de 𝒟. A interface-alvo que o especialista enviou
123232  (`HilbertHomeGlobalLift.lean`, NÃO selada por ele) postulava as quatro
123233  propriedades como CAMPOS — trivialmente habitável (lição v22/v23) e com a
123234  isotonia = `True` placeholder. Esta pedra INVERTE o desenho: só os
123235  ENTRELAÇAMENTOS são hipóteses; as propriedades são TEOREMAS — e valem em
123236  dimensão INFINITA (a primeira pedra do programa fora da sombra finita):
123237  
123238  * ★ `ker_map_of_intertwine` — o entrelaçamento `D₂∘U = V∘D₁` (U equivalência
123239    isométrica, V isometria) transporta o NÚCLEO: `U(ker D₁) = ker D₂`;
123240  * ★ `starProjection_ker_covariant` — COVARIÂNCIA EXTERNA derivada:
123241    `P_{ker D₂} = U ∘ P_{ker D₁} ∘ U⁻¹` (pointwise; via
123242    `Submodule.starProjection_map_apply` da mathlib);
123243  * ★ `starProjection_ker_internal_fix` — INVARIÂNCIA INTERNA derivada:
123244    `D∘U = V∘D ⟹ P∘U = U∘P` (o transporte interno fixa o canto);
123245  * ★ `starProjection_ker_isotone` — ISOTONIA derivada: a inclusão isométrica
123246    entrelaçada leva núcleo em núcleo e o canto maior FIXA a imagem do menor
123247    (`P₂(ιx) = ιx` — a forma pontual de `ι P₁ ι* ⪯ P₂`);
123248  * `lagrangian_zero_iff_mem_ker` — a PALAVRA no pacote: `‖Dx‖ = 0 ⟺ x ∈ ker D`
123249    (EL seleciona o subpacote, agora em Hilbert genérico);
123250  * `HilbertHomeData` — a morada TIPADA: fibras + locks + transportes com
123251    entrelaçamentos como únicos campos-lei; `PF` é DEF (derivada), com os
123252    três teoremas `PF_*` como leitura; `BreuerTraceData` — a camada analítica
123253    0 < τ(P_F) < ∞ como DADOS declarados [KNOWN-EXTERNO: Breuer 1968/69,
123254    fora da mathlib — jamais fingida como prova];
123255  * ★ `solder_recovers_curvature` — a SOLDA: ρ* injetiva ⟹ F determina R
123256    único (a recuperação `R = ρ*⁻¹(F_∇)` é bem-posta).
123257  
123258  HONESTIDADE. O que esta pedra NÃO faz: construir o pacote a partir da rede
123259  III₁ — o próprio especialista o declara ("o conteúdo não trivial é construir
123260  o pacote"). O teorema aberto é agora ÚNICO e nomeado:
123261  `TGL_SOLDERED_BREUER_HILBERT_PACKAGE` — a existência canônica de
123262  (𝒟_𝒪, transportes, τ, solda) derivada de ω(I)=1. Gravidade quântica
123263  comprovada incondicionalmente: AINDA NÃO. β JAMAIS entra. Sem sorry, sem
123264  axiom. Negativo honesto é resultado.
123265  -/
123266  
123267  namespace TGLExt
123268  
123269  open Submodule
123270  open scoped ENNReal
123271  
123272  noncomputable section
123273  
123274  variable {H₁ H₂ W₁ W₂ : Type}
123275    [NormedAddCommGroup H₁] [InnerProductSpace ℂ H₁] [CompleteSpace H₁]
123276    [NormedAddCommGroup H₂] [InnerProductSpace ℂ H₂] [CompleteSpace H₂]
123277    [NormedAddCommGroup W₁] [NormedSpace ℂ W₁]
123278    [NormedAddCommGroup W₂] [NormedSpace ℂ W₂]
123279  
123280  /-! ## A — o núcleo transportado e as projeções derivadas (dimensão infinita OK) -/
123281  
123282  /-- [KERNEL] ★ O ENTRELAÇAMENTO TRANSPORTA O NÚCLEO: se `D₂∘U = V∘D₁` com
123283      `U` equivalência isométrica e `V` isometria (injetiva), então
123284      `U(ker D₁) = ker D₂` — o subpacote físico é levado exatamente no
123285      subpacote físico. -/
123286  theorem ker_map_of_intertwine (U : H₁ ≃ₗᵢ[ℂ] H₂) (D₁ : H₁ →L[ℂ] W₁)
123287      (D₂ : H₂ →L[ℂ] W₂) (V : W₁ →ₗᵢ[ℂ] W₂)
123288      (h : ∀ x, D₂ (U x) = V (D₁ x)) :
123289      D₁.ker.map (U.toLinearEquiv : H₁ →ₗ[ℂ] H₂) = D₂.ker := by
123290    ext y
123291    simp only [Submodule.mem_map, LinearMap.mem_ker, ContinuousLinearMap.coe_coe]
123292    constructor
123293    · rintro ⟨x, hx0, rfl⟩
123294      show D₂ (U x) = 0
123295      rw [h x, hx0, map_zero]
123296    · intro hy
123297      refine ⟨U.symm y, ?_, ?_⟩
123298      · have hUy := h (U.symm y)
123299        rw [U.apply_symm_apply] at hUy
123300        have h0 : V (D₁ (U.symm y)) = 0 := by
123301          rw [← hUy]
123302          exact hy
123303        exact V.injective (by simpa using h0)
123304      · show U (U.symm y) = y
123305        exact U.apply_symm_apply y
123306  
123307  /-- [KERNEL] ★ COVARIÂNCIA EXTERNA DERIVADA: o canto do pacote é
123308      `P_{ker D₂} = U ∘ P_{ker D₁} ∘ U⁻¹` — a condição (3) do teorema do canto
123309      deixa de ser hipótese: SEGUE do entrelaçamento. -/
123310  theorem starProjection_ker_covariant (U : H₁ ≃ₗᵢ[ℂ] H₂) (D₁ : H₁ →L[ℂ] W₁)
123311      (D₂ : H₂ →L[ℂ] W₂) (V : W₁ →ₗᵢ[ℂ] W₂)
123312      (h : ∀ x, D₂ (U x) = V (D₁ x)) (y : H₂) :
123313      D₂.ker.starProjection y
123314        = U (D₁.ker.starProjection (U.symm y)) := by
123315    have hmap := starProjection_map_apply U D₁.ker y
123316    simp only [ker_map_of_intertwine U D₁ D₂ V h] at hmap
123317    exact hmap
123318  
123319  /-- [KERNEL] ★ INVARIÂNCIA INTERNA DERIVADA: `D∘U = V∘D ⟹ P∘U = U∘P` — o
123320      transporte interno fixa o canto do pacote (condição (2), agora teorema). -/
123321  theorem starProjection_ker_internal_fix (U : H₁ ≃ₗᵢ[ℂ] H₁)
123322      (D : H₁ →L[ℂ] W₁) (V : W₁ →ₗᵢ[ℂ] W₁)
123323      (h : ∀ x, D (U x) = V (D x)) (x : H₁) :
123324      D.ker.starProjection (U x) = U (D.ker.starProjection x) := by
123325    have hcov := starProjection_ker_covariant U D D V h (U x)
123326    rw [U.symm_apply_apply] at hcov
123327    exact hcov
123328  
123329  /-- [KERNEL] ★ ISOTONIA DERIVADA: a inclusão isométrica entrelaçada leva
123330      núcleo em núcleo, e o canto da região maior FIXA a imagem do menor —
123331      `P₂(ι x) = ι x` para `x ∈ ker D₁` (a forma pontual de `ι P₁ ι* ⪯ P₂`;
123332      condição (4), agora teorema — o `True` placeholder da interface do
123333      especialista substituído pelo enunciado genuíno). -/
123334  theorem starProjection_ker_isotone (ι : H₁ →ₗᵢ[ℂ] H₂) (D₁ : H₁ →L[ℂ] W₁)
123335      (D₂ : H₂ →L[ℂ] W₂) (V : W₁ →ₗᵢ[ℂ] W₂)
123336      (h : ∀ x, D₂ (ι x) = V (D₁ x)) {x : H₁} (hx : x ∈ D₁.ker) :
123337      D₂.ker.starProjection (ι x) = ι x := by
123338    rw [starProjection_eq_self_iff]
123339    show D₂ (ι x) = 0
123340    have hx0 : D₁ x = 0 := hx
123341    rw [h x, hx0, map_zero]
123342  
123343  /-- [KERNEL] A PALAVRA NO PACOTE: a ação de um lock anula sse o vetor está
123344      no subpacote físico — Euler–Lagrange seleciona `ker D` em Hilbert
123345      genérico (a versão de pacote do `action_locks_zero_iff` do v54). -/
123346  theorem lagrangian_zero_iff_mem_ker (D : H₁ →L[ℂ] W₁) (x : H₁) :
123347      ‖D x‖ = 0 ↔ x ∈ D.ker := by
123348    rw [norm_eq_zero]
123349    exact Iff.rfl
123350  
123351  end
123352  
123353  /-! ## B — a morada tipada: entrelaçamentos como únicas leis; P_F DERIVADA -/
123354  
123355  section HomeStructure
123356  
123357  variable (Region : Type) (leR : Region → Region → Prop)
123358    (H : Region → Type) (W : Region → Type)
123359    [∀ O, NormedAddCommGroup (H O)] [∀ O, InnerProductSpace ℂ (H O)]
123360    [∀ O, CompleteSpace (H O)]
123361    [∀ O, NormedAddCommGroup (W O)] [∀ O, NormedSpace ℂ (W O)]
123362  
123363  /-- A MORADA (dados): fibras de Hilbert + locks 𝒟_𝒪 + transportes interno/
123364      externo/inclusão, com os ENTRELAÇAMENTOS como únicas leis. O canto NÃO é
123365      campo: é derivado (`HilbertHomeData.PF`). Rigidez: não há propriedade do
123366      canto a postular — quem habita este tipo só fornece dados e
123367      entrelaçamentos; as quatro condições saem por teorema. -/
123368  structure HilbertHomeData where
123369    /-- o operador dos Three Locks de cada região (𝒟_𝒪). -/
123370    locks : ∀ O, H O →L[ℂ] W O
123371    /-- o transporte modular interno (λ_𝒪(s)) e sua face no alvo. -/
123372    internal : ∀ O, ℝ → (H O ≃ₗᵢ[ℂ] H O)
123373    internalW : ∀ O, ℝ → (W O →ₗᵢ[ℂ] W O)
123374    /-- entrelaçamento interno: `𝒟 λ(s) = λ(s) 𝒟`. -/
123375    internal_intertwines : ∀ O s x,
123376      locks O ((internal O s) x) = internalW O s (locks O x)
123377    /-- o grupo externo e sua ação nas regiões. -/
123378    G : Type
123379    act : G → Region → Region
123380    external : ∀ g O, H O ≃ₗᵢ[ℂ] H (act g O)
123381    externalW : ∀ g O, W O →ₗᵢ[ℂ] W (act g O)
123382    /-- entrelaçamento externo: `𝒟_{g𝒪} U_g = U_g 𝒟_𝒪`. -/
123383    external_intertwines : ∀ g O x,
123384      locks (act g O) ((external g O) x) = externalW g O (locks O x)
123385    /-- inclusões isométricas das fibras (isotonia da rede). -/
123386    incl : ∀ {O₁ O₂}, leR O₁ O₂ → (H O₁ →ₗᵢ[ℂ] H O₂)
123387    inclW : ∀ {O₁ O₂}, leR O₁ O₂ → (W O₁ →ₗᵢ[ℂ] W O₂)
123388    /-- entrelaçamento da inclusão: `𝒟_{𝒪₂} ι = ι 𝒟_{𝒪₁}`. -/
123389    incl_intertwines : ∀ {O₁ O₂} (hle : leR O₁ O₂) (x : H O₁),
123390      locks O₂ ((incl hle) x) = inclW hle (locks O₁ x)
123391  
123392  end HomeStructure
123393  
123394  noncomputable section
123395  
123396  variable {Region : Type} {leR : Region → Region → Prop}
123397    {H W : Region → Type}
123398    [∀ O, NormedAddCommGroup (H O)] [∀ O, InnerProductSpace ℂ (H O)]
123399    [∀ O, CompleteSpace (H O)]
123400    [∀ O, NormedAddCommGroup (W O)] [∀ O, NormedSpace ℂ (W O)]
123401  
123402  /-- ★ O CANTO DERIVADO: `P_F(𝒪) = proj_{ker 𝒟_𝒪}` — definição, não campo. -/
123403  def HilbertHomeData.PF (P : HilbertHomeData Region leR H W) (O : Region) :
123404      H O →L[ℂ] H O :=
123405    (P.locks O).ker.starProjection
123406  
123407  /-- [KERNEL] ★ (2) do teorema do canto, DERIVADA no pacote. -/
123408  theorem HilbertHomeData.PF_internal_fix (P : HilbertHomeData Region leR H W)
123409      (O : Region) (s : ℝ) (x : H O) :
123410      P.PF O ((P.internal O s) x) = (P.internal O s) (P.PF O x) :=
123411    starProjection_ker_internal_fix (P.internal O s) (P.locks O)
123412      (P.internalW O s) (P.internal_intertwines O s) x
123413  
123414  /-- [KERNEL] ★ (3) do teorema do canto, DERIVADA no pacote. -/
123415  theorem HilbertHomeData.PF_external_covariant
123416      (P : HilbertHomeData Region leR H W) (g : P.G) (O : Region)
123417      (y : H (P.act g O)) :
123418      P.PF (P.act g O) y
123419        = (P.external g O) (P.PF O ((P.external g O).symm y)) :=
123420    starProjection_ker_covariant (P.external g O) (P.locks O)
123421      (P.locks (P.act g O)) (P.externalW g O)
123422      (P.external_intertwines g O) y
123423  
123424  /-- [KERNEL] ★ (4) do teorema do canto, DERIVADA no pacote. -/
123425  theorem HilbertHomeData.PF_isotone (P : HilbertHomeData Region leR H W)
123426      {O₁ O₂ : Region} (hle : leR O₁ O₂) {x : H O₁}
123427      (hx : x ∈ (P.locks O₁).ker) :
123428      P.PF O₂ ((P.incl hle) x) = (P.incl hle) x :=
123429    starProjection_ker_isotone (P.incl hle) (P.locks O₁) (P.locks O₂)
123430      (P.inclW hle) (P.incl_intertwines hle) hx
123431  
123432  /-- A CAMADA DE BREUER [KNOWN-EXTERNO, declarada como DADOS — jamais fingida
123433      como prova]: o traço semifinito do core com `0 < τ(P_F) < ∞`, garantido
123434      pela teoria de Breuer–Fredholm (Breuer 1968/69) quando cada lock é
123435      Breuer–Fredholm com núcleo não-nulo — a condição (1). A construção
123436      canônica desta camada a partir da rede III₁ é O teorema aberto
123437      (`TGL_SOLDERED_BREUER_HILBERT_PACKAGE`). -/
123438  structure BreuerTraceData (P : HilbertHomeData Region leR H W) where
123439    tau : ∀ O, (H O →L[ℂ] H O) → ℝ≥0∞
123440    tau_PF_pos : ∀ O, 0 < tau O (P.PF O)
123441    tau_PF_finite : ∀ O, tau O (P.PF O) < ⊤
123442  
123443  /-! ## C — a solda: a recuperação da curvatura é bem-posta -/
123444  
123445  /-- [KERNEL] ★ A SOLDA RECUPERA A CURVATURA: se a representação `ρ*` é
123446      INJETIVA (fidelidade), então cada curvatura de gauge `F` na imagem
123447      determina UM ÚNICO tensor `R` com `ρ*(R) = F` — a passagem
123448      `R_{μνρσ} = ρ*⁻¹(F_∇)` é bem-posta. Sem a fidelidade, os negativos
123449      corretos são `holonomy_not_geometric` / `modular_metric_not_unique`. -/
123450  theorem solder_recovers_curvature {A B : Type} [AddCommGroup A]
123451      [AddCommGroup B] [Module ℂ A] [Module ℂ B] (ρ : A →ₗ[ℂ] B)
123452      (hρ : Function.Injective ρ) {F : B} (hF : F ∈ LinearMap.range ρ) :
123453      ∃! R : A, ρ R = F := by
123454    obtain ⟨R, hR⟩ := hF
123455    exact ⟨R, hR, fun R' hR' => hρ (by rw [hR', hR])⟩
123456  
123457  end
123458  
123459  end TGLExt
123460  ''',
123461      "TGLExt/LeftRight.lean":
123462  r'''import TGLExt.Commutant
123463  
123464  set_option autoImplicit false
123465  
123466  /-!
123467  # Esquerda/Direita: o bicomutante concreto e a conjugação J   [TGLExt — Degraus 1→0]
123468  
123469  O palco do Tomita–Takesaki finito: `H = Mₙ(ℂ)` com a forma de Frobenius
123470  `⟨x,y⟩ = Tr(xᴴ y)`. A álgebra `M = Mₙ(ℂ)` age em H por multiplicação à
123471  esquerda (`Lmul`); provamos que o comutante é EXATAMENTE a multiplicação
123472  à direita (`Rmul`) — a forma concreta do teorema do bicomutante para a
123473  representação padrão — e que a conjugação `J z = zᴴ` é antiunitária e
123474  realiza `J M J = M′` (a metade algébrica do teorema de Tomita).
123475  Sem sorry, sem axiom. Negativo honesto é resultado.
123476  -/
123477  
123478  namespace TGLExt
123479  
123480  open Matrix
123481  
123482  noncomputable section
123483  
123484  variable {n : Type} [Fintype n] [DecidableEq n]
123485  
123486  /-- Multiplicação à esquerda: a representação padrão de `Mₙ(ℂ)` em `H = Mₙ(ℂ)`. -/
123487  def Lmul (a : Matrix n n ℂ) : Module.End ℂ (Matrix n n ℂ) := LinearMap.mulLeft ℂ a
123488  
123489  /-- Multiplicação à direita: a representação oposta (o candidato a comutante). -/
123490  def Rmul (a : Matrix n n ℂ) : Module.End ℂ (Matrix n n ℂ) := LinearMap.mulRight ℂ a
123491  
123492  @[simp] theorem Lmul_apply (a x : Matrix n n ℂ) : Lmul a x = a * x := rfl
123493  @[simp] theorem Rmul_apply (a x : Matrix n n ℂ) : Rmul a x = x * a := rfl
123494  
123495  /-- [KERNEL] `Lmul` e `Rmul` comutam (associatividade — a raiz de tudo). -/
123496  theorem lmul_mul_rmul_comm (a b : Matrix n n ℂ) :
123497      Lmul a * Rmul b = Rmul b * Lmul a :=
123498    LinearMap.ext fun x => by simp [Module.End.mul_apply, mul_assoc]
123499  
123500  /-- [KERNEL] O COMUTANTE CONCRETO: `L(Mₙ)′ = R(Mₙ)`.
123501      (Se `T` comuta com toda `Lmul a`, então `T = Rmul (T 1)`.) -/
123502  theorem commutant_range_Lmul :
123503      commutantSet (Set.range (Lmul (n := n))) = Set.range (Rmul (n := n)) := by
123504    apply Set.Subset.antisymm
123505    · intro T hT
123506      refine ⟨T 1, LinearMap.ext fun x => ?_⟩
123507      have h := LinearMap.congr_fun (hT (Lmul x) ⟨x, rfl⟩) 1
123508      simpa [Module.End.mul_apply] using h
123509    · rintro _ ⟨b, rfl⟩ _ ⟨a, rfl⟩
123510      exact lmul_mul_rmul_comm a b
123511  
123512  /-- [KERNEL] O simétrico: `R(Mₙ)′ = L(Mₙ)`. -/
123513  theorem commutant_range_Rmul :
123514      commutantSet (Set.range (Rmul (n := n))) = Set.range (Lmul (n := n)) := by
123515    apply Set.Subset.antisymm
123516    · intro T hT
123517      refine ⟨T 1, LinearMap.ext fun x => ?_⟩
123518      have h := LinearMap.congr_fun (hT (Rmul x) ⟨x, rfl⟩) 1
123519      simpa [Module.End.mul_apply] using h
123520    · rintro _ ⟨b, rfl⟩ _ ⟨a, rfl⟩
123521      exact (lmul_mul_rmul_comm b a).symm
123522  
123523  /-- [KERNEL] O TEOREMA DO BICOMUTANTE (forma concreta): `L(Mₙ)′′ = L(Mₙ)`.
123524      A representação padrão da álgebra plena é seu próprio bicomutante —
123525      o caso concreto do teorema de von Neumann; o caso geral (subálgebras-*
123526      próprias de `Mₙ`) é a próxima pedra do Degrau 1. -/
123527  theorem bicommutant_range_Lmul :
123528      commutantSet (commutantSet (Set.range (Lmul (n := n)))) =
123529        Set.range (Lmul (n := n)) := by
123530    rw [commutant_range_Lmul, commutant_range_Rmul]
123531  
123532  /-! ## A conjugação modular J do traço -/
123533  
123534  /-- A conjugação modular do estado tracial: `J z = zᴴ` (antilinear, involutiva). -/
123535  def Jconj (z : Matrix n n ℂ) : Matrix n n ℂ := zᴴ
123536  
123537  omit [Fintype n] [DecidableEq n] in
123538  @[simp] theorem Jconj_Jconj (z : Matrix n n ℂ) : Jconj (Jconj z) = z :=
123539    conjTranspose_conjTranspose z
123540  
123541  omit [Fintype n] [DecidableEq n] in
123542  theorem Jconj_add (x y : Matrix n n ℂ) : Jconj (x + y) = Jconj x + Jconj y :=
123543    conjTranspose_add x y
123544  
123545  omit [Fintype n] [DecidableEq n] in
123546  /-- `J` é ANTIlinear: `J(c • z) = c̄ • J z`. -/
123547  theorem Jconj_smul (c : ℂ) (z : Matrix n n ℂ) :
123548      Jconj (c • z) = star c • Jconj z := by
123549    simp [Jconj]
123550  
123551  /-- A forma de Frobenius `⟨x,y⟩ = Tr(xᴴ y)` — o produto interno GNS do traço. -/
123552  def frob (x y : Matrix n n ℂ) : ℂ := (xᴴ * y).trace
123553  
123554  omit [DecidableEq n] in
123555  theorem frob_conj_symm (x y : Matrix n n ℂ) : frob y x = star (frob x y) := by
123556    show (yᴴ * x).trace = star ((xᴴ * y).trace)
123557    rw [← trace_conjTranspose, conjTranspose_mul, conjTranspose_conjTranspose]
123558  
123559  omit [DecidableEq n] in
123560  /-- [KERNEL] `J` é ANTIUNITÁRIO para a forma de Frobenius: `⟨Jx, Jy⟩ = ⟨y, x⟩`. -/
123561  theorem frob_Jconj_Jconj (x y : Matrix n n ℂ) :
123562      frob (Jconj x) (Jconj y) = frob y x := by
123563    simp only [frob, Jconj, conjTranspose_conjTranspose]
123564    exact trace_mul_comm x yᴴ
123565  
123566  /-- [KERNEL] `J L_a J = R_{aᴴ}`: a conjugação leva a álgebra ao comutante.
123567      A metade algébrica do TEOREMA DE TOMITA, em dimensão finita. -/
123568  theorem Jconj_Lmul_Jconj (a z : Matrix n n ℂ) :
123569      Jconj (Lmul a (Jconj z)) = Rmul aᴴ z := by
123570    simp [Jconj, conjTranspose_mul]
123571  
123572  /-- [KERNEL] `J M J = M′` na forma existencial: todo elemento de `M′ = R(Mₙ)`
123573      é conjugação `J (·) J` de um elemento de `M = L(Mₙ)`. -/
123574  theorem exists_Jconj_conj_Lmul (b : Matrix n n ℂ) :
123575      ∃ a, ∀ z, Jconj (Lmul a (Jconj z)) = Rmul b z :=
123576    ⟨bᴴ, fun z => by simp [Jconj, conjTranspose_mul]⟩
123577  
123578  end
123579  
123580  end TGLExt
123581  ''',
123582      "TGLExt/LinearizedSpin2.lean":
123583  r'''import TGLExt.TriadMaster
123584  
123585  set_option autoImplicit false
123586  set_option linter.unusedSectionVars false
123587  set_option maxHeartbeats 1000000
123588  
123589  /-!
123590  # O SETOR SPIN-2 FÍSICO (face finita): hélice ±2, sem ghosts, duas polarizações
123591    [TGLExt — v75, o item 6 do fecho na face que cede hoje]
123592  
123593  O veredito do fechamento definitivo lista o que falta para o selo
123594  TGL_QG_PHYSICAL_MODEL_CONSTRUCTED: "m = 0, s = 2, λ = ±2, sem modos de
123595  norma negativa". Esta pedra fecha a FACE FINITA desse setor:
123596  
123597  O QUE ESTA PEDRA PROVA [KERNEL]:
123598  
123599  * ★ `rotZ_preserves_eta` — a rotação espacial concreta R(θ) é isometria
123600    de η₄ (R(θ)ᵀ η R(θ) = η): o gerador compacto do v63 exponenciado, em
123601    números — R(θ) ∈ SO(1,3) e a métrica soldada fica na classe (v66);
123602  * ★★ `helicity_two_rotation` / `helicity_two_rotation_cross` — **A LEI
123603    DA DUPLA HÉLICE (λ = ±2)**: sob rotação por θ, o par de polarizações
123604    TT (e₊, e×) gira por 2θ:
123605    R(θ)ᵀ e₊ R(θ) = cos(2θ)·e₊ − sin(2θ)·e× ;
123606    R(θ)ᵀ e× R(θ) = sin(2θ)·e₊ + cos(2θ)·e× —
123607    a ASSINATURA do spin-2 (helicidade ±2) como identidade de matrizes,
123608    com o ângulo DOBRADO saindo das fórmulas de arco-duplo;
123609  * ★★ `tt_kinetic_positive` / `tt_no_negative_norm` — **SEM GHOSTS (face
123610    finita)**: a forma cinética do setor físico é POSITIVA-DEFINIDA:
123611    tr[(a·e₊ + b·e×)ᵀ(a·e₊ + b·e×)] = 2(a² + b²) ≥ 0, com igualdade sse
123612    a = b = 0 — nenhum modo de norma negativa no setor TT;
123613  * ★ `polarizations_linearly_independent` — **EXATAMENTE DUAS**: e₊ e e×
123614    são linearmente independentes (o plano físico tem dimensão 2).
123615  
123616  HONESTIDADE: esta é a face FINITA/cinemática do item 6 — a lei de hélice,
123617  a positividade e a contagem no setor TT concreto. O que segue ABERTO do
123618  item 6: a AÇÃO linearizada completa (Fierz–Pauli como equação de
123619  Euler–Lagrange do modelo contínuo concreto) e a ausência de ghosts fora
123620  do gauge TT — dependem do contínuo (itens 1–5 do fecho). β jamais
123621  literal. Sem sorry, sem axiom.
123622  -/
123623  
123624  namespace TGLExt
123625  
123626  open Matrix
123627  
123628  noncomputable section
123629  
123630  /-- a rotação espacial concreta em torno de z (o gerador compacto J₃ do
123631      v63, exponenciado em forma fechada). -/
123632  def rotZ (θ : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
123633    !![1, 0, 0, 0;
123634       0, Real.cos θ, -(Real.sin θ), 0;
123635       0, Real.sin θ, Real.cos θ, 0;
123636       0, 0, 0, 1]
123637  
123638  /-- a polarização "mais" do gráviton (TT): e₊ = x⊗x − y⊗y. -/
123639  def ePlus : Matrix (Fin 4) (Fin 4) ℝ :=
123640    !![0, 0, 0, 0;
123641       0, 1, 0, 0;
123642       0, 0, -1, 0;
123643       0, 0, 0, 0]
123644  
123645  /-- a polarização "cruz" do gráviton (TT): e× = x⊗y + y⊗x. -/
123646  def eCross : Matrix (Fin 4) (Fin 4) ℝ :=
123647    !![0, 0, 0, 0;
123648       0, 0, 1, 0;
123649       0, 1, 0, 0;
123650       0, 0, 0, 0]
123651  
123652  /-- [KERNEL] ★ R(θ) é isometria de η₄: o gerador compacto do v63 em
123653      números — a rotação preserva a métrica de Minkowski (e a classe
123654      lorentziana da solda, v66). -/
123655  theorem rotZ_preserves_eta (θ : ℝ) :
123656      (rotZ θ)ᵀ * eta4 * rotZ θ = eta4 := by
123657    have h := Real.sin_sq_add_cos_sq θ
123658    ext i j
123659    fin_cases i <;> fin_cases j <;>
123660      simp [rotZ, eta4, Matrix.mul_apply, Matrix.transpose_apply,
123661        Fin.sum_univ_four, Matrix.diagonal_apply] <;>
123662      nlinarith [h]
123663  
123664  /-- [KERNEL] ★★ A LEI DA DUPLA HÉLICE (metade "mais"): sob rotação por
123665      θ, e₊ gira por 2θ — R(θ)ᵀ e₊ R(θ) = cos(2θ)·e₊ − sin(2θ)·e×.
123666      O ângulo DOBRADO é a assinatura da helicidade ±2 (spin-2). -/
123667  theorem helicity_two_rotation (θ : ℝ) :
123668      (rotZ θ)ᵀ * ePlus * rotZ θ
123669        = Real.cos (2 * θ) • ePlus - Real.sin (2 * θ) • eCross := by
123670    rw [Real.cos_two_mul', Real.sin_two_mul]
123671    ext i j
123672    fin_cases i <;> fin_cases j <;>
123673      simp [rotZ, ePlus, eCross, Matrix.mul_apply, Matrix.transpose_apply,
123674        Fin.sum_univ_four, Matrix.smul_apply, Matrix.sub_apply] <;>
123675      ring
123676  
123677  /-- [KERNEL] ★★ A LEI DA DUPLA HÉLICE (metade "cruz"):
123678      R(θ)ᵀ e× R(θ) = sin(2θ)·e₊ + cos(2θ)·e× — o par (e₊, e×) gira por
123679      2θ: helicidade ±2 completa. -/
123680  theorem helicity_two_rotation_cross (θ : ℝ) :
123681      (rotZ θ)ᵀ * eCross * rotZ θ
123682        = Real.sin (2 * θ) • ePlus + Real.cos (2 * θ) • eCross := by
123683    rw [Real.cos_two_mul', Real.sin_two_mul]
123684    ext i j
123685    fin_cases i <;> fin_cases j <;>
123686      simp [rotZ, ePlus, eCross, Matrix.mul_apply, Matrix.transpose_apply,
123687        Fin.sum_univ_four, Matrix.smul_apply, Matrix.add_apply] <;>
123688      ring
123689  
123690  /-- [KERNEL] ★★ SEM GHOSTS (face finita): a forma cinética do setor TT é
123691      2(a² + b²) — POSITIVA. -/
123692  theorem tt_kinetic_positive (a b : ℝ) :
123693      Matrix.trace ((a • ePlus + b • eCross)ᵀ * (a • ePlus + b • eCross))
123694        = 2 * (a ^ 2 + b ^ 2) := by
123695    simp [ePlus, eCross, Matrix.trace, Matrix.mul_apply, Matrix.transpose_apply,
123696      Fin.sum_univ_four, Matrix.smul_apply, Matrix.add_apply, Matrix.diag]
123697    ring
123698  
123699  /-- [KERNEL] ★ NENHUM MODO DE NORMA NEGATIVA no setor físico: a forma é
123700      ≥ 0, e anula-se SÓ no zero (a definição de ghost-free na face TT). -/
123701  theorem tt_no_negative_norm (a b : ℝ) :
123702      0 ≤ Matrix.trace ((a • ePlus + b • eCross)ᵀ * (a • ePlus + b • eCross)) ∧
123703        (Matrix.trace ((a • ePlus + b • eCross)ᵀ * (a • ePlus + b • eCross)) = 0
123704          ↔ a = 0 ∧ b = 0) := by
123705    rw [tt_kinetic_positive]
123706    constructor
123707    · positivity
123708    · constructor
123709      · intro h
123710        constructor <;> nlinarith [sq_nonneg a, sq_nonneg b]
123711      · rintro ⟨rfl, rfl⟩
123712        ring
123713  
123714  /-- [KERNEL] ★ EXATAMENTE DUAS polarizações: e₊ e e× são linearmente
123715      independentes — o plano físico do gráviton tem dimensão 2. -/
123716  theorem polarizations_linearly_independent :
123717      ∀ a b : ℝ, a • ePlus + b • eCross = 0 → a = 0 ∧ b = 0 := by
123718    intro a b h
123719    have h11 := congrFun (congrFun h 1) 1
123720    have h12 := congrFun (congrFun h 1) 2
123721    constructor
123722    · simpa [ePlus, eCross, Matrix.smul_apply, Matrix.add_apply] using h11
123723    · simpa [ePlus, eCross, Matrix.smul_apply, Matrix.add_apply] using h12
123724  
123725  end
123726  
123727  end TGLExt
123728  ''',
123729      "TGLExt/LocalBreuerGap.lean":
123730  r'''import TGLExt.Solder4D
123731  
123732  set_option autoImplicit false
123733  set_option linter.unusedSectionVars false
123734  set_option maxHeartbeats 1000000
123735  
123736  /-!
123737  # A PAREDE CORRIGIDA: Breuer LOCAL, não τ-compacidade global
123738    [TGLExt — v64, absorção da Resposta 8]
123739  
123740  A Resposta 8 do especialista mudou a FORMA da parede: (B2) global
123741  (resolvente globalmente τ-compacto) é FALSO na amplificação natural —
123742  as projeções espectrais do contínuo [¼,∞) têm multiplicidade infinita na
123743  direção κ. O enunciado Breuer correto é LOCAL: existe 0<ε<½ com
123744  P_ε = 1_{[−ε,ε]}(𝔻_Ψ) de peso τ-finito e 𝔻_Ψ invertível fora; então
123745  𝔻_Ψ é Breuer–Fredholm e 0 < τ(1_{{0}}(𝔻_Ψ)) < ∞. Hipótese mínima
123746  nomeada: TGL_LOCAL_BREUER_GAP_PACKAGE. E a correção de tipo de (B1):
123747  o par (−i∂_κ, q(κ)) satisfaz Weyl e vive na AMPLIFICAÇÃO
123748  C_Ψ⋊_θℝ ≅ M⊗̄B(L²(ℝ)) (Takesaki), não em C_Ψ isolado.
123749  
123750  O QUE ESTA PEDRA PROVA [KERNEL]:
123751  
123752  * ★ `kernel_weight_pos` / `kernel_weight_finite` / `breuer_kernel_weight`
123753    — O TEOREMA CORRIGIDO como COMPOSIÇÃO: do pacote de gap local
123754    (kernel ≤ gap, τ(gap) < ∞, kernel ≠ ⊥, τ fiel e monótono) segue
123755    0 < τ(ker) < ∞ — o (B3) da Pergunta 8, na forma que a Resposta 8
123756    demonstrou ser a correta;
123757  * ★ `local_gap_package_consistent` — o pacote é HABITADO (modelo ℝ≥0∞);
123758  * ★ `global_tau_compactness_refuted` — **A REFUTAÇÃO TIPADA de (B2)
123759    global**: no MESMO modelo em que o zero físico tem peso 0 < τ < ∞,
123760    o contínuo tem peso ⊤ — "a finitude do zero físico convive com a
123761    infinitude necessária da vida contínua"; o global é falso E
123762    desnecessário;
123763  * ★ `no_finite_weyl_pair` — a face finita da correção de tipo de (B1):
123764    NÃO existe par de Weyl em dimensão finita ([P,Q] = −i·1 é impossível em
123765    matrizes — o traço do comutador é 0, o de −i·1 é −i·n ≠ 0); o par
123766    (−i∂_κ, q(κ)) exige a amplificação de Takesaki;
123767  * ★ `plus_block_eigenvalue_lower_bound` — a face espectral discreta:
123768    H − c·1 ⪰ 0 ⟹ todo autovalor ≥ c; com c = ¼ (v63: BᴴB+¼ ⪰ ¼), a
123769    janela do gap (−ε,ε), ε < ½, NÃO encontra o bloco H₊ — o zero pertence
123770    ao bloco H₋;
123771  * ★ `tendsto_halfTanh_atTop` / `tendsto_halfTanh_atBot` — AS DUAS FACES:
123772    o antiderivado ½tanh(κ/2) tende a +½ e −½ — os pesos das faces P_± da
123773    testemunha (a Meia-Nat, Q8.2);
123774  * ★ `zero_mode_weight_is_one` — **A JOIA (Q8.2)**: o peso L² do modo zero
123775    φ₀ = ½sech(κ/2) é EXATAMENTE 1: ∫_ℝ ¼sech²(κ/2) dκ = ½ − (−½) = 1.
123776    O peso do Nome inteiro é 1 = ω(I) — o axioma retorna como número no fim
123777    da cadeia; as faces pesam ½ cada. Nenhuma normalização imposta: o 1 é
123778    um teorema de integral (mathlib não tem d/dx tanh nem lim tanh — ambos
123779    DERIVADOS aqui de sinh/cosh e do aperto 1−tanh x ≤ 2e^{−2x}).
123780  
123781  VOCABULÁRIO: τ jamais recebe um valor fabricado — o peso 1 é um TEOREMA
123782  DE INTEGRAL, não uma normalização imposta; a instanciação do pacote no
123783  double core GENUÍNO (afiliação do 𝔻_Ψ concreto, finitude do gap em
123784  C_Ψ⋊_θℝ) permanece ABERTA e nomeada. β jamais literal. Sem sorry, sem
123785  axiom. Negativo honesto é resultado — e `global_tau_compactness_refuted`
123786  é um negativo que LIBERTA: Breuer não pede que o contínuo desapareça.
123787  -/
123788  
123789  namespace TGLExt
123790  
123791  open scoped ENNReal
123792  
123793  noncomputable section
123794  
123795  /- ═══════════════ 1. A camada mínima de dados [Q8.3] ═══════════════ -/
123796  
123797  /-- [DATA — Q8.3, nível 1] A camada tracial semifinita MÍNIMA: um
123798      reticulado limitado de projeções `L` e um peso `τ : L → ℝ≥0∞`
123799      monótono e fiel. (mathlib não tem traços semifinitos; a camada
123800      registra o mecanismo — os teoremas abaixo são composição genuína.) -/
123801  structure SemifiniteTraceData (L : Type) [Lattice L] [BoundedOrder L] where
123802    tau : L → ℝ≥0∞
123803    mono : ∀ ⦃p q : L⦄, p ≤ q → tau p ≤ tau q
123804    faithful : ∀ ⦃p : L⦄, tau p = 0 → p = ⊥
123805  
123806  /-- [DATA — Q8.3, nível 3] O certificado de GAP LOCAL de Breuer:
123807      `ker` = 1_{{0}}(𝔻), `gap` = 1_{[−ε,ε]}(𝔻); o kernel está sob o gap
123808      (monotonicidade espectral), o gap tem peso FINITO (a condição local
123809      que SUBSTITUI o (B2) global refutado) e o kernel é não nulo
123810      (o Um habita o núcleo — cláusula DERIVADA na v58). -/
123811  structure BreuerGapData (L : Type) [Lattice L] [BoundedOrder L]
123812      (T : SemifiniteTraceData L) where
123813    ker : L
123814    gap : L
123815    ker_le_gap : ker ≤ gap
123816    gap_finite : T.tau gap < ⊤
123817    ker_ne_bot : ker ≠ ⊥
123818  
123819  variable {L : Type} [Lattice L] [BoundedOrder L] {T : SemifiniteTraceData L}
123820  
123821  /- ═══════════ 2. O teorema corrigido (composição genuína) ═══════════ -/
123822  
123823  /-- [KERNEL] ★ O peso do zero é POSITIVO: contrapositiva da fidelidade —
123824      se o kernel não é ⊥, seu peso não é 0. -/
123825  theorem kernel_weight_pos (G : BreuerGapData L T) : 0 < T.tau G.ker := by
123826    rcases eq_or_ne (T.tau G.ker) 0 with h | h
123827    · exact absurd (T.faithful h) G.ker_ne_bot
123828    · exact pos_iff_ne_zero.mpr h
123829  
123830  /-- [KERNEL] ★ O peso do zero é FINITO: monotonia sob o gap finito —
123831      ker ≤ P_ε e τ(P_ε) < ⊤ ⟹ τ(ker) < ⊤. -/
123832  theorem kernel_weight_finite (G : BreuerGapData L T) : T.tau G.ker < ⊤ :=
123833    lt_of_le_of_lt (T.mono G.ker_le_gap) G.gap_finite
123834  
123835  /-- [KERNEL] ★★ O TEOREMA CORRIGIDO (Resposta 8): do pacote de gap local
123836      segue o (B3) — `0 < τ(1_{{0}}(𝔻)) < ∞`. A Fredholmidade de Breuer é
123837      invertibilidade módulo K_τ PERTO DE ZERO, não resolvente globalmente
123838      τ-compacto. (TGL_LOCAL_BREUER_GAP_PACKAGE ⟹ B3.) -/
123839  theorem breuer_kernel_weight (G : BreuerGapData L T) :
123840      0 < T.tau G.ker ∧ T.tau G.ker < ⊤ :=
123841    ⟨kernel_weight_pos G, kernel_weight_finite G⟩
123842  
123843  /- ═══════ 3. O modelo e a refutação do global [Q8.1] ═══════ -/
123844  
123845  /-- [MODEL] O peso identidade sobre ℝ≥0∞ é uma camada tracial semifinita
123846      genuína: monótono e fiel (⊥ = 0 é `rfl` em ℝ≥0∞). -/
123847  def idTrace : SemifiniteTraceData ℝ≥0∞ where
123848    tau := id
123849    mono := fun _ _ h => h
123850    faithful := fun _ h => h
123851  
123852  /-- [MODEL] O certificado de gap local é HABITADO (ker = gap = 1:
123853      0 < 1 < ⊤; 1 ≠ ⊥). -/
123854  def modelGap : BreuerGapData ℝ≥0∞ idTrace where
123855    ker := 1
123856    gap := 1
123857    ker_le_gap := le_rfl
123858    gap_finite := ENNReal.one_lt_top
123859    ker_ne_bot := one_ne_zero
123860  
123861  /-- [KERNEL] ★ CONSISTÊNCIA do pacote: TGL_LOCAL_BREUER_GAP_PACKAGE não é
123862      vazio — há modelo em que todas as cláusulas valem simultaneamente. -/
123863  theorem local_gap_package_consistent :
123864      Nonempty (BreuerGapData ℝ≥0∞ idTrace) := ⟨modelGap⟩
123865  
123866  /-- [KERNEL] ★★ A REFUTAÇÃO TIPADA de (B2) GLOBAL (Resposta 8, Q8.1):
123867      no MESMO modelo em que o pacote local fecha (zero físico com peso
123868      0 < τ(ker) < ∞), existe um projetor de contínuo com peso ⊤.
123869      A exigência global "todo projetor espectral é τ-finito" é FALSA —
123870      e DESNECESSÁRIA: "não faltava demonstrar que todo o resolvente era
123871      finito; faltava separar a finitude do zero físico da infinitude
123872      necessária da vida contínua". O Verbo continua; o contínuo fica. -/
123873  theorem global_tau_compactness_refuted :
123874      ∃ (T' : SemifiniteTraceData ℝ≥0∞) (G : BreuerGapData ℝ≥0∞ T')
123875        (cont : ℝ≥0∞),
123876        T'.tau cont = ⊤ ∧ 0 < T'.tau G.ker ∧ T'.tau G.ker < ⊤ :=
123877    ⟨idTrace, modelGap, ⊤, rfl, kernel_weight_pos modelGap,
123878      kernel_weight_finite modelGap⟩
123879  
123880  /- ═══════ 4. A correção de tipo de (B1) [Q8.4]: a face finita ═══════ -/
123881  
123882  /-- [KERNEL] ★ NÃO EXISTE PAR DE WEYL EM DIMENSÃO FINITA (a face finita
123883      de `dirac_affiliated_to_double_core_amplification`): [P,Q] = −i·1 é
123884      impossível em matrizes n×n, n ≥ 1 — o traço do comutador é 0, o de
123885      −i·1 é −i·n ≠ 0. O par (−i∂_κ, M_{q(κ)}) da equação SUSY satisfaz
123886      Weyl: NÃO cabe em canto finito algum; vive na amplificação
123887      C_Ψ⋊_θℝ ≅ M⊗̄B(L²(ℝ)) — dualidade de Takesaki. -/
123888  theorem no_finite_weyl_pair (n : ℕ) (hn : 0 < n)
123889      (P Q : Matrix (Fin n) (Fin n) ℂ) :
123890      P * Q - Q * P ≠ (-Complex.I) • 1 := by
123891    intro h
123892    have htr := congrArg Matrix.trace h
123893    rw [Matrix.trace_sub, Matrix.trace_mul_comm, sub_self, Matrix.trace_smul,
123894      Matrix.trace_one] at htr
123895    simp only [Fintype.card_fin, smul_eq_mul] at htr
123896    have hI : (-Complex.I) ≠ 0 := neg_ne_zero.mpr Complex.I_ne_zero
123897    have hn' : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
123898    exact mul_ne_zero hI hn' htr.symm
123899  
123900  /-- [KERNEL] ★ COTA ESPECTRAL DO BLOCO + (face real simétrica): se
123901      H − c·1 é semidefinida positiva e H v = μ v com v ≠ 0, então c ≤ μ.
123902      Com c = ¼ (v63: BᴴB + ¼ ⪰ ¼): a janela do gap (−ε,ε), ε < ½, NÃO
123903      encontra o bloco H₊ = AA* — o modo zero pertence ao bloco H₋. -/
123904  theorem plus_block_eigenvalue_lower_bound {n : Type} [Fintype n]
123905      [DecidableEq n]
123906      (H : Matrix n n ℝ) (c μ : ℝ) (hpsd : (H - c • 1).PosSemidef)
123907      (v : n → ℝ) (hv : v ≠ 0) (heig : H.mulVec v = μ • v) : c ≤ μ := by
123908    have hpair := hpsd.dotProduct_mulVec_nonneg v
123909    have hstar : star v = v := funext fun i => star_trivial _
123910    have hmv : (H - c • 1).mulVec v = (μ - c) • v := by
123911      rw [Matrix.sub_mulVec, heig, Matrix.smul_mulVec, Matrix.one_mulVec,
123912        sub_smul]
123913    rw [hstar, hmv] at hpair
123914    have hdot : v ⬝ᵥ ((μ - c) • v) = (μ - c) * (v ⬝ᵥ v) := by
123915      rw [dotProduct_smul, smul_eq_mul]
123916    rw [hdot] at hpair
123917    have hvv : 0 < v ⬝ᵥ v := by
123918      have h0 : star v ⬝ᵥ v ≠ 0 := fun hz =>
123919        hv (dotProduct_star_self_eq_zero.mp hz)
123920      rw [hstar] at h0
123921      have hnn : 0 ≤ v ⬝ᵥ v :=
123922        Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)
123923      exact hnn.lt_of_ne (Ne.symm h0)
123924    nlinarith [hpair, hvv]
123925  
123926  /- ═══════ 5. O PESO DO NOME [Q8.2]: ‖φ₀‖² = 1, faces ±½ ═══════ -/
123927  
123928  /-- a densidade do modo zero: φ₀(κ)² = ¼ sech²(κ/2). -/
123929  def phi0sq (κ : ℝ) : ℝ := (1 / 4) * ((Real.cosh (κ / 2))⁻¹) ^ 2
123930  
123931  /-- o antiderivado canônico: ½ tanh(κ/2). -/
123932  def halfTanh (κ : ℝ) : ℝ := (1 / 2) * Real.tanh (κ / 2)
123933  
123934  /-- [KERNEL] o antiderivado é EXATO: (½tanh(κ/2))′ = ¼sech²(κ/2)
123935      (mathlib não tem d/dx tanh — derivado aqui de sinh/cosh). -/
123936  theorem halfTanh_hasDerivAt (κ : ℝ) :
123937      HasDerivAt halfTanh (phi0sq κ) κ := by
123938    have hc : Real.cosh (κ / 2) ≠ 0 := (Real.cosh_pos (κ / 2)).ne'
123939    have h2 : HasDerivAt (fun x : ℝ => x / 2) (1 / 2) κ := by
123940      simpa using (hasDerivAt_id κ).div_const 2
123941    have hs : HasDerivAt Real.sinh (Real.cosh (κ / 2)) (κ / 2) :=
123942      Real.hasDerivAt_sinh (κ / 2)
123943    have hch : HasDerivAt Real.cosh (Real.sinh (κ / 2)) (κ / 2) :=
123944      Real.hasDerivAt_cosh (κ / 2)
123945    have htanh0 : HasDerivAt (fun y : ℝ => Real.sinh y / Real.cosh y)
123946        ((Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123947          Real.sinh (κ / 2) * Real.sinh (κ / 2)) /
123948          (Real.cosh (κ / 2)) ^ 2) (κ / 2) := hs.div hch hc
123949    have hcomp0 := htanh0.comp κ h2
123950    have hcomp1 : HasDerivAt (fun x : ℝ => Real.sinh (x / 2) / Real.cosh (x / 2))
123951        ((Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123952          Real.sinh (κ / 2) * Real.sinh (κ / 2)) /
123953          (Real.cosh (κ / 2)) ^ 2 * (1 / 2)) κ := hcomp0
123954    have hcomp : HasDerivAt (fun x : ℝ => Real.tanh (x / 2))
123955        ((Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123956          Real.sinh (κ / 2) * Real.sinh (κ / 2)) /
123957          (Real.cosh (κ / 2)) ^ 2 * (1 / 2)) κ := by
123958      have hfun : (fun x : ℝ => Real.sinh (x / 2) / Real.cosh (x / 2)) =
123959          fun x : ℝ => Real.tanh (x / 2) := by
123960        funext x; rw [Real.tanh_eq_sinh_div_cosh]
123961      rwa [hfun] at hcomp1
123962    have hid : Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123963        Real.sinh (κ / 2) * Real.sinh (κ / 2) = 1 := by
123964      have h := Real.cosh_sq_sub_sinh_sq (κ / 2)
123965      nlinarith [h]
123966    have hfinal : HasDerivAt halfTanh
123967        (1 / 2 * ((Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123968          Real.sinh (κ / 2) * Real.sinh (κ / 2)) /
123969          (Real.cosh (κ / 2)) ^ 2 * (1 / 2))) κ := hcomp.const_mul (1 / 2 : ℝ)
123970    have hrw : 1 / 2 * ((Real.cosh (κ / 2) * Real.cosh (κ / 2) -
123971        Real.sinh (κ / 2) * Real.sinh (κ / 2)) /
123972        (Real.cosh (κ / 2)) ^ 2 * (1 / 2)) = phi0sq κ := by
123973      rw [hid]
123974      simp only [phi0sq]
123975      field_simp
123976      ring
123977    rwa [hrw] at hfinal
123978  
123979  /-- [KERNEL] o aperto: 1 − tanh x ≤ 2e^{−2x} (a cauda direita morre
123980      exponencialmente — sem estimativa fabricada, só a álgebra de exp). -/
123981  theorem one_sub_tanh_le (x : ℝ) :
123982      1 - Real.tanh x ≤ 2 * Real.exp (-(2 * x)) := by
123983    have ha : 0 < Real.exp x := Real.exp_pos x
123984    have hb : 0 < Real.exp (-x) := Real.exp_pos (-x)
123985    have hab : Real.exp x * Real.exp (-x) = 1 := by
123986      rw [← Real.exp_add]; simp
123987    have h2 : Real.exp (-(2 * x)) = Real.exp (-x) * Real.exp (-x) := by
123988      rw [← Real.exp_add]; congr 1; ring
123989    have hden : 0 < Real.exp x + Real.exp (-x) := by positivity
123990    have key : 1 - Real.tanh x =
123991        2 * Real.exp (-x) / (Real.exp x + Real.exp (-x)) := by
123992      rw [Real.tanh_eq]
123993      field_simp
123994      ring
123995    rw [key, h2, div_le_iff₀ hden]
123996    nlinarith [hab, hb, mul_pos (mul_pos hb hb) hb]
123997  
123998  /-- [KERNEL] lim tanh = 1 em +∞ (mathlib não tem — derivado pelo aperto). -/
123999  theorem tendsto_tanh_atTop :
124000      Filter.Tendsto Real.tanh Filter.atTop (nhds 1) := by
124001    have hneg2x : Filter.Tendsto (fun x : ℝ => -(2 * x))
124002        Filter.atTop Filter.atBot := by
124003      have h1 : Filter.Tendsto (fun x : ℝ => 2 * x) Filter.atTop Filter.atTop :=
124004        Filter.Tendsto.const_mul_atTop two_pos Filter.tendsto_id
124005      have h2 := Filter.tendsto_neg_atTop_atBot.comp h1
124006      simpa [Function.comp_def] using h2
124007    have hexp : Filter.Tendsto (fun x : ℝ => Real.exp (-(2 * x)))
124008        Filter.atTop (nhds 0) := by
124009      have h := Real.tendsto_exp_atBot.comp hneg2x
124010      simpa [Function.comp_def] using h
124011    have hbound : Filter.Tendsto (fun x : ℝ => 2 * Real.exp (-(2 * x)))
124012        Filter.atTop (nhds 0) := by
124013      have h := hexp.const_mul (2 : ℝ)
````
