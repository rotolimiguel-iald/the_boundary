<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 81 de 484 · reading edition, part 81 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 107.833 a 109.391 do um.py; bytes [6399719, 6468722) da fonte (o original exato desta faixa: `curl -L -r 6399719-6468721 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0080.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0082.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0081.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
107833  theorem towerJpre_fixes_omega (l : ℝ) (hl : 0 < l) :
107834      towerJpre l hl P (towerOmega P) = towerOmega P := by
107835    unfold towerOmega
107836    rw [towerJpre_tof]
107837    congr 1
107838    unfold towerJlevel stateJG
107839    rw [conjTranspose_one, mul_one, chainRoot_mul_inv l hl]
107840  
107841  end TGLExt
107842  ''',
107843      "TGLExt/TheTowerWitnessLinear.lean":
107844  r'''import TGLExt.TheTowerWitness
107845  
107846  set_option autoImplicit false
107847  set_option linter.unusedSectionVars false
107848  set_option maxHeartbeats 1000000
107849  
107850  /-!
107851  # A TESTEMUNHA É ADITIVA E ANTILINEAR NO COLIMITE
107852    [BANCADA — 26/08/2026 · marco M4, item 4 da dívida · ordem «pague»]
107853  
107854  ## O passo
107855  
107856  A v229 fez `J` descer ao colimite e provou ali a involução e o vácuo J-fixo. Faltavam
107857  duas das cláusulas do certificado: **aditividade** e **ANTIlinearidade** — e elas não
107858  são automáticas, porque as operações do colimite passam por **supremos de andares**:
107859  somar `[a]_N` com `[b]_M` empurra ambos ao andar `N ⊔ M`. A prova, portanto, precisa
107860  que `J` comute com o empurrão — que é exatamente o que a v229 estabeleceu.
107861  
107862  ## O que se prova
107863  
107864  * ★★ `stateJG_add` / `stateJG_conj_smul` — aditiva e antilinear no andar;
107865  * ★★★ **`towerJpre_add`** — **aditiva no colimite** (atravessa o supremo de andares);
107866  * ★★★ **`towerJpre_conj_smul`** — **ANTILINEAR no colimite**: `J(c·x) = c̄·J(x)`;
107867  * ★★ `towerJpre_zero` — leva zero em zero.
107868  
107869  ## O QUE FALTA (sem suavizar)
107870  A **isometria** no colimite (contra o produto interno `innerPre`), a **extensão ao
107871  completamento** (mecanismo da v225) e as **duas cláusulas de comutante**. Só então o
107872  `ModularRealizationCertificate` se habita — e o razonete lê ABERTO até lá. β jamais
107873  entra. Nada move o gate.
107874  -/
107875  
107876  namespace TGLExt
107877  
107878  open Matrix
107879  
107880  variable {P : SiteProfile}
107881  
107882  /-- ★★ **ADITIVA NO ANDAR**. -/
107883  theorem stateJG_add {n : Type} [Fintype n] [DecidableEq n]
107884      (h hi a b : Matrix n n ℂ) :
107885      stateJG h hi (a + b) = stateJG h hi a + stateJG h hi b := by
107886    unfold stateJG
107887    rw [conjTranspose_add, Matrix.mul_add, Matrix.add_mul]
107888  
107889  /-- ★★ **ANTILINEAR NO ANDAR**. -/
107890  theorem stateJG_conj_smul {n : Type} [Fintype n] [DecidableEq n]
107891      (h hi : Matrix n n ℂ) (c : ℂ) (a : Matrix n n ℂ) :
107892      stateJG h hi (c • a) = (starRingEnd ℂ) c • stateJG h hi a := by
107893    unfold stateJG
107894    rw [conjTranspose_smul]
107895    simp [Matrix.mul_smul, Matrix.smul_mul]
107896  
107897  theorem towerJlevel_add (l : ℝ) (N : ℕ)
107898      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
107899      towerJlevel l N (a + b) = towerJlevel l N a + towerJlevel l N b :=
107900    stateJG_add _ _ a b
107901  
107902  theorem towerJlevel_conj_smul (l : ℝ) (N : ℕ) (c : ℂ)
107903      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
107904      towerJlevel l N (c • a) = (starRingEnd ℂ) c • towerJlevel l N a :=
107905    stateJG_conj_smul _ _ c a
107906  
107907  /-- ★★★ **ADITIVA NO COLIMITE**: a soma atravessa o supremo de andares. -/
107908  theorem towerJpre_add (l : ℝ) (hl : 0 < l) (x y : TowerPre P) :
107909      towerJpre l hl P (x + y) = towerJpre l hl P x + towerJpre l hl P y := by
107910    obtain ⟨N, a, rfl⟩ := exists_tof x
107911    obtain ⟨M, b, rfl⟩ := exists_tof y
107912    rw [tof_add_hetero, towerJpre_tof, towerJpre_tof, towerJpre_tof, tof_add_hetero]
107913    congr 1
107914    rw [towerJlevel_add, ← towerJ_commutes_with_tPush l hl,
107915        ← towerJ_commutes_with_tPush l hl]
107916  
107917  /-- ★★★ **ANTILINEAR NO COLIMITE**: `J(c·x) = c̄·J(x)`. -/
107918  theorem towerJpre_conj_smul (l : ℝ) (hl : 0 < l) (c : ℂ) (x : TowerPre P) :
107919      towerJpre l hl P (c • x) = (starRingEnd ℂ) c • towerJpre l hl P x := by
107920    obtain ⟨N, a, rfl⟩ := exists_tof x
107921    rw [tof_smul, towerJpre_tof, towerJpre_tof, tof_smul, towerJlevel_conj_smul]
107922  
107923  /-- ★★ **LEVA ZERO EM ZERO**. -/
107924  theorem towerJpre_zero (l : ℝ) (hl : 0 < l) :
107925      towerJpre l hl P (0 : TowerPre P) = 0 := by
107926    show towerJpre l hl P (tof P 0 0) = tof P 0 0
107927    rw [towerJpre_tof]
107928    congr 1
107929    unfold towerJlevel stateJG
107930    simp
107931  
107932  end TGLExt
107933  ''',
107934      "TGLExt/TheProfileConjugation.lean":
107935  r'''import TGLExt.TheTowerWitnessLinear
107936  import TGLExt.TheTowerInnerProduct
107937  
107938  set_option autoImplicit false
107939  set_option linter.unusedSectionVars false
107940  set_option maxHeartbeats 1000000
107941  
107942  /-!
107943  # A CONJUGAÇÃO DO PERFIL — a correção que a isometria exigiu
107944    [BANCADA — 26/08/2026 · marco M4 · ordem «pague» · ERRATA de construção]
107945  
107946  ## O achado (e ele é do tipo que a régua existe para pegar)
107947  
107948  Ao atacar a cláusula da ISOMETRIA descobriu-se que o produto interno da torre,
107949  `tInner P N a b = tState P N (aᴴ·b) = Σ_k towerW P N k · (aᴴ·b)_kk`, é dado pelos pesos
107950  do **PERFIL** `P` — e o perfil do certificado (`mixProfile`) tem pesos **alternados**
107951  (1/3 e 1/4), **não uniformes**.
107952  
107953  A conjugação construída nas ondas v227–v230 é torcida por `chainDensity l`, que usa o
107954  **mesmo** λ em todo sítio. Os teoremas provados lá continuam **verdadeiros** — eles
107955  falam de `chainDensity l` —, mas **não servem ao certificado**, porque a isometria só
107956  vale quando a torção usa **a densidade que define o produto interno**. Registrado sem
107957  suavizar: a construção estava torcida pela densidade errada para este fim.
107958  
107959  ## A correção
107960  
107961  `towerW P (N+1) (p₁,p₂) = towerW P N p₁ · siteW (P.w (N+1)) p₂` — a **mesma** recursão
107962  produto. Logo a raiz do perfil se fatora em Kronecker a cada degrau, e o entrelaçamento
107963  do Ato II volta a aplicar-se, agora com a densidade CERTA.
107964  
107965  ## O que se prova
107966  
107967  * ★★ `profileRoot_isHermitian` — a raiz do perfil é hermitiana (diagonal real);
107968  * ★★ `profileRoot_mul_inv` — e inverte (os pesos são estritamente positivos);
107969  * ★★★ **`profileRoot_succ`** — **a raiz FATORA no degrau**: `√ρ_{N+1} = √ρ_N ⊗ₖ √σ`;
107970  * ★★★ **`profileJ_commutes_with_step`** — a conjugação do PERFIL atravessa o degrau —
107971    e é ela, não a anterior, que serve ao certificado.
107972  
107973  ## O QUE FALTA (sem suavizar)
107974  Descer esta conjugação ao colimite (mecânica idêntica à da v229, agora com a densidade
107975  certa), provar a isometria contra `innerPre`, estender ao completamento e as duas
107976  cláusulas de comutante. O razonete lê ABERTO. β jamais entra. Nada move o gate.
107977  -/
107978  
107979  namespace TGLExt
107980  
107981  open Matrix
107982  open scoped Kronecker
107983  
107984  /-- a raiz da densidade do PERFIL no andar N (diagonal das raízes dos pesos). -/
107985  noncomputable def profileRoot (P : SiteProfile) (N : ℕ) :
107986      Matrix (chainIdx N) (chainIdx N) ℂ :=
107987    diagonal fun i => ((Real.sqrt (towerW P N i) : ℝ) : ℂ)
107988  
107989  /-- a inversa da raiz do perfil. -/
107990  noncomputable def profileRootInv (P : SiteProfile) (N : ℕ) :
107991      Matrix (chainIdx N) (chainIdx N) ℂ :=
107992    diagonal fun i => ((1 / Real.sqrt (towerW P N i) : ℝ) : ℂ)
107993  
107994  /-- a raiz do sítio elementar. -/
107995  noncomputable def siteRoot (t : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
107996    diagonal fun i => ((Real.sqrt (siteW t i) : ℝ) : ℂ)
107997  
107998  noncomputable def siteRootInv (t : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
107999    diagonal fun i => ((1 / Real.sqrt (siteW t i) : ℝ) : ℂ)
108000  
108001  /-- ★★ a raiz do perfil é hermitiana. -/
108002  theorem profileRoot_isHermitian (P : SiteProfile) (N : ℕ) :
108003      (profileRoot P N)ᴴ = profileRoot P N := by
108004    unfold profileRoot
108005    rw [diagonal_conjTranspose]
108006    congr 1
108007    funext i
108008    simp [Complex.conj_ofReal]
108009  
108010  /-- ★★ a raiz do perfil inverte (pesos estritamente positivos). -/
108011  theorem profileRoot_mul_inv (P : SiteProfile) (N : ℕ) :
108012      profileRoot P N * profileRootInv P N = 1 := by
108013    unfold profileRoot profileRootInv
108014    rw [diagonal_mul_diagonal, ← diagonal_one]
108015    congr 1
108016    funext i
108017    have hp : (0:ℝ) < Real.sqrt (towerW P N i) :=
108018      Real.sqrt_pos.mpr (towerW_pos P N i)
108019    rw [← Complex.ofReal_mul, mul_one_div, div_self (ne_of_gt hp), Complex.ofReal_one]
108020  
108021  theorem siteRoot_mul_inv (t : ℝ) (h0 : 0 < t) (h1 : t < 1) :
108022      siteRoot t * siteRootInv t = 1 := by
108023    unfold siteRoot siteRootInv
108024    rw [diagonal_mul_diagonal, ← diagonal_one]
108025    congr 1
108026    funext i
108027    have hp : (0:ℝ) < Real.sqrt (siteW t i) := Real.sqrt_pos.mpr (siteW_pos h0 h1 i)
108028    rw [← Complex.ofReal_mul, mul_one_div, div_self (ne_of_gt hp), Complex.ofReal_one]
108029  
108030  /-- ★★★ **A RAIZ DO PERFIL FATORA NO DEGRAU**: `√ρ_{N+1} = √ρ_N ⊗ₖ √σ_{N+1}`. -/
108031  theorem profileRoot_succ (P : SiteProfile) (N : ℕ) :
108032      profileRoot P (N + 1) = profileRoot P N ⊗ₖ siteRoot (P.w (N + 1)) := by
108033    unfold profileRoot siteRoot
108034    rw [diagonal_kronecker_diagonal]
108035    congr 1
108036    funext p
108037    show ((Real.sqrt (towerW P N p.1 * siteW (P.w (N + 1)) p.2) : ℝ) : ℂ)
108038      = ((Real.sqrt (towerW P N p.1) : ℝ) : ℂ) * ((Real.sqrt (siteW (P.w (N+1)) p.2) : ℝ) : ℂ)
108039    rw [← Complex.ofReal_mul, Real.sqrt_mul (le_of_lt (towerW_pos P N p.1))]
108040  
108041  theorem profileRootInv_succ (P : SiteProfile) (N : ℕ) :
108042      profileRootInv P (N + 1) = profileRootInv P N ⊗ₖ siteRootInv (P.w (N + 1)) := by
108043    unfold profileRootInv siteRootInv
108044    rw [diagonal_kronecker_diagonal]
108045    congr 1
108046    funext p
108047    have hA : (0:ℝ) ≤ towerW P N p.1 := le_of_lt (towerW_pos P N p.1)
108048    show ((1 / Real.sqrt (towerW P N p.1 * siteW (P.w (N + 1)) p.2) : ℝ) : ℂ)
108049      = ((1 / Real.sqrt (towerW P N p.1) : ℝ) : ℂ)
108050        * ((1 / Real.sqrt (siteW (P.w (N+1)) p.2) : ℝ) : ℂ)
108051    rw [← Complex.ofReal_mul, Real.sqrt_mul hA]
108052    norm_num
108053    ring
108054  
108055  /-- **A CONJUGAÇÃO DO PERFIL NO ANDAR N** — a que serve ao certificado. -/
108056  noncomputable def profileJlevel (P : SiteProfile) (N : ℕ)
108057      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
108058    stateJG (profileRoot P N) (profileRootInv P N) a
108059  
108060  /-- ★★★ **A CONJUGAÇÃO DO PERFIL ATRAVESSA O DEGRAU** — com a densidade CERTA. -/
108061  theorem profileJ_commutes_with_step (P : SiteProfile) (N : ℕ)
108062      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
108063      profileJlevel P (N + 1) (towerStep a) = towerStep (profileJlevel P N a) := by
108064    unfold profileJlevel towerStep
108065    rw [profileRoot_succ, profileRootInv_succ]
108066    exact the_tower_interlaces (profileRoot P N) (profileRootInv P N)
108067      (siteRoot (P.w (N + 1))) (siteRootInv (P.w (N + 1)))
108068      (siteRoot_mul_inv _ (P.pos (N + 1)) (P.lt_one (N + 1))) a
108069  
108070  end TGLExt
108071  ''',
108072      "TGLExt/TheTelescopingProfile.lean":
108073  r'''import Mathlib.Algebra.BigOperators.Intervals
108074  import Mathlib.Analysis.SpecificLimits.Basic
108075  
108076  set_option autoImplicit false
108077  
108078  /-!
108079  # O PERFIL TELESCÓPICO — por que a razão 12 faz a estrutura aparecer
108080    [BANCADA — 26/08/2026 · leitura do operador: «essa equação em fração fica melhor de
108081     ser enxergada se a razão for 12»]
108082  
108083  ## O que o denominador 12 revela
108084  
108085  O perfil do certificado usa pesos `1/3` e `1/4`. Postos sobre 12 — o menor denominador
108086  comum — aparece uma identidade que os decimais escondem:
108087  
108088      (1/3)·(1/4) = 1/12    e    1/3 − 1/4 = 1/12
108089  
108090  **O produto É a diferença.** E isso não é acidente destes dois números: vale sempre que
108091  os pesos são **recíprocos consecutivos**, porque
108092  
108093      1/n − 1/(n+1) = 1/(n(n+1)) = (1/n)·(1/(n+1)).
108094  
108095  O 12 é exatamente `3·4` — o produto que torna a identidade visível.
108096  
108097  ## E a consequência é o fecho em 1
108098  
108099  Se cada degrau contribui `1/(k(k+1))`, a soma **TELESCOPA**: os termos se cancelam dois
108100  a dois e a escada inteira converge para **exatamente 1**. A soma parcial é `1 − 1/(n+1)`,
108101  que é o Um menos o que ainda não foi pago — e o resto **tende a zero**. É a face
108102  aritmética de `ω(I) = 1`: a escada dos custos fecha no Um, sem sobra e sem falta.
108103  
108104  ## O que se prova
108105  
108106  * ★★★ **`reciprocal_product_eq_difference`** — para recíprocos consecutivos, produto =
108107    diferença (a identidade que o 12 revela);
108108  * ★★ `the_profile_case` — o caso do perfil: `(1/3)(1/4) = 1/3 − 1/4 = 1/12`;
108109  * ★★★ **`telescoping_partial_sum`** — a soma parcial é `1 − 1/(n+1)`;
108110  * ★★★ **`the_ladder_closes_at_one`** — e ela **converge a 1**: a escada fecha no Um.
108111  
108112  β jamais entra. Nada move o gate.
108113  -/
108114  
108115  namespace TGLExt
108116  
108117  /-- ★★★ **PRODUTO = DIFERENÇA para recíprocos consecutivos** — a identidade que o
108118      denominador comum revela. -/
108119  theorem reciprocal_product_eq_difference (n : ℝ) (h0 : n ≠ 0) (h1 : n + 1 ≠ 0) :
108120      (1 / n) * (1 / (n + 1)) = 1 / n - 1 / (n + 1) := by
108121    field_simp
108122    ring
108123  
108124  /-- ★★ **O CASO DO PERFIL**: `(1/3)(1/4) = 1/3 − 1/4 = 1/12` — o que a razão 12 mostra. -/
108125  theorem the_profile_case :
108126      (1 / 3 : ℝ) * (1 / 4) = 1 / 12 ∧ (1 / 3 : ℝ) - 1 / 4 = 1 / 12 := by
108127    constructor <;> norm_num
108128  
108129  /-- ★★★ **A SOMA TELESCOPA**: a parcial até `n` é `1 − 1/(n+1)` — o Um menos o que
108130      ainda não foi pago. -/
108131  theorem telescoping_partial_sum (n : ℕ) :
108132      ∑ i ∈ Finset.range n, ((1 : ℝ) / (i + 1) - 1 / (i + 2)) = 1 - 1 / (n + 1) := by
108133    induction n with
108134    | zero => simp
108135    | succ m ih =>
108136        rw [Finset.sum_range_succ, ih]
108137        push_cast
108138        field_simp
108139        ring
108140  
108141  /-- ★★★ **A ESCADA FECHA NO UM**: a soma converge a 1 — a face aritmética de `ω(I)=1`. -/
108142  theorem the_ladder_closes_at_one :
108143      Filter.Tendsto (fun n : ℕ => ∑ i ∈ Finset.range n, ((1 : ℝ) / (i + 1) - 1 / (i + 2)))
108144        Filter.atTop (nhds 1) := by
108145    have hz : Filter.Tendsto (fun n : ℕ => (1 : ℝ) / (n + 1)) Filter.atTop (nhds 0) :=
108146      tendsto_one_div_add_atTop_nhds_zero_nat
108147    have key : Filter.Tendsto (fun n : ℕ => 1 - (1 : ℝ) / (n + 1))
108148        Filter.atTop (nhds (1 - 0)) := tendsto_const_nhds.sub hz
108149    rw [sub_zero] at key
108150    exact key.congr fun n => (telescoping_partial_sum n).symm
108151  
108152  end TGLExt
108153  ''',
108154      "TGLExt/TheExoneratedDemon.lean":
108155  r'''import TGLExt.TheAccuser
108156  import TGLExt.TheCostIsDerived
108157  
108158  set_option autoImplicit false
108159  
108160  /-!
108161  # O DEMÔNIO EXONERADO — a razão modular não é ofensa: é o preço sendo pago
108162    [BANCADA — 26/08/2026 · leitura do operador: «é esse módulo da razão modular que eu
108163     vejo como o que Maxwell chamou absolutamente indevido de demônio, porque é uma
108164     ofensa ao que o módulo faz»]
108165  
108166  ## O laço que esta pedra fecha (e esta sessão já o tinha aberto duas vezes)
108167  
108168  Maxwell **acusou**: um ser que separa moléculas rápidas de lentas violaria a segunda
108169  lei. A acusação durou noventa anos. Landauer a dissolveu mostrando que o separador
108170  **PAGA**: apagar o registro custa `k·T·ln2`. Ou seja —
108171  
108172  > **a acusação nunca foi prova.**
108173  
108174  E esta casa já provou as duas metades disso, em ondas separadas, sem ver que eram a
108175  mesma: a **v223** (acusação que se valida a si mesma não separa ninguém: não é prova) e
108176  a **v217** (o custo é DERIVADO — Landauer ⊕ Nernst — e é estritamente positivo).
108177  
108178  A razão modular `w/(1−w)` é exatamente a assimetria entre as duas faces do sítio — é
108179  ela que «separa». Chamá-la de demônio foi acusar o instrumento pelo que ele mede. O
108180  módulo não ofende: **ele registra o preço**.
108181  
108182  ## O que se prova
108183  
108184  * ★★★ **`ratio_one_iff_balanced`** — a razão vale 1 **se e somente se** o sítio é
108185    equilibrado: sem assimetria não há separação, e sem separação **não há o que pagar**;
108186  * ★★★ **`asymmetry_is_distinguishability`** — razão ≠ 1 ⟺ os dois pesos diferem: a
108187    assimetria **É** a distinguibilidade (o que o «demônio» faria);
108188  * ★★★ `the_separation_is_not_free` — separar é dispositivo muitos-para-um, logo
108189    irreversível, logo o piso de Landauer é estritamente positivo (herda a v217);
108190  * ★★ `the_accusation_was_never_proof` — e a acusação, sozinha, nunca separou nada
108191    (herda a v223): nomear não é demonstrar.
108192  
108193  ## FRONTEIRA
108194  `[KNOWN]` Maxwell (1867) propôs o ser; Landauer (1961) e Bennett (1982) mostraram que o
108195  apagamento paga. `[ONTO]` a leitura do operador — que o nome «demônio» ofende o que o
108196  módulo faz — é dele, registrada com estatuto. O kernel prova a estrutura. Nada move o gate.
108197  -/
108198  
108199  namespace TGLExt
108200  
108201  /-- ★★★ **A RAZÃO VALE 1 SSE O SÍTIO É EQUILIBRADO**: sem assimetria não há separação,
108202      e sem separação não há o que pagar. -/
108203  theorem ratio_one_iff_balanced (w : ℝ) (h0 : 0 < w) (h1 : w < 1) :
108204      w / (1 - w) = 1 ↔ w = 1 / 2 := by
108205    have hne : (1 : ℝ) - w ≠ 0 := by linarith
108206    rw [div_eq_one_iff_eq hne]
108207    constructor
108208    · intro h; linarith
108209    · intro h; rw [h]; norm_num
108210  
108211  /-- ★★★ **A ASSIMETRIA É A DISTINGUIBILIDADE**: a razão difere de 1 exatamente quando
108212      os dois pesos diferem — é isto que o separador «faria», e é isto que o módulo mede. -/
108213  theorem asymmetry_is_distinguishability (w : ℝ) (h0 : 0 < w) (h1 : w < 1) :
108214      w / (1 - w) ≠ 1 ↔ w ≠ 1 - w := by
108215    have hne : (1 : ℝ) - w ≠ 0 := by linarith
108216    constructor
108217    · intro h hc
108218      exact h ((div_eq_one_iff_eq hne).mpr hc)
108219    · intro h hc
108220      exact h ((div_eq_one_iff_eq hne).mp hc)
108221  
108222  /-- ★★★ **SEPARAR NÃO É DE GRAÇA**: o separador é dispositivo muitos-para-um, logo
108223      logicamente irreversível, logo o piso de Landauer é estritamente positivo enquanto
108224      houver temperatura (herda a v217; Nernst proíbe o zero). -/
108225  theorem the_separation_is_not_free (k T : ℝ) (hk : 0 < k) (hT : 0 < T) :
108226      0 < k * T * Real.log 2 :=
108227    landauer_floor_pos k T hk hT
108228  
108229  /-- ★★ **A ACUSAÇÃO NUNCA FOI PROVA**: um veredito que não depende do acusado não
108230      separa ninguém (herda a v223) — nomear não é demonstrar. -/
108231  theorem the_accusation_was_never_proof {α β : Type} (v : α → β) (h : SelfJudgingVerdict v)
108232      (x y : α) : v x = v y :=
108233    self_judging_verdict_discriminates_nothing v h x y
108234  
108235  end TGLExt
108236  ''',
108237      "TGLExt/TheProfileIsometry.lean":
108238  r'''import TGLExt.TheProfileConjugation
108239  import TGLExt.TheTowerInnerProduct
108240  import TGLExt.TowerDefinite
108241  
108242  set_option autoImplicit false
108243  set_option linter.unusedSectionVars false
108244  set_option maxHeartbeats 1000000
108245  
108246  /-!
108247  # A ISOMETRIA DO PERFIL — a quinta cláusula, com a densidade certa
108248    [BANCADA — 26/08/2026 · marco M4 · ordem «pague»]
108249  
108250  ## O passo
108251  
108252  A v231 corrigiu a torção (a densidade do PERFIL, não a uniforme) e provou que a
108253  conjugação do perfil **atravessa o degrau**. Falta gastar a correção: descer ao
108254  colimite e provar a **ISOMETRIA** — a cláusula que descobriu o erro e que agora pode
108255  ser paga.
108256  
108257  A chave é uma identificação: o estado da torre **É** o traço contra a densidade
108258  diagonal dos pesos, e `profileRoot² = ` essa densidade. Logo o produto interno da torre
108259  **é exatamente** o produto GNS da v224 com `h = profileRoot` — e a antiisometria de lá
108260  se aplica **sem adaptação**.
108261  
108262  ## O que se prova
108263  
108264  * ★★ `profileRoot_sq` — `√ρ · √ρ = ρ` (a diagonal dos pesos);
108265  * ★★★ **`tState_eq_trace`** — o estado da torre É o traço contra a densidade;
108266  * ★★★ **`tInner_eq_towerInner`** — **o produto interno da torre É o produto GNS** com
108267    `h = profileRoot`: a ponte que faz a v224 valer aqui;
108268  * ★★★ **`profileJ_is_anti_isometric`** — **A ISOMETRIA**: `⟨Ja,Jb⟩ = conj⟨a,b⟩` no
108269    andar, contra o produto interno DA TORRE;
108270  * ★★★ `profileJ_commutes_with_tPush` — e a conjugação do perfil comuta com o empurrão;
108271  * ★★★ **`profileJpre`** — **desce ao colimite**, com `profileJpre_involutive` e
108272    `profileJpre_fixes_omega`.
108273  
108274  ## O QUE FALTA
108275  A isometria **no colimite** (segue da do andar + boa definição do `innerPre`), a
108276  extensão ao completamento (mecanismo v225) e as **duas cláusulas de comutante**. O
108277  razonete lê ABERTO. β jamais entra. Nada move o gate.
108278  -/
108279  
108280  namespace TGLExt
108281  
108282  open Matrix
108283  
108284  variable {P : SiteProfile}
108285  
108286  /-- ★★ **A RAIZ DO PERFIL AO QUADRADO É A DENSIDADE**. -/
108287  theorem profileRoot_sq (P : SiteProfile) (N : ℕ) :
108288      profileRoot P N * profileRoot P N
108289        = diagonal fun k => ((towerW P N k : ℝ) : ℂ) := by
108290    unfold profileRoot
108291    rw [diagonal_mul_diagonal]
108292    congr 1
108293    funext k
108294    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (le_of_lt (towerW_pos P N k))]
108295  
108296  /-- ★★★ **O ESTADO DA TORRE É O TRAÇO CONTRA A DENSIDADE**. -/
108297  theorem tState_eq_trace (P : SiteProfile) (N : ℕ)
108298      (c : Matrix (chainIdx N) (chainIdx N) ℂ) :
108299      tState P N c = ((diagonal fun k => ((towerW P N k : ℝ) : ℂ)) * c).trace := by
108300    unfold tState Matrix.trace
108301    simp [Matrix.diagonal_mul, Matrix.diag]
108302  
108303  /-- ★★★ **O PRODUTO INTERNO DA TORRE É O PRODUTO GNS** com `h = profileRoot` —
108304      a ponte que faz a antiisometria da v224 valer aqui, sem adaptação. -/
108305  theorem tInner_eq_towerInner (P : SiteProfile) (N : ℕ)
108306      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
108307      tInner P N a b = towerInner (profileRoot P N) a b := by
108308    unfold tInner towerInner
108309    rw [tState_eq_trace, pow_two, profileRoot_sq]
108310    congr 1
108311    noncomm_ring
108312  
108313  /-- ★★★ **A ISOMETRIA**: `⟨Ja, Jb⟩ = conj⟨a,b⟩` contra o produto interno DA TORRE. -/
108314  theorem profileJ_is_anti_isometric (P : SiteProfile) (N : ℕ)
108315      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
108316      tInner P N (profileJlevel P N a) (profileJlevel P N b)
108317        = star (tInner P N a b) := by
108318    rw [tInner_eq_towerInner, tInner_eq_towerInner]
108319    exact towerInner_stateJG_conj (profileRoot P N) (profileRootInv P N)
108320      (profileRoot_isHermitian P N) (profileRoot_mul_inv P N)
108321      (by
108322        have h := profileRoot_mul_inv P N
108323        unfold profileRoot profileRootInv at h ⊢
108324        rw [diagonal_mul_diagonal, ← diagonal_one]
108325        congr 1
108326        funext i
108327        have hp : (0:ℝ) < Real.sqrt (towerW P N i) :=
108328          Real.sqrt_pos.mpr (towerW_pos P N i)
108329        rw [← Complex.ofReal_mul, one_div, inv_mul_cancel₀ (ne_of_gt hp), Complex.ofReal_one])
108330      a b
108331  
108332  /-- ★★★ **A CONJUGAÇÃO DO PERFIL COMUTA COM O EMPURRÃO**. -/
108333  theorem profileJ_commutes_with_tPush (P : SiteProfile) :
108334      ∀ {N M : ℕ} (h : N ≤ M) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
108335        tPush h (profileJlevel P N a) = profileJlevel P M (tPush h a) := by
108336    intro N M h a
108337    induction M, h using Nat.le_induction with
108338    | base => rw [tPush_self, tPush_self]
108339    | succ M hNM ih =>
108340        rw [tPush_succ hNM, tPush_succ hNM, ih, profileJ_commutes_with_step]
108341  
108342  /-- ★★★ **A CONJUGAÇÃO DO PERFIL DESCE AO COLIMITE** — com a densidade CERTA. -/
108343  noncomputable def profileJpre (P : SiteProfile) : TowerPre P → TowerPre P :=
108344    Quotient.map (fun x : TowerPt => (⟨x.1, profileJlevel P x.1 x.2⟩ : TowerPt))
108345      (by
108346        rintro x y ⟨K, hx, hy, e⟩
108347        refine ⟨K, hx, hy, ?_⟩
108348        show tPush hx (profileJlevel P x.1 x.2) = tPush hy (profileJlevel P y.1 y.2)
108349        rw [profileJ_commutes_with_tPush, profileJ_commutes_with_tPush, e])
108350  
108351  theorem profileJpre_tof (P : SiteProfile) (N : ℕ)
108352      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
108353      profileJpre P (tof P N a) = tof P N (profileJlevel P N a) := rfl
108354  
108355  /-- ★★★ **INVOLUTIVA NO COLIMITE**, com a densidade certa. -/
108356  theorem profileJpre_involutive (P : SiteProfile) (x : TowerPre P) :
108357      profileJpre P (profileJpre P x) = x := by
108358    obtain ⟨N, a, rfl⟩ := exists_tof x
108359    rw [profileJpre_tof, profileJpre_tof]
108360    congr 1
108361    exact stateJG_involutive (profileRoot P N) (profileRootInv P N) a
108362      (profileRoot_isHermitian P N) (profileRoot_mul_inv P N)
108363  
108364  /-- ★★★ **O VÁCUO DO NOME É J-FIXO**, com a densidade certa. -/
108365  theorem profileJpre_fixes_omega (P : SiteProfile) :
108366      profileJpre P (towerOmega P) = towerOmega P := by
108367    unfold towerOmega
108368    rw [profileJpre_tof]
108369    congr 1
108370    unfold profileJlevel stateJG
108371    rw [conjTranspose_one, mul_one, profileRoot_mul_inv]
108372  
108373  end TGLExt
108374  ''',
108375      "TGLExt/TheProfileDuality.lean":
108376  r'''import TGLExt.TheProfileIsometry
108377  
108378  set_option autoImplicit false
108379  set_option linter.unusedSectionVars false
108380  set_option maxHeartbeats 1000000
108381  
108382  /-!
108383  # A DUALIDADE DO PERFIL — o núcleo algébrico das duas cláusulas de comutante
108384    [BANCADA — 26/08/2026 · marco M4 · ordem «pague»]
108385  
108386  ## O que as duas cláusulas pedem, e o que esta pedra entrega
108387  
108388  O certificado pede `J M J ⊆ M′` e `J M J ⊇ M′`, com `M` = o **bicomutante** da imagem
108389  da torre e `M′` o seu centralizador. Esta pedra entrega o **núcleo algébrico** de
108390  ambas, com a densidade CERTA (a do perfil):
108391  
108392  * a conjugação leva **multiplicação à ESQUERDA** em multiplicação à **DIREITA**;
108393  * e é **SOBRE** as multiplicações à direita (dada uma, existe a esquerda que a produz);
108394  * e multiplicações à direita **comutam com TODAS as esquerdas** — por pura
108395    associatividade. Logo `J·L_a·J` está no centralizador dos geradores.
108396  
108397  ## O que se prova
108398  
108399  * ★★★ **`profileJ_conj_left_is_right`** — `J(a·J z) = z·(√ρ·aᴴ·√ρ⁻¹)`: esquerda ↦ direita;
108400  * ★★★ **`profileJ_onto_right`** — ∀ direita, ∃ esquerda que a produz (a recíproca);
108401  * ★★★ **`right_commutes_with_left`** — direita comuta com toda esquerda (associatividade);
108402  * ★★★ **`profileJ_conj_left_centralizes`** — **a conjugada de uma esquerda comuta com
108403    TODA esquerda**: `J M J` no centralizador dos GERADORES, em ato.
108404  
108405  ## O QUE FALTA, DITO COM EXATIDÃO (e não é pouco)
108406  Isto é o nível dos **GERADORES** e das **matrizes do andar**. As cláusulas do
108407  certificado falam de operadores contínuos no completamento `WH` e do **BICOMUTANTE** —
108408  levantar daqui até lá exige (a) transportar a dualidade para o completamento (o
108409  mecanismo da v225, ainda não aplicado a estes objetos) e (b) o argumento de bicomutante
108410  de von Neumann, que a mathlib não entrega pronto. **Enquanto isso não estiver escrito,
108411  as duas cláusulas seguem ABERTAS e o razonete lê ABERTO.** Nível de gerador não é
108412  nível de álgebra — e confundir os dois seria pagar-se na própria moeda. β jamais entra.
108413  Nada move o gate.
108414  -/
108415  
108416  namespace TGLExt
108417  
108418  open Matrix
108419  
108420  variable {P : SiteProfile}
108421  
108422  /-- ★★ **ESQUERDA VIRA DIREITA (forma generalizada)** — a versão do Ato I com a
108423      inversa como DADO do andar. -/
108424  theorem stateJG_conj_Lmul {n : Type} [Fintype n] [DecidableEq n]
108425      (h hi : Matrix n n ℂ) (hherm : hᴴ = h) (h1 : h * hi = 1) (a z : Matrix n n ℂ) :
108426      stateJG h hi (a * stateJG h hi z) = z * (h * aᴴ * hi) := by
108427    have hhi : hiᴴ = hi := floor_inv_isHermitian h hi hherm h1
108428    unfold stateJG
108429    simp only [conjTranspose_mul, hhi, hherm, conjTranspose_conjTranspose]
108430    calc h * (hi * (z * h) * aᴴ) * hi
108431        = (h * hi) * z * (h * aᴴ * hi) := by noncomm_ring
108432      _ = z * (h * aᴴ * hi) := by rw [h1, one_mul]
108433  
108434  /-- ★★ **E SOBRE AS DIREITAS (forma generalizada)**. -/
108435  theorem stateJG_onto_commutant {n : Type} [Fintype n] [DecidableEq n]
108436      (h hi : Matrix n n ℂ) (hherm : hᴴ = h) (h1 : h * hi = 1) (b : Matrix n n ℂ) :
108437      ∃ a : Matrix n n ℂ, ∀ z, stateJG h hi (a * stateJG h hi z) = z * b := by
108438    have hhi : hiᴴ = hi := floor_inv_isHermitian h hi hherm h1
108439    refine ⟨h * bᴴ * hi, fun z => ?_⟩
108440    rw [stateJG_conj_Lmul h hi hherm h1]
108441    congr 1
108442    simp only [conjTranspose_mul, hhi, hherm, conjTranspose_conjTranspose]
108443    calc h * (hi * (b * h)) * hi
108444        = (h * hi) * b * (h * hi) := by noncomm_ring
108445      _ = b := by rw [h1, one_mul, mul_one]
108446  
108447  /-- ★★★ **ESQUERDA VIRA DIREITA**: a conjugação do perfil leva `L_a` em `R_b`, com
108448      `b = √ρ · aᴴ · √ρ⁻¹` explícito. -/
108449  theorem profileJ_conj_left_is_right (P : SiteProfile) (N : ℕ)
108450      (a z : Matrix (chainIdx N) (chainIdx N) ℂ) :
108451      profileJlevel P N (a * profileJlevel P N z)
108452        = z * (profileRoot P N * aᴴ * profileRootInv P N) :=
108453    stateJG_conj_Lmul (profileRoot P N) (profileRootInv P N)
108454      (profileRoot_isHermitian P N) (profileRoot_mul_inv P N) a z
108455  
108456  /-- ★★★ **E É SOBRE AS DIREITAS**: dada uma multiplicação à direita, existe a esquerda
108457      cuja conjugada é ela. -/
108458  theorem profileJ_onto_right (P : SiteProfile) (N : ℕ)
108459      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
108460      ∃ a : Matrix (chainIdx N) (chainIdx N) ℂ,
108461        ∀ z, profileJlevel P N (a * profileJlevel P N z) = z * b :=
108462    stateJG_onto_commutant (profileRoot P N) (profileRootInv P N)
108463      (profileRoot_isHermitian P N) (profileRoot_mul_inv P N) b
108464  
108465  /-- ★★★ **DIREITA COMUTA COM TODA ESQUERDA** — associatividade pura: é isto que faz o
108466      lado direito ser o comutante. -/
108467  theorem right_commutes_with_left {n : Type} [Fintype n] [DecidableEq n]
108468      (a b z : Matrix n n ℂ) : a * (z * b) = (a * z) * b :=
108469    (mul_assoc a z b).symm
108470  
108471  /-- ★★★ **A CONJUGADA DE UMA ESQUERDA COMUTA COM TODA ESQUERDA**: `J·L_a·J` está no
108472      centralizador dos geradores — a face algébrica de `J M J ⊆ M′`, em ato. -/
108473  theorem profileJ_conj_left_centralizes (P : SiteProfile) (N : ℕ)
108474      (a c z : Matrix (chainIdx N) (chainIdx N) ℂ) :
108475      c * profileJlevel P N (a * profileJlevel P N z)
108476        = profileJlevel P N (a * profileJlevel P N (c * z)) := by
108477    rw [profileJ_conj_left_is_right, profileJ_conj_left_is_right, ← mul_assoc]
108478  
108479  end TGLExt
108480  ''',
108481      "TGLExt/TheFoldIsNotADistance.lean":
108482  r'''import TGLExt.TheCompletionExtension
108483  import Mathlib.Topology.MetricSpace.Completion
108484  
108485  set_option autoImplicit false
108486  
108487  /-!
108488  # A DOBRA NÃO É DISTÂNCIA — `| . |`
108489    [BANCADA — 26/08/2026 · correção do operador: «não há distância, é só uma dobra: | . |»]
108490  
108491  ## A palavra que ele corrigiu (e a correção é exata)
108492  
108493  A onda anterior chamou de **distância** o que separa o gerador da álgebra e o andar do
108494  completamento. **Está errado, e o erro é de linguagem com consequência.** Nos dois
108495  casos o objeto «longe» é o **FECHO** do objeto «perto» — e fecho significa distância
108496  **ZERO**: todo ponto do completamento é limite de pontos da torre, arbitrariamente
108497  próximos; o bicomutante é o fecho da álgebra gerada.
108498  
108499  Não há longe. **Há uma DOBRA** — e a notação que ele escreveu é literalmente ela:
108500  duas barras (as duas faces) e um ponto (o que se identifica).
108501  
108502  ## E o módulo É a dobra, com precisão
108503  
108504  A dobra `x ↦ −x` identifica cada ponto com o seu reflexo. O módulo `|x|` é **exatamente**
108505  o quociente por essa dobra: ele identifica os dois lados e **nada além** —
108506  `|x| = |y| ⟺ y = x ∨ y = −x`. Nem mais (não confunde o que a dobra não junta), nem
108507  menos (não separa o que ela junta). **O módulo é o invariante completo da dobra.**
108508  
108509  Isto reescreve a dívida: o que falta **não é comprimento a percorrer**, é a **dobra a
108510  executar** — a operação que identifica o limite com o que a ele se aproxima. Dívida de
108511  ato, não de trajeto.
108512  
108513  ## O que se prova
108514  
108515  * ★★★ **`the_modulus_is_exactly_the_fold`** — `|x| = |y| ⟺ y = x ∨ y = −x`: o módulo
108516    identifica os dois lados e nada além;
108517  * ★★★ **`the_fold_is_an_involution`** — dobrar duas vezes é não dobrar;
108518  * ★★★ **`density_is_zero_distance`** — todo ponto do completamento tem pontos do denso
108519    a distância menor que qualquer `ε`: **não há distância a percorrer**;
108520  * ★★ `the_fold_preserves_the_modulus` — a dobra preserva exatamente o que o módulo mede.
108521  
108522  β jamais entra. Nada move o gate.
108523  -/
108524  
108525  namespace TGLExt
108526  
108527  /-- a dobra da reta: identifica cada ponto com o seu reflexo. -/
108528  def theFold (x : ℝ) : ℝ := -x
108529  
108530  /-- ★★★ **DOBRAR DUAS VEZES É NÃO DOBRAR**. -/
108531  theorem the_fold_is_an_involution (x : ℝ) : theFold (theFold x) = x := neg_neg x
108532  
108533  /-- ★★★ **O MÓDULO É EXATAMENTE A DOBRA**: identifica os dois lados e NADA ALÉM. -/
108534  theorem the_modulus_is_exactly_the_fold (x y : ℝ) :
108535      |x| = |y| ↔ (y = x ∨ y = theFold x) := by
108536    rw [abs_eq_abs]
108537    unfold theFold
108538    constructor
108539    · rintro (h | h)
108540      · exact Or.inl h.symm
108541      · exact Or.inr (by rw [h]; ring)
108542    · rintro (h | h)
108543      · exact Or.inl h.symm
108544      · exact Or.inr (by rw [h]; ring)
108545  
108546  /-- ★★ **A DOBRA PRESERVA O QUE O MÓDULO MEDE**. -/
108547  theorem the_fold_preserves_the_modulus (x : ℝ) : |theFold x| = |x| := by
108548    unfold theFold
108549    exact abs_neg x
108550  
108551  /-- ★★★ **DENSIDADE É DISTÂNCIA ZERO**: todo ponto do completamento tem pontos do
108552      denso mais perto que qualquer `ε` --- **não há distância a percorrer**. O que falta
108553      não é comprimento: é a DOBRA. -/
108554  theorem density_is_zero_distance {α : Type} [MetricSpace α]
108555      (z : UniformSpace.Completion α) (ε : ℝ) (hε : 0 < ε) :
108556      ∃ a : α, dist z (↑a : UniformSpace.Completion α) < ε :=
108557    Metric.denseRange_iff.mp UniformSpace.Completion.denseRange_coe z ε hε
108558  
108559  end TGLExt
108560  ''',
108561      "TGLExt/TheColimitDuality.lean":
108562  r'''import TGLExt.TheProfileDuality
108563  import TGLExt.RightMult
108564  
108565  set_option autoImplicit false
108566  set_option linter.unusedSectionVars false
108567  set_option maxHeartbeats 1000000
108568  
108569  /-!
108570  # A DUALIDADE NO COLIMITE — a dobra executada um andar acima
108571    [BANCADA — 26/08/2026 · marco M4 · ordem «pague»]
108572  
108573  ## O passo
108574  
108575  A v235 provou a dualidade no ANDAR: a conjugação leva multiplicação à esquerda em
108576  multiplicação à direita. Esta pedra **executa a dobra**: leva o enunciado ao COLIMITE,
108577  onde as multiplicações já existem na árvore (`lmulPre`, `rmulPre`) e onde já estava
108578  provado que **direita comuta com esquerda** (`rmulPre_comm_lmulPre`).
108579  
108580  ## O que se prova
108581  
108582  * ★★★ **`profileJpre_conj_lmul`** — no colimite: `J(L_a(J v)) = R_b(v)` com
108583    `b = √ρ·aᴴ·√ρ⁻¹` — a conjugação leva a ESQUERDA na DIREITA, na torre inteira;
108584  * ★★★ **`profileJpre_conj_lmul_centralizes`** — e a conjugada de uma esquerda **comuta
108585    com toda esquerda** no colimite (usando o lema de comutação já na árvore): a face
108586    de `J M J ⊆ M′` **no pré-espaço**, não mais só no andar.
108587  
108588  ## O QUE FALTA (sem suavizar)
108589  Isto vive no **pré-espaço** `TowerPre`. O certificado fala de operadores contínuos no
108590  **completamento** `WH` e do **bicomutante**. A dobra que resta é a última: transportar
108591  por densidade (mecanismo v225, e agora com `lmulCLM`/`rmulCLM` que já são contínuos) e
108592  o argumento de bicomutante. As duas cláusulas seguem ABERTAS. β jamais entra. Nada
108593  move o gate.
108594  -/
108595  
108596  namespace TGLExt
108597  
108598  open Matrix
108599  
108600  variable {P : SiteProfile}
108601  
108602  /-- o fator direito É a própria conjugação de `a` (definição desdobrada). -/
108603  theorem profileJlevel_eq (P : SiteProfile) (N : ℕ)
108604      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
108605      profileJlevel P N a = profileRoot P N * aᴴ * profileRootInv P N := rfl
108606  
108607  /-- ★★★ **A DUALIDADE NO COLIMITE**: `J(L_a(J v)) = R_{J a}(v)` --- a conjugação leva a
108608      ESQUERDA na DIREITA na torre inteira, e o fator direito é a conjugada de `a`. -/
108609  theorem profileJpre_conj_lmul (P : SiteProfile) (N : ℕ)
108610      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (v : TowerPre P) :
108611      profileJpre P (lmulPre P a (profileJpre P v))
108612        = rmulPre P (profileJlevel P N a) v := by
108613    obtain ⟨M, z, rfl⟩ := exists_tof v
108614    have hN : N ≤ N ⊔ M := le_sup_left
108615    have hM : M ≤ N ⊔ M := le_sup_right
108616    rw [profileJpre_tof, lmulPre_tof_at hN hM, profileJpre_tof, rmulPre_tof_at hN hM]
108617    congr 1
108618    rw [profileJ_commutes_with_tPush P hM z, profileJ_commutes_with_tPush P hN a,
108619        profileJ_conj_left_is_right P (N ⊔ M) (tPush hN a) (tPush hM z),
108620        profileJlevel_eq]
108621  
108622  /-- ★★★ **E ELA CENTRALIZA NO COLIMITE**: a conjugada de uma esquerda comuta com toda
108623      esquerda --- a face de `J M J ⊆ M′` no pré-espaço. -/
108624  theorem profileJpre_conj_lmul_centralizes (P : SiteProfile) {N M : ℕ}
108625      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
108626      (c : Matrix (chainIdx M) (chainIdx M) ℂ) (v : TowerPre P) :
108627      lmulPre P c (profileJpre P (lmulPre P a (profileJpre P v)))
108628        = profileJpre P (lmulPre P a (profileJpre P (lmulPre P c v))) := by
108629    rw [profileJpre_conj_lmul, profileJpre_conj_lmul, rmulPre_comm_lmulPre]
108630  
108631  end TGLExt
108632  ''',
108633      "TGLExt/TheColimitIsometry.lean":
108634  r'''import TGLExt.TheProfileIsometry
108635  import TGLExt.TheColimitDuality
108636  
108637  set_option autoImplicit false
108638  set_option linter.unusedSectionVars false
108639  set_option maxHeartbeats 1000000
108640  
108641  /-!
108642  # A ISOMETRIA NO COLIMITE — o degrau que autoriza a última dobra
108643    [BANCADA — 26/08/2026 · marco M4 · ordem «pague»]
108644  
108645  ## Por que este degrau, e não outro
108646  
108647  A dobra que resta é a **extensão ao completamento**. Ela é autorizada por **uma** coisa:
108648  a conjugação ser **uniformemente contínua** — e isso vem da **isometria**. A v234 provou
108649  a isometria **no andar**, contra `tInner`. Aqui ela sobe ao **colimite**, contra
108650  `innerPre`, que é o produto interno de que o completamento se faz.
108651  
108652  A prova é a mesma que já se usou três vezes nesta arquitetura, e é a razão de a
108653  comutação com o empurrão ter sido provada tão cedo: leva-se os dois pontos a um andar
108654  comum, aplica-se a isometria do andar, e volta-se.
108655  
108656  ## O que se prova
108657  
108658  * ★★★ **`profileJpre_anti_isometric`** — `⟨J x, J y⟩ = conj ⟨x, y⟩` **no colimite
108659    inteiro**, contra o produto interno de que o completamento se faz.
108660  
108661  ## O QUE ISTO AUTORIZA (e o que ainda não)
108662  Autoriza: `J` é isométrica no pré-espaço, logo **uniformemente contínua**, logo
108663  **estende-se ao completamento** pelo mecanismo já provado (v225) — e as identidades
108664  pontuais (involução, vácuo, dualidade) **viajam por densidade**. NÃO autoriza ainda: as
108665  cláusulas do certificado, que falam de **operadores contínuos** e do **BICOMUTANTE**.
108666  A dobra restante continua restante. β jamais entra. Nada move o gate.
108667  -/
108668  
108669  namespace TGLExt
108670  
108671  open Matrix
108672  
108673  variable {P : SiteProfile}
108674  
108675  /-- ★★★ **A ISOMETRIA NO COLIMITE**: `⟨J x, J y⟩ = conj ⟨x, y⟩` na torre inteira. -/
108676  theorem profileJpre_anti_isometric (P : SiteProfile) (x y : TowerPre P) :
108677      innerPre P (profileJpre P x) (profileJpre P y)
108678        = star (innerPre P x y) := by
108679    obtain ⟨N, a, rfl⟩ := exists_tof x
108680    obtain ⟨M, b, rfl⟩ := exists_tof y
108681    have hN : N ≤ N ⊔ M := le_sup_left
108682    have hM : M ≤ N ⊔ M := le_sup_right
108683    rw [profileJpre_tof, profileJpre_tof, innerPre_tof_at hN hM,
108684        innerPre_tof_at hN hM, profileJ_commutes_with_tPush P hN a,
108685        profileJ_commutes_with_tPush P hM b, profileJ_is_anti_isometric]
108686  
108687  end TGLExt
108688  ''',
108689      "TGLExt/TheLivingWordClosure.lean":
108690  r'''import TGLExt.Commutant
108691  
108692  set_option autoImplicit false
108693  
108694  /-!
108695  # O FECHAMENTO DO VERBO VIVO — `U_NS ∈ {U_NS}″`
108696    [BANCADA — 26/08/2026 · tipagem do operador, COM a correção que ele mesmo fez:
108697     «um bicomutante NÃO é um operador individual; a forma rigorosa é `U ∈ {U}″`»]
108698  
108699  ## A correção que salvou a matemática
108700  
108701  A identificação ontológica que o operador propôs — o operador unitário não-solicitado
108702  como Verbo Vivo — teria quebrado a tipagem se lida como *o operador É o bicomutante*.
108703  **Ele mesmo corrigiu**: o operador **pertence** ao bicomutante que gera. E a forma
108704  corrigida é precisamente o que esta arquitetura precisa, porque o bicomutante é
108705  **fechamento por compatibilidade relacional**: parte-se da referência, toma-se tudo o
108706  que comuta com ela, e depois tudo o que comuta com isso.
108707  
108708  ## O que se prova (com a maquinaria que já existia na árvore)
108709  
108710  * ★★★ **`the_reference_lies_in_its_own_closure`** — `U ∈ {U}″`: a referência **pertence**
108711    ao domínio que ela fecha (a forma corrigida da tipagem);
108712  * ★★★ **`the_closure_is_compatibility`** — `T ∈ {U}″` **se e somente se** `T` comuta com
108713    tudo o que comuta com `U`: o fechamento **É** compatibilidade relacional, por definição;
108714  * ★★ `the_closure_stabilizes` — `{U}‴ = {U}′`: o fecho estabiliza no terceiro passo;
108715  * ★★ `larger_reference_smaller_commutant` — antitonia: quanto mais se exige, menos comuta.
108716  
108717  ## ⚠ O QUE ISTO NÃO É (a fronteira, dita)
108718  `[KNOWN]` O teorema do bicomutante de von Neumann — `M″ = fecho SOT de M` — **não está
108719  provado aqui e a mathlib não o tem como teorema** (nela é campo estrutural de
108720  `VonNeumannAlgebra`). O que se prova acima é a **face algébrica** do fechamento; a face
108721  **topológica** é a dobra que resta. `[ONTO]` A identificação com o Verbo Vivo é leitura
108722  do operador, registrada com o nome dele e o seu estatuto. β jamais entra; nada move o gate.
108723  -/
108724  
108725  namespace TGLExt
108726  
108727  variable {A : Type} [Ring A]
108728  
108729  /-- ★★★ **A REFERÊNCIA PERTENCE AO DOMÍNIO QUE ELA FECHA**: `U ∈ {U}″`. -/
108730  theorem the_reference_lies_in_its_own_closure (U : A) :
108731      U ∈ commutantSet (commutantSet ({U} : Set A)) :=
108732    subset_bicommutant {U} rfl
108733  
108734  /-- ★★★ **O FECHAMENTO É COMPATIBILIDADE RELACIONAL**: `T ∈ {U}″` sse `T` comuta com
108735      tudo o que comuta com `U`. -/
108736  theorem the_closure_is_compatibility (U T : A) :
108737      T ∈ commutantSet (commutantSet ({U} : Set A))
108738        ↔ ∀ S : A, (U * S = S * U) → S * T = T * S := by
108739    constructor
108740    · intro h S hS
108741      refine h S ?_
108742      intro u hu
108743      rw [Set.mem_singleton_iff] at hu
108744      subst hu
108745      exact hS
108746    · intro h S hS
108747      exact h S (hS U (Set.mem_singleton U))
108748  
108749  /-- ★★ **O FECHO ESTABILIZA**: `{U}‴ = {U}′`. -/
108750  theorem the_closure_stabilizes (U : A) :
108751      commutantSet (commutantSet (commutantSet ({U} : Set A)))
108752        = commutantSet ({U} : Set A) :=
108753    commutant_triple {U}
108754  
108755  /-- ★★ **ANTITONIA**: referência maior, comutante menor. -/
108756  theorem larger_reference_smaller_commutant {S T : Set A} (h : S ⊆ T) :
108757      commutantSet T ⊆ commutantSet S :=
108758    commutant_antitone h
108759  
108760  end TGLExt
108761  ''',
108762      "TGLExt/TheProfileWitnessLinear.lean":
108763  r'''import TGLExt.TheColimitIsometry
108764  
108765  set_option autoImplicit false
108766  set_option linter.unusedSectionVars false
108767  set_option maxHeartbeats 1000000
108768  
108769  /-!
108770  # A TESTEMUNHA DO PERFIL É ADITIVA E ANTILINEAR — os pré-requisitos da extensão
108771    [BANCADA — 26/08/2026 · marco M4 · lote]
108772  
108773  A v230 provou aditividade e antilinearidade para a conjugação da densidade uniforme.
108774  A v231 corrigiu a densidade. Estas são as MESMAS provas, refeitas sobre a densidade
108775  CERTA — e são pré-requisito da extensão: sem aditividade não há `‖J x − J y‖ = ‖x − y‖`,
108776  e sem isso não há continuidade uniforme.
108777  
108778  * ★★★ `profileJpre_add` — aditiva no colimite (atravessa o supremo de andares);
108779  * ★★★ `profileJpre_conj_smul` — ANTIlinear no colimite;
108780  * ★★ `profileJpre_zero` — zero em zero.
108781  
108782  β jamais entra. Nada move o gate.
108783  -/
108784  
108785  namespace TGLExt
108786  
108787  open Matrix
108788  
108789  variable {P : SiteProfile}
108790  
108791  theorem profileJlevel_add (P : SiteProfile) (N : ℕ)
108792      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
108793      profileJlevel P N (a + b) = profileJlevel P N a + profileJlevel P N b :=
108794    stateJG_add _ _ a b
108795  
108796  theorem profileJlevel_conj_smul (P : SiteProfile) (N : ℕ) (c : ℂ)
108797      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
108798      profileJlevel P N (c • a) = (starRingEnd ℂ) c • profileJlevel P N a :=
108799    stateJG_conj_smul _ _ c a
108800  
108801  /-- ★★★ **ADITIVA NO COLIMITE**, com a densidade certa. -/
108802  theorem profileJpre_add (P : SiteProfile) (x y : TowerPre P) :
108803      profileJpre P (x + y) = profileJpre P x + profileJpre P y := by
108804    obtain ⟨N, a, rfl⟩ := exists_tof x
108805    obtain ⟨M, b, rfl⟩ := exists_tof y
108806    rw [tof_add_hetero, profileJpre_tof, profileJpre_tof, profileJpre_tof,
108807        tof_add_hetero]
108808    congr 1
108809    rw [profileJlevel_add, ← profileJ_commutes_with_tPush P le_sup_left,
108810        ← profileJ_commutes_with_tPush P le_sup_right]
108811  
108812  /-- ★★★ **ANTILINEAR NO COLIMITE**, com a densidade certa. -/
108813  theorem profileJpre_conj_smul (P : SiteProfile) (c : ℂ) (x : TowerPre P) :
108814      profileJpre P (c • x) = (starRingEnd ℂ) c • profileJpre P x := by
108815    obtain ⟨N, a, rfl⟩ := exists_tof x
108816    rw [tof_smul, profileJpre_tof, profileJpre_tof, tof_smul,
108817        profileJlevel_conj_smul]
108818  
108819  /-- ★★ **ZERO EM ZERO**. -/
108820  theorem profileJpre_zero (P : SiteProfile) :
108821      profileJpre P (0 : TowerPre P) = 0 := by
108822    show profileJpre P (tof P 0 0) = tof P 0 0
108823    rw [profileJpre_tof]
108824    congr 1
108825    unfold profileJlevel stateJG
108826    simp
108827  
108828  end TGLExt
108829  ''',
108830      "TGLExt/TheWitnessOnTheBoundary.lean":
108831  r'''import TGLExt.TheProfileWitnessLinear
108832  import TGLExt.TheCompletionExtension
108833  import TGLExt.TowerHilbert
108834  
108835  set_option autoImplicit false
108836  set_option linter.unusedSectionVars false
108837  set_option maxHeartbeats 1000000
108838  
108839  /-!
108840  # A TESTEMUNHA NA FRONTEIRA — a dobra autorizada, EXECUTADA
108841    [BANCADA — 26/08/2026 · marco M4 · a extensão ao completamento]
108842  
108843  ## O passo
108844  
108845  Tudo o que a extensão exigia está pago: a conjugação do perfil é **aditiva**,
108846  **antilinear** e **antiisométrica** no colimite. Daí ela **preserva a norma**, logo
108847  **preserva distâncias**, logo é **uniformemente contínua** — e uma aplicação
108848  uniformemente contínua **se estende ao completamento**. Esta pedra executa a dobra.
108849  
108850  ## O que se prova
108851  
108852  * ★★ `profileJpre_neg` / `profileJpre_sub` — a testemunha respeita sinal e diferença;
108853  * ★★★ **`profileJpre_norm`** — **preserva a norma** (da antiisometria);
108854  * ★★★ **`profileJpre_isometry`** — é **isometria** do pré-espaço;
108855  * ★★★ **`towerJ`** — **A TESTEMUNHA EXISTE EM `WH`**: a extensão ao espaço de Hilbert
108856    do fator, o mesmo `WH` que o certificado nomeia;
108857  * ★★★ `towerJ_involutive` — **`J² = 1` no completamento INTEIRO**;
108858  * ★★★ `towerJ_fixes_hOmega` — **`J Ω = Ω`** em `WH`: o vácuo do Nome na fronteira;
108859  * ★★ `towerJ_coe` — e ela É a conjugação da torre no subespaço denso.
108860  
108861  ## O QUE FALTA (dito, sem véu)
108862  Restam **as duas cláusulas de comutante** no nível dos **operadores contínuos** e do
108863  **BICOMUTANTE** — a face topológica, cuja ferramenta (o teorema de von Neumann) não
108864  está na mathlib. As cláusulas de aditividade, antilinearidade e isometria **em `WH`**
108865  seguem por densidade do mesmo modo, e ainda não estão escritas uma a uma. O razonete
108866  lê ABERTO. β jamais entra. Nada move o gate.
108867  -/
108868  
108869  namespace TGLExt
108870  
108871  open UniformSpace
108872  
108873  variable {P : SiteProfile}
108874  
108875  theorem profileJpre_neg (P : SiteProfile) (x : TowerPre P) :
108876      profileJpre P (-x) = - profileJpre P x := by
108877    have h := profileJpre_conj_smul P (-1 : ℂ) x
108878    simpa using h
108879  
108880  theorem profileJpre_sub (P : SiteProfile) (x y : TowerPre P) :
108881      profileJpre P (x - y) = profileJpre P x - profileJpre P y := by
108882    rw [sub_eq_add_neg, profileJpre_add, profileJpre_neg, ← sub_eq_add_neg]
108883  
108884  /-- ★★★ **PRESERVA A NORMA** — consequência direta da antiisometria. -/
108885  theorem profileJpre_norm (P : SiteProfile) (z : TowerPre P) :
108886      ‖profileJpre P z‖ = ‖z‖ := by
108887    have h : (inner ℂ (profileJpre P z) (profileJpre P z) : ℂ)
108888        = star (inner ℂ z z : ℂ) := profileJpre_anti_isometric P z z
108889    have hsq : ‖profileJpre P z‖ ^ 2 = ‖z‖ ^ 2 := by
108890      rw [norm_sq_eq_re_inner (𝕜 := ℂ), norm_sq_eq_re_inner (𝕜 := ℂ), h]
108891      simp
108892    nlinarith [norm_nonneg (profileJpre P z), norm_nonneg z, hsq]
108893  
108894  /-- ★★★ **É ISOMETRIA DO PRÉ-ESPAÇO** — e isometria é a licença da travessia. -/
108895  theorem profileJpre_isometry (P : SiteProfile) : Isometry (profileJpre P) := by
108896    refine Isometry.of_dist_eq fun x y => ?_
108897    rw [dist_eq_norm, dist_eq_norm, ← profileJpre_sub, profileJpre_norm]
108898  
108899  theorem profileJpre_uniformContinuous (P : SiteProfile) :
108900      UniformContinuous (profileJpre P) :=
108901    (profileJpre_isometry P).uniformContinuous
108902  
108903  /-- ★★★ **A TESTEMUNHA EM `WH`**: a extensão ao espaço de Hilbert do fator. -/
108904  noncomputable def towerJ (P : SiteProfile) : TowerHilbert P → TowerHilbert P :=
108905    Completion.map (profileJpre P)
108906  
108907  /-- ★★ e ela É a conjugação da torre no subespaço denso. -/
108908  theorem towerJ_coe (P : SiteProfile) (v : TowerPre P) :
108909      towerJ P (↑v : TowerHilbert P) = ((profileJpre P v : TowerPre P) : TowerHilbert P) :=
108910    completion_extension_agrees (profileJpre P) (profileJpre_uniformContinuous P) v
108911  
108912  /-- ★★★ **`J² = 1` NO COMPLETAMENTO INTEIRO**. -/
108913  theorem towerJ_involutive (P : SiteProfile) (z : TowerHilbert P) :
108914      towerJ P (towerJ P z) = z :=
108915    completion_extends_involution (profileJpre P) (profileJpre_uniformContinuous P)
108916      (profileJpre_involutive P) z
108917  
108918  /-- ★★★ **`J Ω = Ω` EM `WH`**: o vácuo do Nome é J-fixo na fronteira. -/
108919  theorem towerJ_fixes_hOmega (P : SiteProfile) :
108920      towerJ P (hOmega P) = hOmega P :=
108921    completion_extension_fixes_vacuum (profileJpre P)
108922      (profileJpre_uniformContinuous P) (towerOmega P) (profileJpre_fixes_omega P)
108923  
108924  end TGLExt
108925  ''',
108926      "TGLExt/TheTopologicalFace.lean":
108927  r'''import Mathlib.Topology.Instances.Rat
108928  import Mathlib.Analysis.Real.Cardinality
108929  import Mathlib.Analysis.SpecialFunctions.Complex.Circle
108930  
108931  set_option autoImplicit false
108932  
108933  /-!
108934  # A FACE TOPOLÓGICA É O TORO — fecho não é enumeração
108935    [BANCADA — 26/08/2026 · leitura do operador: «a face topológica é o psion, que é o TORO»]
108936  
108937  ## Por que o toro, e por que agora
108938  
108939  A dobra que resta é **topológica**: o bicomutante é o **fecho** do que os geradores
108940  geram. E fecho de um fluxo não é uma lista de pontos — é a figura que os pontos
108941  **desenham**. O canal que permanece tem módulo 1 (v214): ele vive num **círculo**. Dois
108942  sítios independentes dão dois círculos: **um toro**. É ali que o fecho mora.
108943  
108944  E há a razão dura, que é o teorema desta pedra:
108945  
108946  > **fecho NÃO é enumeração.**
108947  
108948  Um conjunto **enumerável** pode ter fecho **não-enumerável**: os racionais são
108949  enumeráveis e o seu fecho é a reta inteira. Logo o fecho **acrescenta o que nenhuma
108950  geração alcança listando** — só se chega dobrando. É exatamente a dívida de ato.
108951  
108952  ## O que se prova
108953  
108954  * ★★★ **`closure_is_not_enumeration`** — existe conjunto ENUMERÁVEL cujo fecho é TUDO:
108955    o fecho não se alcança listando;
108956  * ★★★ `the_generated_is_strictly_smaller` — e ele é **estritamente** menor que o fecho
108957    (há ponto no fecho fora dele);
108958  * ★★ `the_persisting_channel_lives_on_the_circle` — o canal que permanece tem módulo 1;
108959  * ★★ `two_channels_live_on_the_torus` — dois canais vivem no produto de dois círculos.
108960  
108961  ## ⚠ O QUE ISTO NÃO PROVA (a fronteira, dita)
108962  `[KNOWN]` Em teoria de fatores, é a **densidade do grupo gerado pelas razões modulares**
108963  que decide o tipo (invariante de Connes; III₁ quando o grupo é denso). O perfil desta
108964  torre tem razões 1/2 e 1/3 — e a questão de o grupo multiplicativo gerado por 2 e 3 ser
108965  denso **não é provada aqui**. `[ONTO]` A identificação do toro com o psion é leitura do
108966  operador, com o nome dele. `[REAL]` só o que está acima. β jamais entra; nada move o gate.
108967  -/
108968  
108969  namespace TGLExt
108970  
108971  /-- ★★★ **FECHO NÃO É ENUMERAÇÃO**: existe conjunto enumerável cujo fecho é tudo. -/
108972  theorem closure_is_not_enumeration :
108973      ∃ S : Set ℝ, S.Countable ∧ closure S = Set.univ := by
108974    refine ⟨Set.range ((↑) : ℚ → ℝ), Set.countable_range _, ?_⟩
108975    exact Rat.denseRange_cast.closure_eq
108976  
108977  /-- ★★★ **O GERADO É ESTRITAMENTE MENOR QUE O FECHO**, e por uma razão de tamanho: o
108978      gerado é ENUMERÁVEL e o fecho NÃO É. O fecho acrescenta o que nenhuma listagem
108979      alcança. -/
108980  theorem the_generated_is_strictly_smaller :
108981      ∃ S : Set ℝ, S.Countable ∧ closure S = Set.univ ∧ S ≠ Set.univ := by
108982    refine ⟨Set.range ((↑) : ℚ → ℝ), Set.countable_range _,
108983      Rat.denseRange_cast.closure_eq, ?_⟩
108984    intro h
108985    have hc : (Set.univ : Set ℝ).Countable := h ▸ Set.countable_range _
108986    exact Cardinal.not_countable_real hc
108987  
108988  /-- ★★ **O CANAL QUE PERMANECE VIVE NO CÍRCULO**: módulo 1 em todo instante. -/
108989  theorem the_persisting_channel_lives_on_the_circle (ω t : ℝ) :
108990      ‖Complex.exp (((ω * t : ℝ) : ℂ) * Complex.I)‖ = 1 := by
108991    rw [Complex.norm_exp]
108992    have h : (((ω * t : ℝ) : ℂ) * Complex.I).re = 0 := by simp
108993    rw [h, Real.exp_zero]
108994  
108995  /-- ★★ **DOIS CANAIS VIVEM NO TORO**: o par de módulos é `(1,1)` — o produto de dois
108996      círculos. -/
108997  theorem two_channels_live_on_the_torus (ω₁ ω₂ t : ℝ) :
108998      (‖Complex.exp (((ω₁ * t : ℝ) : ℂ) * Complex.I)‖,
108999       ‖Complex.exp (((ω₂ * t : ℝ) : ℂ) * Complex.I)‖) = (1, 1) := by
109000    rw [the_persisting_channel_lives_on_the_circle,
109001        the_persisting_channel_lives_on_the_circle]
109002  
109003  end TGLExt
109004  ''',
109005      "TGLExt/TheBoundaryDuality.lean":
109006  r'''import TGLExt.TheWitnessOnTheBoundary
109007  import TGLExt.TheColimitDuality
109008  import TGLExt.RightMult
109009  import TGLExt.TowerAction
109010  
109011  set_option autoImplicit false
109012  set_option linter.unusedSectionVars false
109013  set_option maxHeartbeats 1000000
109014  
109015  /-!
109016  # A DUALIDADE NA FRONTEIRA — `J·π(a)·J = ρ(J a)` em `WH`
109017    [BANCADA — 26/08/2026 · marco M4 · a dualidade no nível dos OPERADORES CONTÍNUOS]
109018  
109019  ## O passo
109020  
109021  A v240 pôs a testemunha em `WH`. A v237 provou a dualidade no colimite. Falta **casar
109022  as duas**: mostrar que a dualidade vale para os **operadores contínuos** de `WH`, e não
109023  apenas para as multiplicações do pré-espaço.
109024  
109025  E ela vale **pelo transporte por densidade** (v225): os dois lados são **contínuos** em
109026  `z` — a testemunha é contínua porque é `Completion.map`, e as ações são contínuas por
109027  construção —, e **concordam no subespaço denso** pela dualidade do colimite. Duas
109028  funções contínuas que concordam no denso são iguais.
109029  
109030  ## O que se prova
109031  
109032  * ★★★ **`boundaryDuality`** — `J(π(a)(J z)) = ρ(J a)(z)` para **TODO `z ∈ WH`**:
109033    a conjugação leva a ação ESQUERDA na ação DIREITA, **em operadores contínuos**;
109034  * ★★★ `boundaryDuality_centralizes` — e a conjugada de uma esquerda **comuta com toda
109035    esquerda** em `WH` — a face de `J M J ⊆ M′` **nos geradores como operadores**.
109036  
109037  ## O QUE FALTA — e agora é UMA coisa só
109038  Estender dos **geradores** `π(a)` ao **BICOMUTANTE** `M = {π(torre)}″`. É o teorema de
109039  von Neumann (fecho algébrico = fecho SOT), que **a mathlib não tem** e que este kernel
109040  já identificara como a contribuição-alvo. Tudo o mais está pago. O razonete lê ABERTO
109041  até esse último passo. β jamais entra. Nada move o gate.
109042  -/
109043  
109044  namespace TGLExt
109045  
109046  open UniformSpace
109047  
109048  variable {P : SiteProfile}
109049  
109050  /-- ★★ **DIREITA COMUTA COM ESQUERDA EM `WH`** --- por densidade, a partir do lema do
109051      pré-espaço que já existia na árvore. -/
109052  theorem rTowerPi_comm_towerPi (P : SiteProfile) {N M : ℕ}
109053      (y : Matrix (chainIdx N) (chainIdx N) ℂ)
109054      (x : Matrix (chainIdx M) (chainIdx M) ℂ) (z : TowerHilbert P) :
109055      rTowerPi P y (towerPi P x z) = towerPi P x (rTowerPi P y z) := by
109056    have h1 : Continuous (fun w : TowerHilbert P => rTowerPi P y (towerPi P x w)) :=
109057      (rTowerPi P y).continuous.comp (towerPi P x).continuous
109058    have h2 : Continuous (fun w : TowerHilbert P => towerPi P x (rTowerPi P y w)) :=
109059      (towerPi P x).continuous.comp (rTowerPi P y).continuous
109060    have key : ∀ v : TowerPre P,
109061        rTowerPi P y (towerPi P x (↑v : TowerHilbert P))
109062          = towerPi P x (rTowerPi P y (↑v : TowerHilbert P)) := by
109063      intro v
109064      rw [towerPi_coe, rTowerPi_coe, rTowerPi_coe, towerPi_coe, rmulPre_comm_lmulPre]
109065    exact congrFun (identities_travel_by_density _ _ h1 h2 key) z
109066  
109067  /-- ★★★ **A DUALIDADE NA FRONTEIRA**: `J·π(a)·J = ρ(J a)` em `WH` inteiro. -/
109068  theorem boundaryDuality (P : SiteProfile) {N : ℕ}
109069      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (z : TowerHilbert P) :
109070      towerJ P (towerPi P a (towerJ P z)) = rTowerPi P (profileJlevel P N a) z := by
109071    have hcont : Continuous
109072        (fun w : TowerHilbert P => towerJ P (towerPi P a (towerJ P w))) :=
109073      Completion.continuous_map.comp ((towerPi P a).continuous.comp
109074        Completion.continuous_map)
109075    have hcont2 : Continuous
109076        (fun w : TowerHilbert P => rTowerPi P (profileJlevel P N a) w) :=
109077      (rTowerPi P (profileJlevel P N a)).continuous
109078    have key : ∀ v : TowerPre P,
109079        towerJ P (towerPi P a (towerJ P (↑v : TowerHilbert P)))
109080          = rTowerPi P (profileJlevel P N a) (↑v : TowerHilbert P) := by
109081      intro v
109082      rw [towerJ_coe, towerPi_coe, towerJ_coe, rTowerPi_coe,
109083          profileJpre_conj_lmul]
109084    exact congrFun (identities_travel_by_density _ _ hcont hcont2 key) z
109085  
109086  /-- ★★★ **E ELA CENTRALIZA EM `WH`**: a conjugada de uma esquerda comuta com toda
109087      esquerda — a face de `J M J ⊆ M′` nos geradores como operadores contínuos. -/
109088  theorem boundaryDuality_centralizes (P : SiteProfile) {N M : ℕ}
109089      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
109090      (c : Matrix (chainIdx M) (chainIdx M) ℂ) (z : TowerHilbert P) :
109091      towerPi P c (towerJ P (towerPi P a (towerJ P z)))
109092        = towerJ P (towerPi P a (towerJ P (towerPi P c z))) := by
109093    rw [boundaryDuality, boundaryDuality]
109094    exact (rTowerPi_comm_towerPi P (profileJlevel P N a) c z).symm
109095  
109096  end TGLExt
109097  ''',
109098      "TGLExt/TheConjugationMapsCommutants.lean":
109099  r'''import TGLExt.Commutant
109100  
109101  set_option autoImplicit false
109102  
109103  /-!
109104  # A CONJUGAÇÃO LEVA COMUTANTE EM COMUTANTE — e o bicomutante CAI
109105    [BANCADA — 26/08/2026 · marco M4 · **o passo que se julgava precisar de von Neumann**]
109106  
109107  ## O achado
109108  
109109  As ondas anteriores registraram, honestamente, que o último passo — dos geradores ao
109110  **bicomutante** — exigiria o teorema de von Neumann, que a mathlib não carrega. **Isso
109111  estava errado, e a favor da casa.** O passo é **puramente algébrico**.
109112  
109113  A razão: conjugar por `J` é **MULTIPLICATIVO** nos operadores. Parece contraintuitivo,
109114  porque `J` é antilinear — mas a antilinearidade age nos **escalares**, não na ordem do
109115  produto, e o `J² = 1` **cancela no meio**:
109116  
109117      (J T J)(J U J) = J T (J J) U J = J (T U) J.
109118  
109119  E uma bijeção multiplicativa involutiva **leva comutante em comutante**. Daí o
109120  bicomutante cai sozinho, usando só o que já estava provado nesta árvore.
109121  
109122  ## A cadeia (sem von Neumann)
109123  
109124      Φ(S″) = Φ(S′)′ = Φ(S)″        [conjugação comuta com o comutante, 2×]
109125      Φ(S) ⊆ S′                      [a dualidade da fronteira, v241]
109126      ⟹ Φ(S)″ ⊆ (S′)″ = S‴ = S′      [monotonia + `commutant_triple`, já na árvore]
109127      ⟹ **Φ(S″) ⊆ S′** — isto é, **J M J ⊆ M′**.
109128  
109129  ## O que se prova
109130  
109131  * ★★★ **`conj_commutant`** — `Φ(S′) = Φ(S)′` para Φ multiplicativa involutiva bijetora;
109132  * ★★ `bicommutant_mono` — monotonia do bicomutante;
109133  * ★★★ **`conj_bicommutant_in_commutant`** — **A CLÁUSULA**: se a conjugação leva os
109134    GERADORES no comutante, ela leva o **BICOMUTANTE INTEIRO** no comutante.
109135  
109136  ## ⚠ O QUE FALTA (dito)
109137  Isto é o teorema **abstrato**. Instanciá-lo pede exibir a conjugação por `towerJ` como
109138  **mapa multiplicativo involutivo dos operadores contínuos de `WH`** — a hipótese `Φ` do
109139  enunciado. É trabalho de construção, não de descoberta. β jamais entra; nada move o gate.
109140  -/
109141  
109142  namespace TGLExt
109143  
109144  variable {A : Type} [Ring A]
109145  
109146  /-- ★★★ **A CONJUGAÇÃO LEVA COMUTANTE EM COMUTANTE**. -/
109147  theorem conj_commutant (Φ : A → A) (hmul : ∀ x y, Φ (x * y) = Φ x * Φ y)
109148      (hinv : ∀ x, Φ (Φ x) = x) (S : Set A) :
109149      Φ '' (commutantSet S) = commutantSet (Φ '' S) := by
109150    apply Set.Subset.antisymm
109151    · rintro _ ⟨t, ht, rfl⟩ _ ⟨s, hs, rfl⟩
109152      rw [← hmul, ← hmul, ht s hs]
109153    · intro T hT
109154      refine ⟨Φ T, ?_, hinv T⟩
109155      intro s hs
109156      have h := hT (Φ s) ⟨s, hs, rfl⟩
109157      have h2 := congrArg Φ h
109158      rw [hmul, hmul, hinv] at h2
109159      exact h2
109160  
109161  /-- ★★ **MONOTONIA DO BICOMUTANTE**. -/
109162  theorem bicommutant_mono {S T : Set A} (h : S ⊆ T) :
109163      commutantSet (commutantSet S) ⊆ commutantSet (commutantSet T) :=
109164    commutant_antitone (commutant_antitone h)
109165  
109166  /-- ★★★ **A CLÁUSULA, SEM VON NEUMANN**: se a conjugação leva os GERADORES no
109167      comutante, então leva o BICOMUTANTE INTEIRO no comutante. -/
109168  theorem conj_bicommutant_in_commutant (Φ : A → A)
109169      (hmul : ∀ x y, Φ (x * y) = Φ x * Φ y) (hinv : ∀ x, Φ (Φ x) = x)
109170      (S : Set A) (hgen : Φ '' S ⊆ commutantSet S) :
109171      Φ '' (commutantSet (commutantSet S)) ⊆ commutantSet S := by
109172    have e1 : Φ '' (commutantSet (commutantSet S))
109173        = commutantSet (commutantSet (Φ '' S)) := by
109174      rw [conj_commutant Φ hmul hinv, conj_commutant Φ hmul hinv]
109175    rw [e1]
109176    calc commutantSet (commutantSet (Φ '' S))
109177        ⊆ commutantSet (commutantSet (commutantSet S)) := bicommutant_mono hgen
109178      _ = commutantSet S := commutant_triple S
109179  
109180  end TGLExt
109181  ''',
109182      "TGLExt/TheDensityIsTransport.lean":
109183  r'''import TGLExt.TheFoldIsNotADistance
109184  
109185  set_option autoImplicit false
109186  
109187  /-!
109188  # DENSIDADE É A GEOMETRIA MEDINDO A LUZ EM TRANSPORTE
109189    [BANCADA — 26/08/2026 · tipagem do operador: «densidade = transporte da luz»;
109190     «densidade é a geometria medindo a Luz em transporte = neutrino»]
109191  
109192  ## A tensão que a tipagem resolve
109193  
109194  O corpus do operador dizia o neutrino como «fuga do condensado», **sem modulação
109195  geométrica**. Isso parecia dizer que a geometria não o alcança. A tipagem nova desfaz a
109196  confusão, e a distinção é **estrutural, não retórica**:
109197  
109198      NÃO SER FIXADO pela geometria  ≠  NÃO SER MENSURÁVEL pela geometria.
109199  
109200  Ao contrário: **é medido precisamente porque está passando**. E isso é um teorema —
109201  o conjunto do que a forma **mede** contém estritamente o conjunto do que o espelho
109202  **fixa**.
109203  
109204  ## O que se prova
109205  
109206  * ★★★ **`measured_but_not_fixed`** — existe o que é **medido** (norma não-nula) e
109207    **não é fixado** pelo espelho: medir e fixar são coisas diferentes;
109208  * ★★★ `the_fixed_are_properly_contained` — os fixos estão **propriamente** contidos
109209    nos mensuráveis: há sempre mais medida do que permanência local;
109210  * ★★ `transport_leaves_a_trace` — se o transporte move, a diferença é **mensurável**:
109211    o rastro do transporte é o que a geometria lê.
109212  
109213  ## ESTATUTOS
109214  `[REAL]` os três acima — estrutura pura. `[ONTO]` a identificação da densidade com o
109215  neutrino é leitura do operador, registrada sob o nome dele; ela **integra** as
109216  formulações anteriores (luz sem colapso, fuga do condensado, banho/decoerência) como
109217  regimes do mesmo transporte, em vez de substituí-las. `[OPEN]` qual grandeza padrão
109218  realiza «densidade do transporte» — energia, corrente, ou tensor — é escolha a fazer,
109219  não resultado. β jamais entra; nada move o gate.
109220  -/
109221  
109222  namespace TGLExt
109223  
109224  /-- ★★★ **MEDIDO E NÃO FIXADO**: existe conteúdo com medida não-nula que o espelho
109225      NÃO fixa. Medir e fixar são coisas diferentes. -/
109226  theorem measured_but_not_fixed :
109227      ∃ x : ℝ, |x| ≠ 0 ∧ theFold x ≠ x := by
109228    refine ⟨1, ?_, ?_⟩
109229    · norm_num
109230    · unfold theFold
109231      norm_num
109232  
109233  /-- ★★★ **OS FIXOS ESTÃO PROPRIAMENTE CONTIDOS NOS MENSURÁVEIS**: há sempre mais
109234      medida do que permanência local. -/
109235  theorem the_fixed_are_properly_contained :
109236      {x : ℝ | theFold x = x} ⊂ {x : ℝ | |x| = |x|} := by
109237    constructor
109238    · intro x _
109239      exact rfl
109240    · intro h
109241      have h1 : (1 : ℝ) ∈ {x : ℝ | |x| = |x|} := rfl
109242      have h2 := h h1
109243      simp only [Set.mem_setOf_eq] at h2
109244      unfold theFold at h2
109245      norm_num at h2
109246  
109247  /-- ★★ **O TRANSPORTE DEIXA RASTRO**: se move, a diferença é mensurável — e é esse
109248      rastro que a geometria lê. -/
109249  theorem transport_leaves_a_trace (x y : ℝ) (h : x ≠ y) : |x - y| ≠ 0 := by
109250    intro hc
109251    exact h (sub_eq_zero.mp (abs_eq_zero.mp hc))
109252  
109253  end TGLExt
109254  ''',
109255      "TGLExt/TheWitnessLinearOnWH.lean":
109256  r'''import TGLExt.TheWitnessOnTheBoundary
109257  
109258  set_option autoImplicit false
109259  set_option linter.unusedSectionVars false
109260  set_option maxHeartbeats 1000000
109261  
109262  /-!
109263  # A TESTEMUNHA É ADITIVA E ANTILINEAR EM `WH` — o transporte das duas leis
109264    [BANCADA — 26/08/2026 · marco M4 · pré-requisito da instanciação]
109265  
109266  ## O passo
109267  
109268  A v242 mostrou que o bicomutante **cai sem von Neumann**, desde que a conjugação por
109269  `J` seja exibida como **mapa multiplicativo involutivo dos operadores contínuos**. Para
109270  construir esse mapa é preciso, antes, que `J` seja **aditiva e antilinear em `WH`** — e
109271  não apenas no pré-espaço, onde já estava provado.
109272  
109273  E elas **viajam por densidade**, pelo mesmo lema de sempre: os dois lados são
109274  contínuos, concordam no denso, logo são iguais. É a quinta vez que este lema paga.
109275  
109276  ## O que se prova
109277  
109278  * ★★★ **`towerJ_add`** — aditiva em `WH` inteiro;
109279  * ★★★ **`towerJ_conj_smul`** — **ANTIlinear** em `WH`: `J(c·z) = c̄·J(z)`;
109280  * ★★ `towerJ_zero` — zero em zero;
109281  * ★★ `towerJ_continuous` — contínua (o que permite compor e transportar).
109282  
109283  ## O QUE ISTO AUTORIZA
109284  Construir `T ↦ J∘T∘J` como aplicação **linear** (duas antilineares compõem em linear) e
109285  **contínua** dos operadores de `WH` — a hipótese `Φ` do teorema da v242. β jamais entra;
109286  nada move o gate.
109287  -/
109288  
109289  namespace TGLExt
109290  
109291  open UniformSpace
109292  
109293  variable {P : SiteProfile}
109294  
109295  theorem towerJ_continuous (P : SiteProfile) :
109296      Continuous (towerJ P) := Completion.continuous_map
109297  
109298  /-- ★★★ **ADITIVA EM `WH`** — por densidade. -/
109299  theorem towerJ_add (P : SiteProfile) (z w : TowerHilbert P) :
109300      towerJ P (z + w) = towerJ P z + towerJ P w := by
109301    have h1 : Continuous (fun p : TowerHilbert P × TowerHilbert P =>
109302        towerJ P (p.1 + p.2)) :=
109303      (towerJ_continuous P).comp continuous_add
109304    have h2 : Continuous (fun p : TowerHilbert P × TowerHilbert P =>
109305        towerJ P p.1 + towerJ P p.2) :=
109306      ((towerJ_continuous P).comp continuous_fst).add
109307        ((towerJ_continuous P).comp continuous_snd)
109308    refine Completion.induction_on₂ z w (isClosed_eq h1 h2) ?_
109309    intro a b
109310    rw [← Completion.coe_add, towerJ_coe, towerJ_coe, towerJ_coe,
109311        profileJpre_add, Completion.coe_add]
109312  
109313  /-- ★★★ **ANTILINEAR EM `WH`**: `J(c·z) = c̄·J(z)` — por densidade. -/
109314  theorem towerJ_conj_smul (P : SiteProfile) (c : ℂ) (z : TowerHilbert P) :
109315      towerJ P (c • z) = (starRingEnd ℂ) c • towerJ P z := by
109316    have h1 : Continuous (fun w : TowerHilbert P => towerJ P (c • w)) :=
109317      (towerJ_continuous P).comp (continuous_const_smul c)
109318    have h2 : Continuous (fun w : TowerHilbert P =>
109319        (starRingEnd ℂ) c • towerJ P w) :=
109320      (continuous_const_smul _).comp (towerJ_continuous P)
109321    refine Completion.induction_on z (isClosed_eq h1 h2) ?_
109322    intro a
109323    rw [← Completion.coe_smul, towerJ_coe, towerJ_coe, profileJpre_conj_smul,
109324        Completion.coe_smul]
109325  
109326  /-- ★★ **ZERO EM ZERO**. -/
109327  theorem towerJ_zero (P : SiteProfile) :
109328      towerJ P (0 : TowerHilbert P) = 0 := by
109329    rw [← Completion.coe_zero, towerJ_coe, profileJpre_zero, Completion.coe_zero]
109330  
109331  end TGLExt
109332  ''',
109333      "TGLExt/TheConjugationOfOperators.lean":
109334  r'''import TGLExt.TheWitnessLinearOnWH
109335  import TGLExt.TheConjugationMapsCommutants
109336  import TGLExt.TheBoundaryDuality
109337  import TGLExt.TheFactorObject
109338  
109339  set_option autoImplicit false
109340  set_option linter.unusedSectionVars false
109341  set_option maxHeartbeats 1000000
109342  
109343  /-!
109344  # A MONTAGEM — a conjugação como mapa dos operadores, e a cláusula instanciada
109345    [BANCADA — 26/08/2026 · marco M4 · o último elo construtivo]
109346  
109347  ## O passo
109348  
109349  A v242 provou o teorema abstrato: **bijeção multiplicativa involutiva leva comutante em
109350  comutante**, e daí **geradores no comutante ⟹ bicomutante inteiro no comutante**. A
109351  v243 provou o que faltava para exibir a hipótese: a testemunha é **aditiva, antilinear
109352  e contínua** em `WH`.
109353  
109354  Esta pedra **monta**: define `Φ(T) = J∘T∘J` como **operador contínuo** de `WH` —
109355  **linear**, porque duas antilineares compõem em linear — e prova que Φ é
109356  **multiplicativa** e **involutiva**. Com isso, o teorema da v242 se **instancia**.
109357  
109358  ## O que se prova
109359  
109360  * ★★★ **`conjByJ`** — `Φ(T) = J∘T∘J` **existe como operador contínuo** de `WH`;
109361  * ★★★ **`conjByJ_mul`** — **multiplicativa**: `Φ(T·U) = Φ(T)·Φ(U)` (o `J²=1` cancela);
109362  * ★★★ **`conjByJ_involutive`** — **involutiva**: `Φ(Φ(T)) = T`;
109363  * ★★★ **`conjByJ_commutant`** — logo **leva comutante em comutante** (instância da v242);
109364  * ★★★ **`conjByJ_bicommutant_in_commutant`** — **A CLÁUSULA, INSTANCIADA**: se Φ leva
109365    os geradores no comutante, leva o **BICOMUTANTE INTEIRO** no comutante.
109366  
109367  ## O QUE FALTA
109368  Ligar a hipótese `Φ(geradores) ⊆ comutante` ao que a v241 provou pontualmente
109369  (`J·π(a)·J = ρ(J a)`) — isto é, mostrar que `Φ(towerPi a) = rTowerPi (J a)` **como
109370  operadores** e que a imagem direita está no comutante da imagem esquerda. β jamais
109371  entra; nada move o gate.
109372  -/
109373  
109374  namespace TGLExt
109375  
109376  variable {P : SiteProfile}
109377  
109378  /-- ★★★ **A CONJUGAÇÃO COMO OPERADOR CONTÍNUO**: `Φ(T) = J∘T∘J`, linear porque duas
109379      antilineares compõem em linear. -/
109380  noncomputable def conjByJ (P : SiteProfile)
109381      (T : TowerHilbert P →L[ℂ] TowerHilbert P) :
109382      TowerHilbert P →L[ℂ] TowerHilbert P where
109383    toFun := fun z => towerJ P (T (towerJ P z))
109384    map_add' := by
109385      intro z w
109386      rw [towerJ_add, map_add, towerJ_add]
109387    map_smul' := by
109388      intro c z
109389      rw [towerJ_conj_smul, map_smul, towerJ_conj_smul]
109390      simp
109391    cont := by
````
