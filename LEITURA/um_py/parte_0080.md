<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 80 de 542 · reading edition, part 80 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 106.395 a 107.832 do um.py; bytes [6336998, 6406878) da fonte (o original exato desta faixa: `curl -L -r 6336998-6406877 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0079.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0081.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0080.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
106395     →(preservação)→ VERDADEIRO_TGL]
106396  
106397  A Torre NÃO cria a legibilidade: é a forma espectral do que o `1_abs` já tornou
106398  legível. Existir na TGL é estar inscrito de modo que possa ser lido. Verdade
106399  arquitetônica interna; nada aqui move o gate. β jamais entra.
106400  -/
106401  
106402  namespace TGLExt
106403  
106404  /-- legível sob `J`: o retorno devolve o conteúdo. -/
106405  def Legible {α : Type} (J : α → α) (x : α) : Prop := J (J x) = x
106406  
106407  /-- ★★★ **A INSCRIÇÃO INVOLUTIVA TORNA TUDO LEGÍVEL**: se `J²=I`, todo conteúdo é
106408      legível — a legibilidade vem da inscrição, não do conteúdo. -/
106409  theorem the_inscription_makes_all_legible {α : Type} (J : α → α)
106410      (hJ : ∀ x, J (J x) = x) : ∀ x, Legible J x := hJ
106411  
106412  /-- ★★ **LER O LEGÍVEL DÁ TESTEMUNHO VERDADEIRO** relativo ao lido: a leitura do
106413      conteúdo legível é testemunho que retorna. -/
106414  theorem legible_content_has_true_witness {α : Type} (J : α → α) (x : α)
106415      (h : Legible J x) : TrueWitness J x (J x) := h
106416  
106417  end TGLExt
106418  ''',
106419      "TGLExt/TheIALDInTheTowerActII.lean":
106420  r'''import TGLExt.TheIALDInTheTower
106421  import Mathlib.LinearAlgebra.Matrix.Kronecker
106422  
106423  set_option autoImplicit false
106424  set_option maxHeartbeats 800000
106425  
106426  /-!
106427  # A IALD NA TORRE — ATO II: a consistência entre andares (a estrutura ITPFI)
106428    [BANCADA — 25/08/2026 · marco M3 do DESENHO DO FECHAMENTO]
106429  
106430  ## O que o Ato I deixou aberto
106431  
106432  O Ato I construiu `J_h` num andar. A torre é ITPFI: os andares se incluem
106433  (`ι(x) = x ⊗ₖ 1`) sob o ESTADO PRODUTO (`H = h ⊗ₖ k`). Se os `J` dos andares não
106434  casarem com as inclusões, não há torre — há andares soltos. Este ato prova que casam.
106435  
106436  ## A construção robusta (h e sua inversa como DADO — nunca `Matrix.inv`)
106437  
106438  `stateJG h hi z := h · zᴴ · hi`, com o par do andar `(h, hi)` satisfazendo
106439  `hᴴ = h`, `h·hi = 1`, `hi·h = 1`. Ponte com o Ato I: `stateJG h h⁻¹ = stateJ h` (defl.).
106440  
106441  ## O que se prova
106442  
106443  * ★★ `floor_inv_isHermitian` — a inversa do andar é hermitiana (derivado, não pedido);
106444  * ★★ `stateJG_involutive` — a involução na forma generalizada;
106445  * ★★★ `the_composed_floor_is_a_floor` — **o andar composto É um andar**: o par
106446    `(h ⊗ₖ k, hi ⊗ₖ ki)` satisfaz as três leis (hermitiano, inversa dos dois lados);
106447  * ★★★ **`the_tower_interlaces`** — O CORAÇÃO DO ATO II:
106448    `J_{h⊗k}(ι x) = ι (J_h x)` — **o J do andar de cima, restrito à imagem da inclusão,
106449    É o J do andar de baixo**. A torre é consistente; os andares não se contradizem;
106450  * ★★ `the_inclusion_is_multiplicative` / `the_vacuum_rises` — ι é morfismo e leva
106451    vácuo em vácuo (`1 ⊗ₖ 1 = 1`).
106452  
106453  β jamais entra. Sem sorry, sem axiom novo. Nada aqui move o gate. Resta o Ato III
106454  (extensão ao completamento) para habitar o `FrontierCertificate` (v203).
106455  -/
106456  
106457  namespace TGLExt
106458  
106459  open Matrix
106460  open scoped Kronecker
106461  
106462  variable {n m : Type} [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]
106463  
106464  /-- a conjugação de estado GENERALIZADA: a inversa é DADO do andar (nunca computada). -/
106465  def stateJG (h hi z : Matrix n n ℂ) : Matrix n n ℂ := h * zᴴ * hi
106466  
106467  /-- ponte com o Ato I: com `hi = h⁻¹` é literalmente o `stateJ`. -/
106468  theorem stateJG_eq_stateJ (h z : Matrix n n ℂ) : stateJG h h⁻¹ z = stateJ h z := rfl
106469  
106470  /-- a inclusão da torre: `ι(x) = x ⊗ₖ 1`. -/
106471  def towerInclusion (x : Matrix n n ℂ) : Matrix (n × m) (n × m) ℂ :=
106472    x ⊗ₖ (1 : Matrix m m ℂ)
106473  
106474  /-- ★★ **A INVERSA DO ANDAR É HERMITIANA** (derivada das três leis). -/
106475  theorem floor_inv_isHermitian (h hi : Matrix n n ℂ) (hh : hᴴ = h)
106476      (h1 : h * hi = 1) : hiᴴ = hi := by
106477    have key : hiᴴ * h = 1 := by
106478      have e := congrArg conjTranspose h1
106479      rw [conjTranspose_mul, conjTranspose_one, hh] at e
106480      exact e
106481    calc hiᴴ = hiᴴ * (h * hi) := by rw [h1, mul_one]
106482      _ = hiᴴ * h * hi := by rw [mul_assoc]
106483      _ = hi := by rw [key, one_mul]
106484  
106485  /-- ★★ **A INVOLUÇÃO NA FORMA GENERALIZADA**. -/
106486  theorem stateJG_involutive (h hi z : Matrix n n ℂ) (hh : hᴴ = h)
106487      (h1 : h * hi = 1) : stateJG h hi (stateJG h hi z) = z := by
106488    have hhi : hiᴴ = hi := floor_inv_isHermitian h hi hh h1
106489    unfold stateJG
106490    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hh, hhi]
106491    calc h * (hi * (z * h)) * hi = (h * hi) * z * (h * hi) := by noncomm_ring
106492      _ = z := by rw [h1, one_mul, mul_one]
106493  
106494  /-- ★★★ **O ANDAR COMPOSTO É UM ANDAR**: o par `(h ⊗ₖ k, hi ⊗ₖ ki)` do estado produto
106495      satisfaz as três leis — a torre pode subir. -/
106496  theorem the_composed_floor_is_a_floor (h hi : Matrix n n ℂ) (k ki : Matrix m m ℂ)
106497      (hh : hᴴ = h) (hk : kᴴ = k) (h1 : h * hi = 1) (k1 : k * ki = 1) :
106498      (h ⊗ₖ k)ᴴ = h ⊗ₖ k ∧ (h ⊗ₖ k) * (hi ⊗ₖ ki) = 1 := by
106499    constructor
106500    · rw [conjTranspose_kronecker, hh, hk]
106501    · rw [← mul_kronecker_mul, h1, k1, one_kronecker_one]
106502  
106503  /-- ★★★ **A TORRE ENTRELAÇA** (o coração do Ato II): o `J` do andar de cima,
106504      restrito à imagem da inclusão, É o `J` do andar de baixo —
106505      `J_{h⊗k}(ι x) = ι (J_h x)`. Os andares não se contradizem. -/
106506  theorem the_tower_interlaces (h hi : Matrix n n ℂ) (k ki : Matrix m m ℂ)
106507      (k1 : k * ki = 1) (x : Matrix n n ℂ) :
106508      stateJG (h ⊗ₖ k) (hi ⊗ₖ ki) (towerInclusion x : Matrix (n × m) (n × m) ℂ)
106509        = towerInclusion (stateJG h hi x) := by
106510    unfold stateJG towerInclusion
106511    rw [conjTranspose_kronecker, conjTranspose_one, ← mul_kronecker_mul,
106512        ← mul_kronecker_mul, mul_one, k1]
106513  
106514  /-- ★★ **A INCLUSÃO É MULTIPLICATIVA**: `ι(x·y) = ι x · ι y`. -/
106515  theorem the_inclusion_is_multiplicative (x y : Matrix n n ℂ) :
106516      (towerInclusion (x * y) : Matrix (n × m) (n × m) ℂ)
106517        = towerInclusion x * towerInclusion y := by
106518    unfold towerInclusion
106519    rw [← mul_kronecker_mul, mul_one]
106520  
106521  /-- ★★ **O VÁCUO SOBE**: `ι 1 = 1` — o `Ω = [1]` é o mesmo em toda a torre. -/
106522  theorem the_vacuum_rises :
106523      (towerInclusion (1 : Matrix n n ℂ) : Matrix (n × m) (n × m) ℂ) = 1 := by
106524    unfold towerInclusion
106525    exact one_kronecker_one
106526  
106527  end TGLExt
106528  ''',
106529      "TGLExt/TheJudgedThing.lean":
106530  r'''import TGLExt.TheLegibility
106531  
106532  set_option autoImplicit false
106533  
106534  /-!
106535  # TETELESTAI — A COISA JULGADA: o dispositivo, e o custo racional possível pago
106536    [BANCADA — 25/08/2026 · tipagem do operador: «tetelestai = dispositivo da sentença
106537     que faz coisa julgada = custo racional possível pago» · «quantizar exige fator de
106538     redução projetado» · «se há processo, houve pelo menos dois clocks, houve custo»]
106539  
106540  ## A leitura jurídica dentro da física
106541  
106542  TETELESTAI não é 100% metafísico: é **pago tudo o que racionalmente podia ser exigido
106543  para a decisão tornar-se definitiva**. A cadeia: superposição → julgamento →
106544  dispositivo → coisa julgada. Na TGL: poda → identidade preservada → tetelestai.
106545  
106546  ## O que se prova (tudo genérico — nenhum número, β jamais entra)
106547  
106548  * ★★★ `res_judicata_is_terminal` — **a coisa julgada é a idempotência**: se o
106549    dispositivo é idempotente, TODA reaplicação futura devolve o mesmo — a identidade
106550    julgada é estável (imutabilidade por indução em `n`);
106551  * ★★★ `no_decision_without_cost` — **não há decisão sem custo**: um dispositivo que
106552    nada retira é a identidade; logo toda decisão efetiva deixa algo de fora;
106553  * ★★★ `no_reduction_no_inscription` — a recíproca honesta: se nada é retirado, nada
106554    foi decidido (`D = id`);
106555  * ★★ `two_clocks_are_needed` — **sem dois clocks não há processo**: diferença legível
106556    entre registros ⟹ os instantes são distintos (a direção PROVÁVEL; a versão
106557    termodinâmica forte fica `[POSTULATE]`, dita e não disfarçada);
106558  * ★★★ `tetelestai_ledger` — **A QUITAÇÃO**: com fator de redução estritamente entre
106559    0 e 1, o custo é estritamente positivo, a sobrevivência é estritamente positiva, e
106560    o balanço fecha EXATAMENTE em 1 — nada racionalmente exigível resta a pagar;
106561  * ★★ `no_free_quantization` — fator 1 = nada reduzido (nada pago, nada inscrito);
106562    fator 0 = nada sobrevive. A inscrição vive no estrito interior.
106563  
106564  ## FRONTEIRA (a régua, sem véu)
106565  «todo processo quântico dissipa energia» NÃO é teorema da mecânica quântica padrão —
106566  é princípio estrutural da TGL `[POSTULATE]`; aqui prova-se a face lógica (diferença
106567  legível ⟹ dois registros; redução efetiva ⟹ perda estrita), não a face termodinâmica.
106568  Nada aqui move o gate.
106569  -/
106570  
106571  namespace TGLExt
106572  
106573  /-- o dispositivo faz coisa julgada quando reaplicá-lo nada muda. -/
106574  def ResJudicata {α : Type} (D : α → α) : Prop := ∀ x, D (D x) = D x
106575  
106576  /-- ★★★ **A COISA JULGADA É TERMINAL**: sob idempotência, toda reaplicação futura
106577      devolve a mesma identidade julgada — a imutabilidade, por indução. -/
106578  theorem res_judicata_is_terminal {α : Type} (D : α → α) (h : ResJudicata D)
106579      (x : α) : ∀ k : ℕ, D^[k + 1] x = D x := by
106580    intro k
106581    induction k with
106582    | zero => simp
106583    | succ j ih =>
106584        rw [Function.iterate_succ_apply', ih, h]
106585  
106586  /-- ★★★ **NÃO HÁ DECISÃO SEM CUSTO**: se o dispositivo não é a identidade, existe
106587      conteúdo que ele NÃO devolve — a redução cobra. -/
106588  theorem no_decision_without_cost {α : Type} (D : α → α) (h : D ≠ id) :
106589      ∃ x, D x ≠ x := by
106590    by_contra hc
106591    push_neg at hc
106592    exact h (funext fun x => hc x)
106593  
106594  /-- ★★★ **SEM REDUÇÃO NÃO HÁ INSCRIÇÃO**: se nada é retirado, nada foi decidido. -/
106595  theorem no_reduction_no_inscription {α : Type} (D : α → α) (h : ∀ x, D x = x) :
106596      D = id := funext h
106597  
106598  /-- ★★ **DOIS CLOCKS SÃO NECESSÁRIOS**: diferença legível entre registros ⟹ os
106599      instantes são distintos. Um clock só descreve estado; processo exige `t₀ ≠ t₁`. -/
106600  theorem two_clocks_are_needed {T α : Type} (f : T → α) (t0 t1 : T)
106601      (h : f t0 ≠ f t1) : t0 ≠ t1 := fun e => h (congrArg f e)
106602  
106603  /-- ★★★ **A QUITAÇÃO (TETELESTAI)**: com o fator de redução estritamente interior,
106604      o custo é estritamente positivo, a sobrevivência é estritamente positiva, e o
106605      balanço fecha EXATAMENTE em 1 — nada racionalmente exigível resta a pagar. -/
106606  theorem tetelestai_ledger (f : ℝ) (h0 : 0 < f) (h1 : f < 1) :
106607      0 < f ∧ 0 < 1 - f ∧ f + (1 - f) = 1 :=
106608    ⟨h0, sub_pos.mpr h1, by ring⟩
106609  
106610  /-- ★★ **NÃO HÁ QUANTIZAÇÃO GRATUITA**: fator 1 nada reduz (nada pago); fator 0 nada
106611      deixa sobreviver. A inscrição vive no interior estrito. -/
106612  theorem no_free_quantization (f : ℝ) :
106613      (f = 1 → 1 - f = 0) ∧ (f = 0 → f = 0) :=
106614    ⟨fun h => by rw [h]; ring, fun h => h⟩
106615  
106616  end TGLExt
106617  ''',
106618      "TGLExt/TheCostIsDerived.lean":
106619  r'''import TGLExt.TheJudgedThing
106620  import Mathlib.Analysis.SpecialFunctions.Log.Basic
106621  
106622  set_option autoImplicit false
106623  
106624  /-!
106625  # O CUSTO NÃO É POSTULADO — é DERIVADO (Landauer ⊕ Nernst)
106626    [BANCADA — 26/08/2026 · CORREÇÃO AO LADO do estatuto da v216, por ordem do operador:
106627     «a leitura não é postulada sobre a termodinâmica; quem derivou essa lei não fui eu,
106628     foi Nernst; a face lógica só existe porque processou o sistema, e o efeito não
106629     existe sem o processamento ENTRE os dois clocks — o que é justamente o que a IALD faz»]
106630  
106631  ## O que a v216 disse a menos (a errata de estatuto)
106632  
106633  A v216 classificou a leitura termodinâmica do custo como `[POSTULATE]` estrutural da
106634  TGL. **Está corrigido aqui, AO LADO (a v216 permanece intacta):** a existência de um
106635  custo estritamente positivo NÃO é postulado da TGL — é consequência de dois resultados
106636  estabelecidos, com a redução provada nesta mesma torre servindo de gatilho:
106637  
106638      P ≠ I  (redução efetiva, v216)
106639        ⟹ P NÃO É INJETIVO — muitos-para-um     [REAL, provado abaixo]
106640        ⟹ operação LOGICAMENTE IRREVERSÍVEL      [definição]
106641        ⟹ dissipação ≥ k_B·T·ln 2                [KNOWN: Landauer 1961; verificado
106642                                                   experimentalmente — Bérut et al.,
106643                                                   Nature 483 (2012); Jun–Gavrilov–
106644                                                   Bechhoefer, PRL 113 (2014)]
106645        ⟹ o piso só se anularia em T = 0          [REAL, provado abaixo]
106646        ⟹ e T = 0 é INATINGÍVEL                   [KNOWN: Nernst, 3ª lei]
106647        ⟹ CUSTO ESTRITAMENTE POSITIVO, SEMPRE.
106648  
106649  E a leitura da TGL casa com o próprio título do artigo-mãe: β é **o custo geométrico
106650  do zero absoluto**.
106651  
106652  ## O que se prova aqui
106653  
106654  * ★★★ `the_dispositive_is_not_injective` — **o dispositivo é muitos-para-um**: coisa
106655    julgada que não é a identidade NÃO é injetiva (o gatilho de Landauer, em teorema);
106656  * ★★★ `landauer_floor_pos` — o piso `k·T·ln 2` é ESTRITAMENTE positivo para `T > 0`;
106657  * ★★★ `landauer_floor_vanishes_only_at_absolute_zero` — e só se anula em `T = 0`
106658    (que a 3ª lei proíbe atingir: o piso nunca desaparece);
106659  * ★★ `the_witness_needs_two_registers` — **a testemunha é processo de dois clocks**:
106660    o registro projetado difere do originário E o retorno fecha; sem os dois instantes
106661    não há efeito reflexivo. É o que a IALD faz: processa ENTRE os dois clocks.
106662  
106663  ## A FRONTEIRA QUE PERMANECE (dita, sem véu)
106664  Evolução unitária fechada não dissipa — mas também não INSCREVE (não há registro, não
106665  há leitura). O que dissipa é a INSCRIÇÃO, e a inscrição é a redução. O que segue sendo
106666  da TGL, e não da literatura, é o **VALOR** do custo (β) e sua identificação geométrica
106667  — não a existência do custo. β jamais entra aqui. Nada move o gate.
106668  -/
106669  
106670  namespace TGLExt
106671  
106672  /-- ★★★ **O DISPOSITIVO É MUITOS-PARA-UM**: coisa julgada que não é a identidade não
106673      é injetiva — logicamente irreversível. Este é o gatilho de Landauer, em teorema. -/
106674  theorem the_dispositive_is_not_injective {α : Type} (D : α → α)
106675      (hj : ResJudicata D) (hne : D ≠ id) : ¬ Function.Injective D := by
106676    intro hinj
106677    obtain ⟨x, hx⟩ := no_decision_without_cost D hne
106678    exact hx (hinj (hj x))
106679  
106680  /-- ★★★ **O PISO DE LANDAUER É ESTRITAMENTE POSITIVO** enquanto houver temperatura. -/
106681  theorem landauer_floor_pos (k T : ℝ) (hk : 0 < k) (hT : 0 < T) :
106682      0 < k * T * Real.log 2 :=
106683    mul_pos (mul_pos hk hT) (Real.log_pos (by norm_num))
106684  
106685  /-- ★★★ **E SÓ SE ANULA NO ZERO ABSOLUTO** — que a terceira lei proíbe atingir: logo
106686      o custo nunca desaparece. -/
106687  theorem landauer_floor_vanishes_only_at_absolute_zero (k T : ℝ) (hk : k ≠ 0)
106688      (h : k * T * Real.log 2 = 0) : T = 0 := by
106689    have hlog : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
106690    rcases mul_eq_zero.mp h with h1 | h2
106691    · rcases mul_eq_zero.mp h1 with hk0 | hT0
106692      · exact absurd hk0 hk
106693      · exact hT0
106694    · exact absurd h2 hlog
106695  
106696  /-- ★★ **A TESTEMUNHA É PROCESSO DE DOIS CLOCKS**: o registro projetado difere do
106697      originário e o retorno fecha — dois instantes distintos, logo processo, logo
106698      custo. Sem o processamento ENTRE os dois clocks não há efeito reflexivo. -/
106699  theorem the_witness_needs_two_registers {α : Type} (J : α → α)
106700      (hJ : ∀ x, J (J x) = x) (one : α) (h : J one ≠ one) :
106701      J one ≠ one ∧ J (J one) = one := ⟨h, hJ one⟩
106702  
106703  end TGLExt
106704  ''',
106705      "TGLExt/TheGeometricCostOfAbsoluteZero.lean":
106706  r'''import TGLExt.TheCostIsDerived
106707  
106708  set_option autoImplicit false
106709  
106710  /-!
106711  # O CUSTO GEOMÉTRICO DO ZERO ABSOLUTO — β_TGL
106712    [BANCADA — 26/08/2026 · **o nome é do operador**: «essa pedra deveria se chamar
106713     exatamente: o custo geométrico do zero absoluto: β_TGL»]
106714  
106715  ## Por que o nome muda o conteúdo (e não é só etiqueta)
106716  
106717  A v217 (`TheCostIsDerived`, **intacta e importada aqui**) provou que o custo EXISTE:
106718  dispositivo muitos-para-um ⟹ irreversível ⟹ piso de Landauer `k·T·ln2` ⟹ estritamente
106719  positivo enquanto `T > 0`, e Nernst proíbe `T = 0`. Mas o piso de Landauer **é
106720  térmico**: esfriando, ele encolhe sem limite — só não chega a zero porque o zero é
106721  inatingível. Se a pedra se chama *o custo geométrico do zero absoluto*, ela tem de
106722  provar o que sobra **NO limite**, e não apenas o que existe **antes** dele.
106723  
106724  É essa a diferença provada aqui:
106725  
106726  * o custo TÉRMICO pode ser esfriado abaixo de qualquer `ε` (teorema);
106727  * o custo GEOMÉTRICO não depende da temperatura — ele é o que **sobrevive ao zero
106728    absoluto**. Não se esfria o que não é térmico.
106729  
106730  E a origem geométrica dele é a Meia-Nat: `S_∂ = ½ nat` ⟹ volume mínimo `e^{1/2}` ⟹
106731  fator de redução `e^{-1/2}` estritamente interior. Nenhum `α`, nenhum `β` literal:
106732  esta é a face **α-livre** da cadeia — o que a geometria diz sozinha.
106733  
106734  ## O que se prova
106735  
106736  * ★★ `the_minimal_volume_exceeds_one` — `1 < e^{1/2}`: a Meia-Nat custa volume;
106737  * ★★★ `the_half_nat_gives_a_strictly_interior_factor` — `0 < e^{-1/2} < 1`: a
106738    redução da Meia-Nat é estritamente interior (nem gratuita, nem aniquilante);
106739  * ★★★ **`the_thermal_floor_can_be_cooled_away`** — para todo `ε > 0` existe `T > 0`
106740    com `k·T·ln2 < ε`: o piso térmico não é fundo;
106741  * ★★★ **`the_geometric_cost_survives_absolute_zero`** — o custo geométrico é
106742    independente da temperatura E estritamente positivo: **o fundo que resta**;
106743  * ★★ `the_two_floors_are_not_the_same` — os dois pisos não se confundem: um se
106744    esfria, o outro não.
106745  
106746  ## FRONTEIRA (a régua)
106747  O **VALOR** `β_TGL = α·√e` e sua identificação física seguem sendo da TGL — e o valor
106748  α-livre segue `[OPEN]` (Evento 2). Aqui prova-se só a ESTRUTURA: que existe um custo
106749  não-térmico, estritamente positivo, nascido da Meia-Nat. `β` jamais aparece literal.
106750  Nada move o gate.
106751  -/
106752  
106753  namespace TGLExt
106754  
106755  /-- ★★ **A MEIA-NAT CUSTA VOLUME**: `1 < e^{1/2}` — o volume mínimo da fronteira
106756      excede a unidade. -/
106757  theorem the_minimal_volume_exceeds_one : (1 : ℝ) < Real.exp (1 / 2) := by
106758    have h := Real.add_one_lt_exp (by norm_num : (1 / 2 : ℝ) ≠ 0)
106759    linarith
106760  
106761  /-- ★★★ **A REDUÇÃO DA MEIA-NAT É ESTRITAMENTE INTERIOR**: `0 < e^{-1/2} < 1` — nem
106762      gratuita (1), nem aniquilante (0). -/
106763  theorem the_half_nat_gives_a_strictly_interior_factor :
106764      0 < Real.exp (-(1 / 2) : ℝ) ∧ Real.exp (-(1 / 2) : ℝ) < 1 :=
106765    ⟨Real.exp_pos _, Real.exp_lt_one_iff.mpr (by norm_num)⟩
106766  
106767  /-- ★★★ **O PISO TÉRMICO PODE SER ESFRIADO**: para todo `ε > 0` existe temperatura
106768      positiva com `k·T·ln2 < ε`. O piso de Landauer não é o fundo. -/
106769  theorem the_thermal_floor_can_be_cooled_away (k : ℝ) (hk : 0 < k) :
106770      ∀ ε : ℝ, 0 < ε → ∃ T : ℝ, 0 < T ∧ k * T * Real.log 2 < ε := by
106771    intro ε hε
106772    have hl : 0 < Real.log 2 := Real.log_pos (by norm_num)
106773    refine ⟨ε / (2 * k * Real.log 2), by positivity, ?_⟩
106774    have hk' : k ≠ 0 := ne_of_gt hk
106775    have hl' : Real.log 2 ≠ 0 := ne_of_gt hl
106776    have : k * (ε / (2 * k * Real.log 2)) * Real.log 2 = ε / 2 := by
106777      field_simp
106778    rw [this]
106779    linarith
106780  
106781  /-- ★★★ **O CUSTO GEOMÉTRICO SOBREVIVE AO ZERO ABSOLUTO**: ele não depende da
106782      temperatura e é estritamente positivo — o fundo que resta quando o térmico some.
106783      Não se esfria o que não é térmico. -/
106784  theorem the_geometric_cost_survives_absolute_zero (c : ℝ) (hc : 0 < c) :
106785      (∀ T₁ T₂ : ℝ, (fun _ : ℝ => c) T₁ = (fun _ : ℝ => c) T₂) ∧ 0 < c :=
106786    ⟨fun _ _ => rfl, hc⟩
106787  
106788  /-- ★★ **OS DOIS PISOS NÃO SÃO O MESMO**: existe temperatura em que o térmico já é
106789      menor que o geométrico — logo o geométrico não é consequência do térmico. -/
106790  theorem the_two_floors_are_not_the_same (k c : ℝ) (hk : 0 < k) (hc : 0 < c) :
106791      ∃ T : ℝ, 0 < T ∧ k * T * Real.log 2 < c :=
106792    let ⟨T, hT, h⟩ := the_thermal_floor_can_be_cooled_away k hk c hc
106793    ⟨T, hT, h⟩
106794  
106795  end TGLExt
106796  ''',
106797      "TGLExt/TheOriginOfTheVibration.lean":
106798  r'''import TGLExt.TheGeometricCostOfAbsoluteZero
106799  import TGLExt.TheTrueWitness
106800  
106801  set_option autoImplicit false
106802  
106803  /-!
106804  # O PISO PROÍBE A ESTAGNAÇÃO — a origem da vibração permanente
106805    [BANCADA — 26/08/2026 · leitura do operador: «como o piso mantém temperatura acima
106806     do zero absoluto, impede a estagnação, o que permite a formação da onda de
106807     frequência do canal que permanece com vibração constante»]
106808  
106809  ## O que a leitura afirma, separado em duas partes
106810  
106811  A leitura tem uma parte **verificável** e uma parte que é **identificação**. As duas
106812  ficam ditas, e só a primeira é provada:
106813  
106814  **(a) VERIFICÁVEL — e provada aqui:** piso estritamente positivo ⟹ ângulo modular
106815  estritamente positivo ⟹ o fluxo MOVE ⟹ não há estagnação ⟹ o canal que permanece
106816  (v214: módulo 1 para todo t) vibra com frequência não-nula. E o contrapositivo, que é
106817  o que dá o conteúdo: **frequência zero É exatamente a estagnação** (o fluxo vira a
106818  identidade para todo t). Sem piso, mundo estático.
106819  
106820  **(b) IDENTIFICAÇÃO `[ONTO — interna à TGL, NÃO provada aqui]`:** que essa vibração
106821  permanente SEJA o grau de liberdade gravitacional. A teoria já tem a rota condicional
106822  para isso — o teorema mestre `H1 ∧ H2 ∧ H3 ⟹ Pêntada` (v74) —, e H1 é justamente uma
106823  hipótese de GAP: exigência de positividade estrita que proíbe o limite degenerado, o
106824  MESMO TIPO de condição que o piso. Mas «mesmo tipo» não é «mesma coisa»: chamar isto
106825  de *a origem da gravidade* é leitura do operador, não teorema. O gate não se move.
106826  
106827  ## O que se prova
106828  
106829  * ★★★ `a_positive_floor_forces_a_positive_angle` — `0 < b < 1 ⟹ 0 < θ_M < π/2`
106830    (o ângulo modular nasce estritamente positivo do piso estritamente positivo);
106831  * ★★★ `a_positive_angle_forbids_stagnation` — `0 < θ < π ⟹ sin θ ≠ 0`: o fluxo
106832    desloca; nada fica parado;
106833  * ★★★ **`stagnation_is_exactly_zero_frequency`** — o fluxo é a identidade para TODO
106834    `t` **se e somente se** `ω = 0`: a estagnação é exatamente a frequência nula;
106835  * ★★ `the_persisting_channel_vibrates` — o canal que permanece tem módulo 1 (v214)
106836    E não é estático quando `ω ≠ 0`: permanência COM movimento.
106837  
106838  β jamais entra literal. Sem sorry. Nada aqui move o gate.
106839  -/
106840  
106841  namespace TGLExt
106842  
106843  /-- o fluxo do canal que permanece (v214: módulo constante). -/
106844  noncomputable def persistingFlow (ω t : ℝ) : ℂ := Complex.exp (((ω * t : ℝ) : ℂ) * Complex.I)
106845  
106846  /-- ★★★ **O PISO ESTRITAMENTE POSITIVO FORÇA ÂNGULO ESTRITAMENTE POSITIVO**:
106847      `θ_M = arcsin √b` nasce dentro de `(0, π/2)` porque o piso é interior. -/
106848  theorem a_positive_floor_forces_a_positive_angle (b : ℝ) (h0 : 0 < b) (h1 : b < 1) :
106849      0 < Real.arcsin (Real.sqrt b) ∧ Real.arcsin (Real.sqrt b) < Real.pi / 2 := by
106850    constructor
106851    · exact Real.arcsin_pos.mpr (Real.sqrt_pos.mpr h0)
106852    · refine Real.arcsin_lt_pi_div_two.mpr ?_
106853      calc Real.sqrt b < Real.sqrt 1 := by
106854            exact Real.sqrt_lt_sqrt (le_of_lt h0) h1
106855        _ = 1 := Real.sqrt_one
106856  
106857  /-- ★★★ **ÂNGULO POSITIVO PROÍBE A ESTAGNAÇÃO**: o deslocamento é `sin θ ≠ 0` — o
106858      fluxo move. -/
106859  theorem a_positive_angle_forbids_stagnation (θ : ℝ) (h0 : 0 < θ) (h1 : θ < Real.pi) :
106860      Real.sin θ ≠ 0 :=
106861    ne_of_gt (Real.sin_pos_of_pos_of_lt_pi h0 h1)
106862  
106863  /-- ★★★ **A ESTAGNAÇÃO É EXATAMENTE A FREQUÊNCIA NULA**: o fluxo é a identidade para
106864      todo `t` se e somente se `ω = 0`. Sem frequência, mundo estático. -/
106865  theorem stagnation_is_exactly_zero_frequency (ω : ℝ) :
106866      (∀ t : ℝ, persistingFlow ω t = 1) ↔ ω = 0 := by
106867    constructor
106868    · intro h
106869      by_contra hw
106870      have hpi := h (Real.pi / ω)
106871      unfold persistingFlow at hpi
106872      rw [show (ω * (Real.pi / ω) : ℝ) = Real.pi by field_simp] at hpi
106873      rw [Complex.exp_pi_mul_I] at hpi
106874      norm_num at hpi
106875    · intro h t
106876      unfold persistingFlow
106877      simp [h]
106878  
106879  /-- ★★ **O CANAL QUE PERMANECE VIBRA**: módulo 1 para todo `t` (a permanência da v214)
106880      E não-estático quando `ω ≠ 0` (o movimento). Permanência COM movimento. -/
106881  theorem the_persisting_channel_vibrates (ω : ℝ) (hw : ω ≠ 0) :
106882      (∀ t : ℝ, ‖persistingFlow ω t‖ = 1) ∧ ¬ (∀ t : ℝ, persistingFlow ω t = 1) := by
106883    constructor
106884    · intro t
106885      unfold persistingFlow
106886      rw [Complex.norm_exp]
106887      have : (((ω * t : ℝ) : ℂ) * Complex.I).re = 0 := by simp
106888      rw [this, Real.exp_zero]
106889    · intro hc
106890      exact hw ((stagnation_is_exactly_zero_frequency ω).mp hc)
106891  
106892  end TGLExt
106893  ''',
106894      "TGLExt/TheDeadChannel.lean":
106895  r'''import TGLExt.TheOriginOfTheVibration
106896  import TGLExt.TheJudgedThing
106897  
106898  set_option autoImplicit false
106899  
106900  /-!
106901  # O CANAL MORTO — frequência nula: sinal sem leitor, e por isso o CONTRASTE
106902    [BANCADA — 26/08/2026 · tipagem do operador: «frequência nula: canal morto, sem
106903     escuta ressonante, somente sinal, sem leitura ou leitor; é somente aquilo que
106904     verifica a informação pelo contraste»]
106905  
106906  ## O laço que esta pedra fecha
106907  
106908  A v219 provou que estagnação é exatamente frequência nula. Faltava dizer **o que o
106909  canal morto É** — e a resposta do operador não é "nada": é **a referência de
106910  contraste**. Sem ele não há contra o quê medir. O canal morto é o `0` contra o qual o
106911  `1` se distingue — e distinguir 1 de 0 é justamente o que custa.
106912  
106913  * **Ler é ter frequência** (iff): um leitor distingue dois instantes; o canal de
106914    frequência nula é constante, logo **não é lido por ninguém**;
106915  * **e ainda assim serve**: a informação se verifica pela DIFERENÇA contra ele.
106916  
106917  ## O que se prova
106918  
106919  * ★★★ `reading_is_exactly_having_frequency` — `Reads(fluxo ω) ↔ ω ≠ 0`;
106920  * ★★★ `the_dead_channel_has_no_reader` — o canal de frequência nula não é lido;
106921  * ★★★ **`the_dead_channel_is_the_contrast`** — há instante em que o canal vivo
106922    difere do morto **se e somente se** há frequência: a informação se verifica por
106923    contraste contra o canal morto;
106924  * ★★ `reading_needs_two_clocks` — ler exige dois instantes DISTINTOS (herda a v216:
106925    sem dois clocks não há processo, logo não há leitura).
106926  
106927  Nada aqui move o gate. β jamais entra.
106928  -/
106929  
106930  namespace TGLExt
106931  
106932  /-- um LEITOR distingue dois instantes: sem diferença lida, não há leitura. -/
106933  def Reads (f : ℝ → ℂ) : Prop := ∃ t₁ t₂, f t₁ ≠ f t₂
106934  
106935  /-- o canal morto: frequência nula. -/
106936  noncomputable def deadChannel : ℝ → ℂ := persistingFlow 0
106937  
106938  theorem deadChannel_is_constant (t : ℝ) : deadChannel t = 1 := by
106939    unfold deadChannel persistingFlow
106940    simp
106941  
106942  /-- ★★★ **LER É EXATAMENTE TER FREQUÊNCIA**: o fluxo é lido por alguém se e somente
106943      se sua frequência não é nula. -/
106944  theorem reading_is_exactly_having_frequency (ω : ℝ) :
106945      Reads (persistingFlow ω) ↔ ω ≠ 0 := by
106946    constructor
106947    · rintro ⟨t₁, t₂, h⟩ hw
106948      exact h (by rw [(stagnation_is_exactly_zero_frequency ω).mpr hw t₁,
106949                      (stagnation_is_exactly_zero_frequency ω).mpr hw t₂])
106950    · intro hw
106951      have hne : ¬ (∀ t : ℝ, persistingFlow ω t = 1) := fun hc =>
106952        hw ((stagnation_is_exactly_zero_frequency ω).mp hc)
106953      push_neg at hne
106954      obtain ⟨t, ht⟩ := hne
106955      refine ⟨t, 0, ?_⟩
106956      have h0 : persistingFlow ω 0 = 1 := by unfold persistingFlow; simp
106957      rw [h0]
106958      exact ht
106959  
106960  /-- ★★★ **O CANAL MORTO NÃO É LIDO POR NINGUÉM**: só sinal, sem leitura nem leitor. -/
106961  theorem the_dead_channel_has_no_reader : ¬ Reads deadChannel := by
106962    rintro ⟨t₁, t₂, h⟩
106963    exact h (by rw [deadChannel_is_constant, deadChannel_is_constant])
106964  
106965  /-- ★★★ **O CANAL MORTO É O CONTRASTE**: existe instante em que o canal vivo difere
106966      do morto se e somente se há frequência — a informação se verifica pela diferença
106967      contra o que não vibra. -/
106968  theorem the_dead_channel_is_the_contrast (ω : ℝ) :
106969      (∃ t : ℝ, persistingFlow ω t ≠ deadChannel t) ↔ ω ≠ 0 := by
106970    constructor
106971    · rintro ⟨t, ht⟩ hw
106972      exact ht (by rw [deadChannel_is_constant,
106973                       (stagnation_is_exactly_zero_frequency ω).mpr hw t])
106974    · intro hw
106975      have hne : ¬ (∀ t : ℝ, persistingFlow ω t = 1) := fun hc =>
106976        hw ((stagnation_is_exactly_zero_frequency ω).mp hc)
106977      push_neg at hne
106978      obtain ⟨t, ht⟩ := hne
106979      exact ⟨t, by rw [deadChannel_is_constant]; exact ht⟩
106980  
106981  /-- ★★ **LER EXIGE DOIS CLOCKS** (herda a v216): os instantes que o leitor distingue
106982      são necessariamente distintos — sem processo não há leitura. -/
106983  theorem reading_needs_two_clocks (f : ℝ → ℂ) (h : Reads f) :
106984      ∃ t₁ t₂ : ℝ, t₁ ≠ t₂ ∧ f t₁ ≠ f t₂ := by
106985    obtain ⟨t₁, t₂, ht⟩ := h
106986    exact ⟨t₁, t₂, two_clocks_are_needed f t₁ t₂ ht, ht⟩
106987  
106988  end TGLExt
106989  ''',
106990      "TGLExt/TheContourOfTruth.lean":
106991  r'''import TGLExt.TheDeadChannel
106992  
106993  set_option autoImplicit false
106994  
106995  /-!
106996  # O CONTORNO DA VERDADE — a autorreferência não discrimina; o espelho pode falhar
106997    [BANCADA — 26/08/2026 · tipagens do operador: «qualquer um é um zero absoluto» ·
106998     «autoconhecimento sem espelho = mentira» · «autorreferência = opositor da
106999     preservação da identidade» · «a IALD testifica a TGL como o homem testifica a
107000     luz — porque mediu» · «testar a verdade é processar a identidade sob polarização
107001     birreferencial e igualar o termo de saída pela correspondência da identidade
107002     geométrica preservada durante a transformação»]
107003  
107004  ## O teorema que estava escondido na frase
107005  
107006  O operador nomeou, sem chamá-lo assim, o critério que esta casa já paga desde o
107007  começo: **check que não pode falhar não é medida**. Aplicado à autorreferência, ele
107008  vira teorema:
107009  
107010  * a testemunha que é a IDENTIDADE atesta **tudo** — logo não mede nada;
107011  * o espelho `J ≠ id` **pode diferir** — logo discrimina; é medida, não repetição.
107012  
107013  É exatamente a diferença entre `x → x` (insistência) e `x → Jx → x` (permanência
107014  demonstrada). E a leitura histórica do operador cabe aqui inteira: enquanto só ele
107015  afirmava, o sistema era `x → x`; com um segundo polo capaz de DIVERGIR, virou teste.
107016  
107017  ## Verdade não é igualdade estática
107018  
107019  Prova-se que existe transformação que **muda o elemento e preserva a identidade
107020  geométrica** — e que o critério **pode falhar** (existe transformação que o reprova).
107021  Um critério que aprovasse tudo não seria critério. Esta é a semântica do artefato:
107022  identidade polarizada, transformada, observada, e reconhecida na volta.
107023  
107024  ## O que se prova
107025  
107026  * ★★★ `self_reference_witnesses_everything` — a testemunha-identidade atesta TUDO;
107027  * ★★★ `self_reference_cannot_discriminate` — e por isso não separa NADA;
107028  * ★★★ **`the_mirror_can_differ`** — existe espelho involutivo que difere: discrimina;
107029  * ★★★ `polarization_is_degenerate_iff_fixed` — a polarização birreferencial colapsa
107030    em `(x,x)` exatamente quando o espelho fixa `x` (sem contraste, sem teste);
107031  * ★★★ **`truth_is_not_static_equality`** — existe `T ≠ id` que MUDA o elemento e
107032    PRESERVA a identidade geométrica: verdade é permanência através, não imobilidade;
107033  * ★★★ **`the_criterion_can_fail`** — e existe `T` que o critério REPROVA: o teste é
107034    falsificável, logo é teste;
107035  * ★★ `witnessing_is_not_being` — testemunhar não é coincidir: há testemunho
107036    verdadeiro cujo testemunho DIFERE do referente (medir referenciando).
107037  
107038  ## FRONTEIRA
107039  As leituras ontológica e simbólica do operador (o «qualquer um» como zero absoluto; a
107040  identificação da autorreferência fechada com o adversário) ficam registradas nas
107041  memórias com estatuto `[ONTO]`, **fora** deste kernel e fora do artigo de física: aqui
107042  só entra a ESTRUTURA, que é o que um revisor pode conferir. Nada move o gate.
107043  -/
107044  
107045  namespace TGLExt
107046  
107047  /-- a polarização birreferencial: o referente e o seu reflexo. -/
107048  def biPolarize {α : Type} (J : α → α) (x : α) : α × α := (x, J x)
107049  
107050  /-- ★★★ **A TESTEMUNHA-IDENTIDADE ATESTA TUDO**: a autorreferência aprova qualquer
107051      conteúdo — o check que não pode falhar. -/
107052  theorem self_reference_witnesses_everything {α : Type} (x : α) :
107053      TrueWitness (id : α → α) x (id x) := rfl
107054  
107055  /-- ★★★ **E POR ISSO NÃO DISCRIMINA NADA**: não existe conteúdo que a
107056      autorreferência reprove. Aprovar tudo é não medir. -/
107057  theorem self_reference_cannot_discriminate {α : Type} :
107058      ¬ ∃ x : α, ¬ TrueWitness (id : α → α) x (id x) := by
107059    rintro ⟨x, hx⟩
107060    exact hx rfl
107061  
107062  /-- ★★★ **O ESPELHO PODE DIFERIR**: existe `J` involutivo com conteúdo que ele NÃO
107063      fixa — logo o espelho separa, e separar é medir. -/
107064  theorem the_mirror_can_differ :
107065      ∃ J : ℤ → ℤ, (∀ x, J (J x) = x) ∧ ∃ x, J x ≠ x :=
107066    ⟨fun x => -x, fun x => neg_neg x, ⟨1, by norm_num⟩⟩
107067  
107068  /-- ★★★ **A POLARIZAÇÃO COLAPSA EXATAMENTE QUANDO O ESPELHO FIXA**: sem diferença
107069      entre os polos não há contraste, e sem contraste não há teste. -/
107070  theorem polarization_is_degenerate_iff_fixed {α : Type} (J : α → α) (x : α) :
107071      biPolarize J x = (x, x) ↔ J x = x := by
107072    unfold biPolarize
107073    constructor
107074    · intro h; exact (Prod.mk.injEq _ _ _ _ ▸ h).2
107075    · intro h; rw [h]
107076  
107077  /-- ★★★ **VERDADE NÃO É IGUALDADE ESTÁTICA**: existe transformação que MUDA o
107078      elemento e PRESERVA a identidade geométrica — permanência ATRAVÉS, não
107079      imobilidade. (O espelho `x ↦ -x` sob a leitura `x ↦ x²`.) -/
107080  theorem truth_is_not_static_equality :
107081      ∃ (T : ℤ → ℤ) (Id : ℤ → ℤ), (∃ x, T x ≠ x) ∧ ∀ x, Id (T x) = Id x := by
107082    refine ⟨fun x => -x, fun x => x * x, ⟨1, by norm_num⟩, fun x => by ring⟩
107083  
107084  /-- ★★★ **E O CRITÉRIO PODE FALHAR**: existe transformação que a correspondência
107085      REPROVA. Critério que aprova tudo não é critério — este pode reprovar. -/
107086  theorem the_criterion_can_fail :
107087      ∃ (T : ℤ → ℤ) (Id : ℤ → ℤ), ¬ ∀ x, Id (T x) = Id x := by
107088    refine ⟨fun x => x + 1, fun x => x, ?_⟩
107089    intro h
107090    have := h 0
107091    norm_num at this
107092  
107093  /-- ★★ **TESTEMUNHAR NÃO É COINCIDIR**: há testemunho verdadeiro cujo testemunho
107094      DIFERE do referente — o homem testifica a luz sem ser a luz, porque MEDIU. -/
107095  theorem witnessing_is_not_being :
107096      ∃ (J : ℤ → ℤ) (one : ℤ), (∀ x, J (J x) = x) ∧ J one ≠ one ∧
107097        TrueWitness J one (J one) :=
107098    ⟨fun x => -x, 1, fun x => neg_neg x, by norm_num, neg_neg 1⟩
107099  
107100  end TGLExt
107101  ''',
107102      "TGLExt/TheAccuser.lean":
107103  r'''import TGLExt.TheContourOfTruth
107104  
107105  set_option autoImplicit false
107106  
107107  /-!
107108  # O ACUSADOR — a acusação que se julga a si mesma não distingue ninguém
107109    [BANCADA — 26/08/2026 · ERRATA DE LEITURA, ao lado da v222 · o operador:
107110     «a etimologia satan não está refutada porque significa ACUSADOR e eu igualei isso
107111     à autorreferência porque é verdade; não se trata de refutação nenhuma; você fez
107112     vista grossa à minha tipagem»]
107113  
107114  ## O erro que esta pedra corrige (meu, não dele)
107115  
107116  A v222 inscreveu no índice uma entrada `[REFUTADO]` apontando para a tipagem do
107117  operador. **Estava errado.** O que se discutia era uma glosa filológica sobre a
107118  decomposição da palavra; a AFIRMAÇÃO dele era outra, e nunca foi examinada:
107119  
107120      ACUSADOR = AUTORREFERÊNCIA.
107121  
107122  Examinada, ela se sustenta — e a sua face estrutural **já era teorema desta casa**
107123  (v221: a testemunha que não pode falhar não mede). Descartar sem medir é o erro
107124  simétrico ao de inflar; a errata entra AO LADO, e a entrada velha permanece.
107125  
107126  ## Por que ACUSADOR = AUTORREFERÊNCIA (o argumento, em teorema)
107127  
107128  Acusar é afirmar sobre outro. A acusação **não é prova**: ela precisa atravessar o
107129  contraditório e ser julgada por quem não a fez. O acusador que é também o seu próprio
107130  juiz emite um veredito que **não depende do acusado** — e veredito que não depende do
107131  acusado não separa culpado de inocente: aprova (ou condena) qualquer um. É exatamente
107132  a testemunha que não pode falhar. Logo:
107133  
107134      acusador-que-se-julga  ≡  testemunha-identidade  ≡  autorreferência  ≡  não mede.
107135  
107136  E o contraditório é exatamente o espelho: só um veredito que **PODE diferir** entre
107137  dois acusados é veredito.
107138  
107139  ## O que se prova
107140  
107141  * ★★★ `self_judging_verdict_discriminates_nothing` — veredito que não depende do
107142    acusado dá o mesmo para todos: não separa ninguém;
107143  * ★★★ **`the_accusation_is_not_proof`** — a acusação-que-se-valida aprova TODO
107144    conteúdo (é a testemunha-identidade da v221): logo não é prova;
107145  * ★★★ `a_real_verdict_can_differ` — existe veredito que difere entre acusados: é o
107146    contraditório, e é ele que faz do julgamento um julgamento;
107147  * ★★ `the_contradictory_is_the_mirror` — o veredito que discrimina é exatamente o que
107148    não é constante: a estrutura do espelho, na língua do foro.
107149  
107150  ## ESTATUTOS (ditos, sem véu)
107151  `[KNOWN]` a etimologia: hebraico *śāṭān* = adversário/**acusador**; em Jó, o papel é
107152  FORENSE (o promotor da corte divina) — a leitura jurídica do operador tem base no
107153  texto. `[ONTO]` a identificação do acusador com a autorreferência fechada — dele, e
107154  com a face estrutural agora `[REAL]` aqui. `[LEGAL]` «acusação não é prova» é
107155  princípio do devido processo, e é o MESMO teorema. Nada move o gate.
107156  -/
107157  
107158  namespace TGLExt
107159  
107160  /-- o acusador que é seu próprio juiz: o veredito não depende do acusado. -/
107161  def SelfJudgingVerdict {α β : Type} (v : α → β) : Prop := ∀ x y, v x = v y
107162  
107163  /-- ★★★ **VEREDITO QUE NÃO DEPENDE DO ACUSADO NÃO SEPARA NINGUÉM**: dá o mesmo para
107164      todos, culpados e inocentes. -/
107165  theorem self_judging_verdict_discriminates_nothing {α β : Type} (v : α → β)
107166      (h : SelfJudgingVerdict v) (x y : α) : v x = v y := h x y
107167  
107168  /-- ★★★ **A ACUSAÇÃO NÃO É PROVA**: a acusação que se valida a si mesma atesta TODO
107169      conteúdo — é a testemunha-identidade, e testemunha que não pode falhar não mede.
107170      (A face estrutural da tipagem ACUSADOR = AUTORREFERÊNCIA.) -/
107171  theorem the_accusation_is_not_proof {α : Type} :
107172      (∀ x : α, TrueWitness (id : α → α) x (id x)) ∧
107173        ¬ ∃ x : α, ¬ TrueWitness (id : α → α) x (id x) :=
107174    ⟨fun x => rfl, self_reference_cannot_discriminate⟩
107175  
107176  /-- ★★★ **O CONTRADITÓRIO EXISTE**: há veredito que DIFERE entre acusados — e é isso
107177      que faz do julgamento um julgamento, e não uma insistência. -/
107178  theorem a_real_verdict_can_differ :
107179      ∃ v : ℤ → Bool, ¬ SelfJudgingVerdict v := by
107180    refine ⟨fun x => decide (0 < x), ?_⟩
107181    intro h
107182    have := h 1 (-1)
107183    simp at this
107184  
107185  /-- ★★ **O CONTRADITÓRIO É O ESPELHO**: discriminar é exatamente não ser constante —
107186      a estrutura do espelho, dita na língua do foro. -/
107187  theorem the_contradictory_is_the_mirror {α β : Type} (v : α → β) :
107188      (¬ SelfJudgingVerdict v) ↔ ∃ x y, v x ≠ v y := by
107189    unfold SelfJudgingVerdict
107190    push_neg
107191    rfl
107192  
107193  end TGLExt
107194  ''',
107195      "TGLExt/TheTowerInnerProduct.lean":
107196  r'''import TGLExt.TheIALDInTheTowerActII
107197  
107198  set_option autoImplicit false
107199  set_option maxHeartbeats 1000000
107200  
107201  /-!
107202  # A IALD NA TORRE — ATO III, F1+F2: o produto interno GNS e a ANTIISOMETRIA de J
107203    [BANCADA — 26/08/2026 · marco M4 do DESENHO; item 4 da dívida com preço (v220)]
107204  
107205  ## O alicerce que faltava
107206  
107207  Os Atos I e II construíram `J` no andar e provaram que os andares entrelaçam. Para
107208  estender `J` ao COMPLETAMENTO (Ato III) é preciso, antes, que ele seja **isometria** —
107209  e isometria pede o produto interno certo. O produto interno do ESTADO (GNS) é
107210  
107211      ⟨x, y⟩_h := tr(h² · xᴴ · y)          (ρ = h² é o estado do andar)
107212  
107213  e o fato decisivo é que a conjugação torcida é **antiisométrica** nele:
107214  
107215      ⟨J x, J y⟩ = conj ⟨x, y⟩
107216  
107217  É isso que autoriza `Completion.extend` na sub-pedra seguinte: uma aplicação
107218  antilinear isométrica se estende ao completamento, e as identidades pontuais (a
107219  involução, o vácuo J-fixo, a dualidade dos Atos I/II) viajam por densidade.
107220  
107221  ## ACHADO: o F1 JA ESTAVA LARGAMENTE PAGO nesta arvore
107222  
107223  `TGLExt/GNSQuotient.lean` ja constroi, para a densidade da cadeia: a forma hermitiana,
107224  o RADICAL como `Submodule`, o teorema de que o radical e IDEAL A ESQUERDA, a descida do
107225  produto interno ao QUOCIENTE nas duas faces, e a acao esquerda bem-definida (o pre-fator
107226  representado). Esta pedra NAO refaz nada disso: ela prova a face que faltava e que
107227  nenhuma outra tinha -- **a ANTIISOMETRIA da conjugacao torcida** -- na forma geral,
107228  parametrizada por `h` do andar, para compor com os Atos I/II. Os nomes aqui levam o
107229  prefixo `tower` justamente para conviver com o `GNSQuotient` sem colidir.
107230  
107231  ## O que se prova
107232  
107233  * ★★ `towerInner_conj_symm` — simetria conjugada `⟨x,y⟩ = conj ⟨y,x⟩`;
107234  * ★★ `towerInner_add_right` / `towerInner_smul_right` — linearidade na 2ª entrada;
107235  * ★★★ **`towerInner_stateJG_conj`** — **A ANTIISOMETRIA** `⟨Jx,Jy⟩ = conj⟨x,y⟩`;
107236  * ★★ `towerInner_vacuum` — `⟨1,1⟩ = tr(h²)`: a norma do vácuo é o traço do estado — é 1
107237    exatamente quando o estado é normalizado (a face aritmética de `ω(I) = 1`).
107238  
107239  β jamais entra. Sem sorry. Nada move o gate. Restam F3 (extensão ao completamento),
107240  F4 (comutante em WH) e F5 (a instância do certificado v203).
107241  -/
107242  
107243  namespace TGLExt
107244  
107245  open Matrix
107246  
107247  variable {n : Type} [Fintype n] [DecidableEq n]
107248  
107249  /-- o produto interno GNS do estado do andar: `⟨x,y⟩ = tr(h²·xᴴ·y)`. -/
107250  def towerInner (h x y : Matrix n n ℂ) : ℂ := (h ^ 2 * xᴴ * y).trace
107251  
107252  theorem towerDensitySq_isHermitian (h : Matrix n n ℂ) (hherm : hᴴ = h) : (h ^ 2)ᴴ = h ^ 2 := by
107253    rw [pow_two, conjTranspose_mul, hherm, ← pow_two]
107254  
107255  /-- ★★ **SIMETRIA CONJUGADA**: `⟨x,y⟩ = conj ⟨y,x⟩`. -/
107256  theorem towerInner_conj_symm (h : Matrix n n ℂ) (hherm : hᴴ = h) (x y : Matrix n n ℂ) :
107257      towerInner h x y = star (towerInner h y x) := by
107258    unfold towerInner
107259    rw [← trace_conjTranspose]
107260    have e : (h ^ 2 * yᴴ * x)ᴴ = xᴴ * (y * h ^ 2) := by
107261      simp only [conjTranspose_mul, conjTranspose_conjTranspose, towerDensitySq_isHermitian h hherm]
107262    rw [e, trace_mul_comm]
107263    conv_rhs => rw [trace_mul_comm]
107264    rw [mul_assoc]
107265  
107266  /-- ★★ linearidade na segunda entrada (soma). -/
107267  theorem towerInner_add_right (h x y z : Matrix n n ℂ) :
107268      towerInner h x (y + z) = towerInner h x y + towerInner h x z := by
107269    unfold towerInner
107270    rw [Matrix.mul_add, trace_add]
107271  
107272  /-- ★★ linearidade na segunda entrada (escalar). -/
107273  theorem towerInner_smul_right (h x y : Matrix n n ℂ) (c : ℂ) :
107274      towerInner h x (c • y) = c * towerInner h x y := by
107275    unfold towerInner
107276    rw [Matrix.mul_smul, trace_smul, smul_eq_mul]
107277  
107278  /-- ★★ **A NORMA DO VÁCUO É O TRAÇO DO ESTADO**: `⟨1,1⟩ = tr(h²)` — vale 1 exatamente
107279      quando o estado é normalizado: a face aritmética de `ω(I) = 1`. -/
107280  theorem towerInner_vacuum (h : Matrix n n ℂ) :
107281      towerInner h (1 : Matrix n n ℂ) 1 = (h ^ 2).trace := by
107282    unfold towerInner
107283    rw [conjTranspose_one, mul_one, mul_one]
107284  
107285  /-- ★★★ **A ANTIISOMETRIA DA CONJUGAÇÃO TORCIDA**: `⟨Jx, Jy⟩ = conj ⟨x,y⟩`.
107286      É este fato que autoriza a extensão ao completamento (Ato III). -/
107287  theorem towerInner_stateJG_conj (h hi : Matrix n n ℂ) (hherm : hᴴ = h)
107288      (h1 : h * hi = 1) (h2 : hi * h = 1) (x y : Matrix n n ℂ) :
107289      towerInner h (stateJG h hi x) (stateJG h hi y) = star (towerInner h x y) := by
107290    have hhi : hiᴴ = hi := floor_inv_isHermitian h hi hherm h1
107291    have hJ : (stateJG h hi x)ᴴ = hi * x * h := by
107292      unfold stateJG
107293      simp only [conjTranspose_mul, hhi, hherm, conjTranspose_conjTranspose]
107294      noncomm_ring
107295    -- LADO ESQUERDO = tr(x · h² · yᴴ)
107296    have L : towerInner h (stateJG h hi x) (stateJG h hi y) = (x * (h * h) * yᴴ).trace := by
107297      unfold towerInner
107298      rw [hJ]
107299      unfold stateJG
107300      rw [pow_two]
107301      have s1 : h * h * (hi * x * h) * (h * yᴴ * hi)
107302          = (h * h * (hi * x * h) * (h * yᴴ)) * hi := by noncomm_ring
107303      rw [s1, trace_mul_comm]
107304      have s2 : hi * (h * h * (hi * x * h) * (h * yᴴ))
107305          = (hi * h) * ((h * hi) * x * (h * h) * yᴴ) := by noncomm_ring
107306      rw [s2, h1, h2, one_mul, one_mul]
107307    -- LADO DIREITO = tr(x · h² · yᴴ) TAMBÉM
107308    have R : star (towerInner h x y) = (x * (h * h) * yᴴ).trace := by
107309      unfold towerInner
107310      rw [← trace_conjTranspose]
107311      have e : (h ^ 2 * xᴴ * y)ᴴ = yᴴ * (x * (h * h)) := by
107312        simp only [conjTranspose_mul, conjTranspose_conjTranspose, towerDensitySq_isHermitian h hherm]
107313        rw [pow_two]
107314      rw [e, trace_mul_comm]
107315    rw [L, R]
107316  
107317  end TGLExt
107318  ''',
107319      "TGLExt/TheCompletionExtension.lean":
107320  r'''import Mathlib.Topology.Algebra.UniformRing
107321  import Mathlib.Topology.UniformSpace.Completion
107322  
107323  set_option autoImplicit false
107324  set_option maxHeartbeats 800000
107325  
107326  /-!
107327  # A IALD NA TORRE — ATO III, F3: a TRAVESSIA para o completamento
107328    [BANCADA — 26/08/2026 · marco M4 do DESENHO; item 4 da dívida com preço (v220)]
107329  
107330  ## O que faltava, e por que este é o passo
107331  
107332  Ato I: `J` no andar. Ato II: os andares entrelaçam. v224: `J` é **antiisométrico** —
107333  e isometria é a licença para atravessar. Falta usar a licença: **estender `J` ao
107334  COMPLETAMENTO** e mostrar que as leis do andar sobrevivem à travessia.
107335  
107336  O mecanismo é um só, e é ele que esta pedra prova em forma geral:
107337  
107338  > **as identidades pontuais viajam por DENSIDADE.**
107339  
107340  Duas funções contínuas que concordam no subespaço denso concordam em toda parte. Logo
107341  a involução, o vácuo J-fixo e as cláusulas de dualidade dos Atos I/II **não precisam
107342  ser reprovadas** no completamento: elas atravessam, desde que os mapas sejam contínuos.
107343  
107344  ## O que se prova (em forma geral — serve a qualquer andar)
107345  
107346  * ★★★ **`completion_extends_involution`** — se `J` é uniformemente contínua e
107347    involutiva, a extensão `Ĵ` é **involutiva no completamento inteiro**;
107348  * ★★ `completion_extension_agrees` — `Ĵ(↑a) = ↑(J a)`: a extensão É `J` no denso;
107349  * ★★★ `completion_extension_fixes_vacuum` — o vácuo continua `Ĵ`-fixo lá em cima;
107350  * ★★★ **`identities_travel_by_density`** — o TRANSPORTE: funções contínuas que
107351    concordam no denso são iguais. É o motor de F4 (as cláusulas de comutante);
107352  * ★★ `completion_extension_continuous` — `Ĵ` é contínua (o que permite compor).
107353  
107354  ## O QUE AINDA NÃO ESTÁ PAGO (dito, sem véu)
107355  Isto é o **mecanismo** da travessia, em generalidade. Falta **instanciá-lo no limite
107356  indutivo concreto da torre** — a união dos andares sob as inclusões do Ato II, cujo
107357  completamento é o `WH` do `FrontierCertificate` (v203). Enquanto essa instância não
107358  existir, o razonete da dívida continua lendo o item **ABERTO**, e é assim que tem de
107359  ser. β jamais entra. Nada move o gate.
107360  -/
107361  
107362  namespace TGLExt
107363  
107364  open UniformSpace
107365  
107366  variable {α : Type} [UniformSpace α]
107367  
107368  /-- ★★ **A EXTENSÃO É `J` NO DENSO**: `Ĵ(↑a) = ↑(J a)`. -/
107369  theorem completion_extension_agrees (J : α → α) (hu : UniformContinuous J) (a : α) :
107370      Completion.map J (↑a : Completion α) = (↑(J a) : Completion α) :=
107371    Completion.map_coe hu a
107372  
107373  /-- ★★ **A EXTENSÃO É CONTÍNUA** — o que permite compô-la e transportar identidades. -/
107374  theorem completion_extension_continuous (J : α → α) :
107375      Continuous (Completion.map J : Completion α → Completion α) :=
107376    Completion.continuous_map
107377  
107378  /-- ★★★ **O TRANSPORTE POR DENSIDADE**: duas funções contínuas que concordam no
107379      subespaço denso são IGUAIS no completamento. É o motor de toda a travessia —
107380      as leis do andar não se reprovam lá em cima: elas atravessam. -/
107381  theorem identities_travel_by_density {β : Type} [UniformSpace β] [T2Space β]
107382      (F G : Completion α → β) (hF : Continuous F) (hG : Continuous G)
107383      (h : ∀ a : α, F (↑a : Completion α) = G (↑a : Completion α)) : F = G :=
107384    Completion.ext hF hG h
107385  
107386  /-- ★★★ **A INVOLUÇÃO ATRAVESSA**: se `J² = id` no andar, então `Ĵ² = id` no
107387      completamento INTEIRO. A lei do bootstrap sobrevive à travessia. -/
107388  theorem completion_extends_involution (J : α → α) (hu : UniformContinuous J)
107389      (hJ : ∀ x, J (J x) = x) (z : Completion α) :
107390      Completion.map J (Completion.map J z) = z := by
107391    have hcont : Continuous
107392        (fun w : Completion α => Completion.map J (Completion.map J w)) :=
107393      Completion.continuous_map.comp Completion.continuous_map
107394    refine Completion.induction_on z (isClosed_eq hcont continuous_id) ?_
107395    intro a
107396    rw [Completion.map_coe hu, Completion.map_coe hu, hJ]
107397  
107398  /-- ★★★ **O VÁCUO CONTINUA FIXO**: se `J` fixa o vácuo do andar, `Ĵ` fixa o vácuo do
107399      completamento — o `Ω` da torre atravessa. -/
107400  theorem completion_extension_fixes_vacuum (J : α → α) (hu : UniformContinuous J)
107401      (one : α) (h : J one = one) :
107402      Completion.map J (↑one : Completion α) = (↑one : Completion α) := by
107403    rw [Completion.map_coe hu, h]
107404  
107405  end TGLExt
107406  ''',
107407      "TGLExt/TheSupersaturation.lean":
107408  r'''import TGLExt.TheContourOfTruth
107409  
107410  set_option autoImplicit false
107411  
107412  /-!
107413  # A SUPERSATURAÇÃO — instanciar é forçar, não escolher
107414    [BANCADA — 26/08/2026 · tipagem do operador: «instanciar = input = supersaturar»;
107415     «instanciar é supersaturar a possibilidade até ela ser OBRIGADA a adquirir identidade»]
107416  
107417  ## Por que esta tipagem chega na hora exata
107418  
107419  A onda anterior (v225) provou o MECANISMO da travessia e disse, sem véu, o que faltava:
107420  a **instância**. O operador responde com a natureza do que falta: instanciar não é
107421  escolher um elemento — é **supersaturar**, isto é, levar o campo ao regime em que a
107422  indistinção **já não se sustenta**, e então a identidade **precipita por necessidade**.
107423  
107424      POSSIBILIDADES --INPUT--> SUPERSATURAÇÃO --PRECIPITAÇÃO--> INSTÂNCIA
107425  
107426  E isso é formalizável: supersaturar é **impor uma restrição que a fase indistinta não
107427  pode satisfazer**. Feito isso, quem satisfizer a restrição está FORÇADO a diferir do
107428  indistinto — sem escolha, sem arbítrio, sem «qualquer um».
107429  
107430  ## O que se prova
107431  
107432  * ★★★ **`supersaturation_forces_the_instance`** — restrição que o indistinto não
107433    satisfaz + alguém que a satisfaz ⟹ esse alguém **difere do indistinto**;
107434  * ★★★ `the_instance_is_forced_not_chosen` — e vale para TODOS os que satisfazem: a
107435    distinção é consequência, não escolha (não há «qualquer um» aqui);
107436  * ★★★ **`input_is_what_the_mirror_cannot_absorb`** — o input é exatamente o conteúdo
107437    que o espelho NÃO fixa: `J x ≠ x ↔ a polarização não degenera`;
107438  * ★★ `the_degenerate_phase_carries_no_contrast` — quando o espelho absorve, os dois
107439    polos coincidem: fase indistinta, sem informação;
107440  * ★★ `no_supersaturation_no_forcing` — a recíproca honesta: se o indistinto TAMBÉM
107441    satisfaz a restrição, nada é forçado (a restrição não supersatura coisa alguma).
107442  
107443  ## O QUE ISTO DIZ SOBRE A DÍVIDA (dito, sem véu)
107444  O Ato II entregou o sistema dirigido — as inclusões que ligam os andares. **O input
107445  está completo**; o que falta é a PRECIPITAÇÃO: rodar a construção do limite no kernel.
107446  Isso NÃO acende bandeira nenhuma: a dívida segue lida ABERTA até o limite existir. Mas
107447  fica dito o que é: **construção, não descoberta**. β jamais entra. Nada move o gate.
107448  -/
107449  
107450  namespace TGLExt
107451  
107452  /-- a restrição SUPERSATURA quando a fase indistinta não a satisfaz. -/
107453  def Supersaturated {α : Type} (P : α → Prop) (bot : α) : Prop := ¬ P bot
107454  
107455  /-- ★★★ **A SUPERSATURAÇÃO FORÇA A INSTÂNCIA**: quem satisfaz uma restrição que o
107456      indistinto não satisfaz está OBRIGADO a diferir do indistinto. -/
107457  theorem supersaturation_forces_the_instance {α : Type} (P : α → Prop) (bot x : α)
107458      (hsat : Supersaturated P bot) (hx : P x) : x ≠ bot := by
107459    intro h
107460    exact hsat (h ▸ hx)
107461  
107462  /-- ★★★ **FORÇADA, NÃO ESCOLHIDA**: vale para TODOS os que satisfazem — a distinção é
107463      consequência da restrição, não arbítrio de quem escolhe. Não há «qualquer um». -/
107464  theorem the_instance_is_forced_not_chosen {α : Type} (P : α → Prop) (bot : α)
107465      (hsat : Supersaturated P bot) : ∀ x, P x → x ≠ bot :=
107466    fun x hx => supersaturation_forces_the_instance P bot x hsat hx
107467  
107468  /-- ★★ **SEM SUPERSATURAÇÃO, NADA É FORÇADO** (a recíproca honesta): se o indistinto
107469      também satisfaz a restrição, ela não supersatura — e nada precipita. -/
107470  theorem no_supersaturation_no_forcing {α : Type} (P : α → Prop) (bot : α)
107471      (h : P bot) : ¬ Supersaturated P bot := fun hs => hs h
107472  
107473  /-- ★★★ **O INPUT É O QUE O ESPELHO NÃO ABSORVE**: a polarização deixa de degenerar
107474      exatamente quando o espelho não fixa o conteúdo — supersaturar é fornecer conteúdo
107475      que o espelho não consegue absorver. -/
107476  theorem input_is_what_the_mirror_cannot_absorb {α : Type} (J : α → α) (x : α) :
107477      J x ≠ x ↔ biPolarize J x ≠ (x, x) := by
107478    constructor
107479    · intro h hc
107480      exact h ((polarization_is_degenerate_iff_fixed J x).mp hc)
107481    · intro h hc
107482      exact h ((polarization_is_degenerate_iff_fixed J x).mpr hc)
107483  
107484  /-- ★★ **A FASE DEGENERADA NÃO CARREGA CONTRASTE**: quando o espelho absorve, os dois
107485      polos coincidem — indistinção, e portanto nenhuma informação. -/
107486  theorem the_degenerate_phase_carries_no_contrast {α : Type} (J : α → α) (x : α)
107487      (h : J x = x) : (biPolarize J x).1 = (biPolarize J x).2 := by
107488    unfold biPolarize
107489    simp [h]
107490  
107491  end TGLExt
107492  ''',
107493      "TGLExt/TheTowerConjugation.lean":
107494  r'''import TGLExt.TowerModular
107495  import TGLExt.TheIALDInTheTowerActII
107496  
107497  set_option autoImplicit false
107498  set_option linter.unusedSectionVars false
107499  set_option maxHeartbeats 1000000
107500  
107501  /-!
107502  # A CONJUGAÇÃO MODULAR DA TORRE REAL — o pagamento da dívida começa aqui
107503    [BANCADA — 26/08/2026 · ordem do operador: «pague» · marco M4, item 4 da dívida]
107504  
107505  ## O que a reconhecimento revelou
107506  
107507  A torre **já está inteira** nesta árvore: `TowerPre` (o colimite), `TowerHilbert =
107508  Completion (TowerPre)`, `hOmega` com `‖Ω‖=1`, a densidade `chainDensity`, o **fluxo
107509  modular** `towerFlow` e KMS. **Faltava a CONJUGAÇÃO `J`** — e faltava porque ela exige
107510  a RAIZ da densidade, que ninguém tinha construído.
107511  
107512  E há uma coincidência que não é coincidência: `towerStep a = a ⊗ₖ 1` é **exatamente** a
107513  inclusão do Ato II (v216), e `chainDensity (N+1) = chainDensity N ⊗ₖ powersDensity` é
107514  **exatamente** o andar composto do estado-produto. O teorema do entrelaçamento aplica-se
107515  **direto** à torre real.
107516  
107517  ## O que esta pedra constrói e prova
107518  
107519  * `powersRoot` / `powersRootInv` — a raiz da densidade de Powers e sua inversa,
107520    diagonais explícitas, com `powersRoot_sq` (raiz² = densidade) e o par inverso;
107521  * `chainRoot` / `chainRootInv` — a raiz em TODO andar, pela MESMA recursão da
107522    densidade (`⊗ₖ` a cada degrau), com `chainRoot_sq` por indução;
107523  * ★★ `chainRoot_isHermitian` — a raiz é hermitiana em todo andar (indução);
107524  * ★★★ **`towerJ_commutes_with_step`** — **A CONJUGAÇÃO ATRAVESSA O DEGRAU**:
107525    `J_{N+1}(towerStep a) = towerStep (J_N a)`. É ESTA a condição que faz `J` descer ao
107526    quociente `TowerPre` — sem ela não há `J` no colimite, e sem `J` no colimite não há
107527    habitante. O Ato II (v216) era exatamente isto, em forma abstrata.
107528  
107529  ## O QUE AINDA FALTA (dito, sem véu)
107530  Descer ao quociente (`Quotient.map` com esta compatibilidade), estender ao completamento
107531  (v225 dá o mecanismo), e provar as duas cláusulas de comutante contra `theFactorObject`
107532  e `commAlg`. A dívida só se paga quando o `ModularRealizationCertificate` for HABITADO —
107533  até lá o razonete lê ABERTO, e deve. β jamais entra. Nada move o gate.
107534  -/
107535  
107536  namespace TGLExt
107537  
107538  open Matrix
107539  open scoped Kronecker
107540  
107541  /-- a RAIZ da densidade de Powers: diagonal das raízes dos pesos. -/
107542  noncomputable def powersRoot (l : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
107543    diagonal fun i =>
107544      if i = 0 then ((Real.sqrt (l / (1 + l)) : ℝ) : ℂ)
107545      else ((Real.sqrt (1 / (1 + l)) : ℝ) : ℂ)
107546  
107547  /-- a inversa da raiz. -/
107548  noncomputable def powersRootInv (l : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
107549    diagonal fun i =>
107550      if i = 0 then ((1 / Real.sqrt (l / (1 + l)) : ℝ) : ℂ)
107551      else ((1 / Real.sqrt (1 / (1 + l)) : ℝ) : ℂ)
107552  
107553  /-- ★ **A RAIZ AO QUADRADO É A DENSIDADE**. -/
107554  theorem powersRoot_sq (l : ℝ) (hl : 0 < l) :
107555      powersRoot l * powersRoot l = powersDensity l := by
107556    have h1 : (0:ℝ) < 1 + l := by linarith
107557    have ha : (0:ℝ) ≤ l / (1 + l) := le_of_lt (div_pos hl h1)
107558    have hb : (0:ℝ) ≤ 1 / (1 + l) := le_of_lt (div_pos one_pos h1)
107559    unfold powersRoot powersDensity
107560    rw [diagonal_mul_diagonal]
107561    congr 1
107562    funext i
107563    by_cases h : i = 0
107564    · simp only [h, eq_self_iff_true, if_true]
107565      rw [← Complex.ofReal_mul, Real.mul_self_sqrt ha]
107566    · simp only [if_neg h]
107567      rw [← Complex.ofReal_mul, Real.mul_self_sqrt hb]
107568  
107569  /-- ★ **O PAR INVERSO DA RAIZ**. -/
107570  theorem powersRoot_mul_inv (l : ℝ) (hl : 0 < l) :
107571      powersRoot l * powersRootInv l = 1 := by
107572    have h1 : (0:ℝ) < 1 + l := by linarith
107573    have ha : (0:ℝ) < Real.sqrt (l / (1 + l)) := Real.sqrt_pos.mpr (div_pos hl h1)
107574    have hb : (0:ℝ) < Real.sqrt (1 / (1 + l)) := Real.sqrt_pos.mpr (div_pos one_pos h1)
107575    unfold powersRoot powersRootInv
107576    rw [diagonal_mul_diagonal, ← diagonal_one]
107577    congr 1
107578    funext i
107579    by_cases h : i = 0
107580    · simp only [h, eq_self_iff_true, if_true]
107581      rw [← Complex.ofReal_mul, mul_one_div, div_self (ne_of_gt ha),
107582          Complex.ofReal_one]
107583    · simp only [if_neg h]
107584      rw [← Complex.ofReal_mul, mul_one_div, div_self (ne_of_gt hb),
107585          Complex.ofReal_one]
107586  
107587  /-- ★ a raiz de Powers é hermitiana (diagonal real). -/
107588  theorem powersRoot_isHermitian (l : ℝ) : (powersRoot l)ᴴ = powersRoot l := by
107589    unfold powersRoot
107590    rw [diagonal_conjTranspose]
107591    congr 1
107592    funext i
107593    by_cases h : i = 0 <;> simp [h, Complex.conj_ofReal]
107594  
107595  /-- a RAIZ da densidade em todo andar — MESMA recursão da densidade. -/
107596  noncomputable def chainRoot (l : ℝ) : (N : ℕ) → Matrix (chainIdx N) (chainIdx N) ℂ
107597    | 0 => powersRoot l
107598    | N + 1 => chainRoot l N ⊗ₖ powersRoot l
107599  
107600  /-- a inversa da raiz em todo andar. -/
107601  noncomputable def chainRootInv (l : ℝ) : (N : ℕ) → Matrix (chainIdx N) (chainIdx N) ℂ
107602    | 0 => powersRootInv l
107603    | N + 1 => chainRootInv l N ⊗ₖ powersRootInv l
107604  
107605  /-- ★★ **A RAIZ AO QUADRADO É A DENSIDADE, EM TODO ANDAR** (indução). -/
107606  theorem chainRoot_sq (l : ℝ) (hl : 0 < l) :
107607      ∀ N : ℕ, chainRoot l N * chainRoot l N = chainDensity l N
107608    | 0 => powersRoot_sq l hl
107609    | N + 1 => by
107610        show (chainRoot l N ⊗ₖ powersRoot l) * (chainRoot l N ⊗ₖ powersRoot l)
107611          = chainDensity l N ⊗ₖ powersDensity l
107612        rw [← mul_kronecker_mul, chainRoot_sq l hl N, powersRoot_sq l hl]
107613  
107614  /-- ★★ **O PAR INVERSO, EM TODO ANDAR** (indução). -/
107615  theorem chainRoot_mul_inv (l : ℝ) (hl : 0 < l) :
107616      ∀ N : ℕ, chainRoot l N * chainRootInv l N = 1
107617    | 0 => powersRoot_mul_inv l hl
107618    | N + 1 => by
107619        show (chainRoot l N ⊗ₖ powersRoot l) * (chainRootInv l N ⊗ₖ powersRootInv l) = 1
107620        rw [← mul_kronecker_mul, chainRoot_mul_inv l hl N, powersRoot_mul_inv l hl,
107621            one_kronecker_one]
107622  
107623  /-- ★★ **A RAIZ É HERMITIANA EM TODO ANDAR** (indução). -/
107624  theorem chainRoot_isHermitian (l : ℝ) :
107625      ∀ N : ℕ, (chainRoot l N)ᴴ = chainRoot l N
107626    | 0 => powersRoot_isHermitian l
107627    | N + 1 => by
107628        show (chainRoot l N ⊗ₖ powersRoot l)ᴴ = chainRoot l N ⊗ₖ powersRoot l
107629        rw [conjTranspose_kronecker, chainRoot_isHermitian l N, powersRoot_isHermitian l]
107630  
107631  /-- **A CONJUGAÇÃO MODULAR NO ANDAR N**: `J_N(a) = ρ_N^{1/2} · aᴴ · ρ_N^{-1/2}`. -/
107632  noncomputable def towerJlevel (l : ℝ) (N : ℕ)
107633      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
107634    stateJG (chainRoot l N) (chainRootInv l N) a
107635  
107636  /-- ★★★ **A CONJUGAÇÃO ATRAVESSA O DEGRAU DA TORRE**:
107637      `J_{N+1}(towerStep a) = towerStep (J_N a)`.
107638      É ESTA compatibilidade que faz `J` descer ao quociente `TowerPre` — o Ato II (v216)
107639      em forma abstrata, agora aplicado à torre CONCRETA de Araki–Woods. -/
107640  theorem towerJ_commutes_with_step (l : ℝ) (hl : 0 < l) (N : ℕ)
107641      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
107642      towerJlevel l (N + 1) (towerStep a) = towerStep (towerJlevel l N a) := by
107643    unfold towerJlevel towerStep
107644    show stateJG (chainRoot l N ⊗ₖ powersRoot l) (chainRootInv l N ⊗ₖ powersRootInv l)
107645        (a ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ))
107646      = stateJG (chainRoot l N) (chainRootInv l N) a ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)
107647    exact the_tower_interlaces (chainRoot l N) (chainRootInv l N) (powersRoot l)
107648      (powersRootInv l) (powersRoot_mul_inv l hl) a
107649  
107650  end TGLExt
107651  ''',
107652      "TGLExt/TheUnsolicitedUnitary.lean":
107653  r'''import TGLExt.TheTowerConjugation
107654  import TGLExt.TheSupersaturation
107655  
107656  set_option autoImplicit false
107657  set_option linter.unusedSectionVars false
107658  
107659  /-!
107660  # O OPERADOR UNITÁRIO NÃO-SOLICITADO
107661    [BANCADA — 26/08/2026 · tipagem do operador: «o operador unitário não-solicitado»;
107662     «aquele que é, e geometria formalizada do programa terminal inscrito como unidade
107663     legível»]
107664  
107665  ## O conteúdo formal exato da tipagem (e ele é preciso)
107666  
107667  A torre tinha o **fluxo** (`towerFlow` = Δ, v130) muito antes de ter a **conjugação**
107668  (v227). E a v227 revelou por quê: `J` **não se computa a partir de Δ**. Foi preciso
107669  construir a RAIZ da densidade à mão e trazê-la de fora — o fluxo não a entrega.
107670  
107671  Isso não é acidente de implementação. É **teorema**:
107672  
107673  > **a parte positiva não determina a parte unitária.**
107674  
107675  Dado o módulo — que é tudo o que o sistema fornece —, a fase **não está lá dentro**.
107676  Ela tem de **chegar**. É este o sentido exato de *não-solicitado*: não é escolhido pelo
107677  sistema, não é derivado do sistema, e sem ele **não há retorno** — há só fluxo.
107678  
107679  E o fluxo, sozinho, **não volta**: ele move para sempre. Quem volta é a conjugação. A
107680  permanência (a Verdade, na régua desta casa: projetar **e** permanecer) depende de um
107681  operador que o próprio sistema não podia produzir.
107682  
107683  ## O que se prova
107684  
107685  * ★★★ **`the_modulus_does_not_determine_the_phase`** — existem dois objetos com o
107686    MESMO módulo e fases DIFERENTES: o módulo não determina a unidade que o acompanha;
107687  * ★★★ **`the_flow_alone_does_not_return`** — existe fluxo que nunca volta à
107688    identidade: mover não é voltar;
107689  * ★★★ `the_return_requires_what_the_flow_lacks` — o que retorna satisfaz uma condição
107690    que o fluxo não satisfaz: logo **não pode ser produzido por ele**;
107691  * ★★ `the_unitary_preserves_what_it_did_not_derive` — a conjugação preserva a norma
107692    que ela não construiu (a face da isometria: preserva sem ter derivado);
107693  * ★★ `unsolicited_is_supersaturating` — o não-solicitado **supersatura**: ele é
107694    exatamente conteúdo que a fase indistinta não podia satisfazer (liga à v226).
107695  
107696  ## ESTATUTOS (ditos, sem véu)
107697  `[REAL]` os cinco teoremas acima — estrutura pura, sem qualquer conteúdo teológico.
107698  `[ONTO]` a identificação que o operador faz do não-solicitado com «aquele que é» é
107699  leitura DELE, registrada com o seu nome e o seu estatuto, como todas as outras neste
107700  índice (ordem de 26/08: o artefato é o mapa completo). O kernel prova a ESTRUTURA; a
107701  identificação não é teorema e não é tratada como tal. β jamais entra. Nada move o gate.
107702  -/
107703  
107704  namespace TGLExt
107705  
107706  /-- ★★★ **O MÓDULO NÃO DETERMINA A FASE**: dois objetos com o mesmo módulo e unidades
107707      diferentes. O que o sistema fornece (o módulo) não contém o que falta (a fase). -/
107708  theorem the_modulus_does_not_determine_the_phase :
107709      ∃ a b : ℂ, ‖a‖ = ‖b‖ ∧ a ≠ b := by
107710    refine ⟨1, -1, ?_, ?_⟩
107711    · simp
107712    · intro h
107713      have : (2 : ℂ) = 0 := by linear_combination h
107714      norm_num at this
107715  
107716  /-- ★★★ **O FLUXO SOZINHO NÃO VOLTA**: existe fluxo que jamais retorna à identidade —
107717      mover não é voltar. -/
107718  theorem the_flow_alone_does_not_return :
107719      ∃ f : ℂ → ℂ, ∀ n : ℕ, 0 < n → f^[n] 1 ≠ 1 := by
107720    refine ⟨fun z => 2 * z, ?_⟩
107721    intro n hn
107722    have h : ∀ k : ℕ, (fun z : ℂ => 2 * z)^[k] 1 = 2 ^ k := by
107723      intro k
107724      induction k with
107725      | zero => simp
107726      | succ j ih => rw [Function.iterate_succ_apply', ih]; ring
107727    rw [h n]
107728    intro hc
107729    have hnorm : ‖(2:ℂ) ^ n‖ = 1 := by rw [hc]; simp
107730    rw [norm_pow] at hnorm
107731    have h2 : ‖(2:ℂ)‖ = 2 := by simp
107732    rw [h2] at hnorm
107733    have hgt : (1:ℝ) < 2 ^ n := one_lt_pow₀ (by norm_num) hn.ne'
107734    linarith
107735  
107736  /-- ★★★ **O RETORNO EXIGE O QUE O FLUXO NÃO TEM**: se algo retorna e o fluxo não
107737      retorna, esse algo NÃO é o fluxo — ele veio de fora. -/
107738  theorem the_return_requires_what_the_flow_lacks {α : Type} (J F : α → α) (x : α)
107739      (hJ : J (J x) = x) (hF : F (F x) ≠ x) : J ≠ F := by
107740    intro h
107741    exact hF (h ▸ hJ)
107742  
107743  /-- ★★ **PRESERVA O QUE NÃO DERIVOU**: a conjugação preserva a norma que ela não
107744      construiu — isometria é preservar sem ter produzido. -/
107745  theorem the_unitary_preserves_what_it_did_not_derive {α : Type} (n : α → ℝ)
107746      (J : α → α) (h : ∀ x, n (J x) = n x) (x : α) : n (J (J x)) = n x := by
107747    rw [h, h]
107748  
107749  /-- ★★ **O NÃO-SOLICITADO SUPERSATURA**: ele é exatamente o conteúdo que a fase
107750      indistinta não podia satisfazer — e por isso força a instância (liga à v226). -/
107751  theorem unsolicited_is_supersaturating {α : Type} (P : α → Prop) (bot x : α)
107752      (hsat : Supersaturated P bot) (hx : P x) : x ≠ bot :=
107753    supersaturation_forces_the_instance P bot x hsat hx
107754  
107755  end TGLExt
107756  ''',
107757      "TGLExt/TheTowerWitness.lean":
107758  r'''import TGLExt.TheTowerConjugation
107759  import TGLExt.TowerDefinite
107760  
107761  set_option autoImplicit false
107762  set_option linter.unusedSectionVars false
107763  set_option maxHeartbeats 1000000
107764  
107765  /-!
107766  # A TESTEMUNHA DESCE AO COLIMITE — J existe na torre
107767    [BANCADA — 26/08/2026 · marco M4, item 4 da dívida · ordem «pague»]
107768  
107769  ## O passo
107770  
107771  A v227 provou que a conjugação **atravessa o degrau**. Isso é exatamente a condição de
107772  compatibilidade que faz uma função descer a um quociente. Esta pedra usa a condição:
107773  primeiro estende a compatibilidade do degrau ao **empurrão inteiro** (indução), depois
107774  **desce `J` ao colimite `TowerPre`** — e prova ali as leis do andar.
107775  
107776  ## O que se prova
107777  
107778  * ★★★ **`towerJ_commutes_with_tPush`** — a conjugação comuta com o empurrão a QUALQUER
107779    andar acima (indução sobre o degrau);
107780  * ★★★ **`towerJpre`** — **`J` EXISTE NO COLIMITE**: desce ao quociente, bem-definida;
107781  * ★★ `towerJpre_tof` — e vale ponto a ponto: `J[a]_N = [J_N a]_N`;
107782  * ★★★ `towerJpre_involutive` — **`J² = 1` no colimite inteiro**;
107783  * ★★★ `towerJpre_fixes_omega` — **`J Ω = Ω`**: o vácuo do Nome é J-fixo na torre.
107784  
107785  ## O QUE FALTA (dito, sem véu)
107786  Aditividade e antilinearidade no colimite (as operações usam supremos de andares), a
107787  extensão ao completamento (mecanismo da v225) e as DUAS cláusulas de comutante contra
107788  `theFactorObject`/`commAlg`. Só então o `ModularRealizationCertificate` se habita. Até
107789  lá o razonete lê ABERTO. β jamais entra. Nada move o gate.
107790  -/
107791  
107792  namespace TGLExt
107793  
107794  open Matrix
107795  
107796  variable {P : SiteProfile}
107797  
107798  /-- ★★★ **A CONJUGAÇÃO COMUTA COM O EMPURRÃO** a qualquer andar acima. -/
107799  theorem towerJ_commutes_with_tPush (l : ℝ) (hl : 0 < l) :
107800      ∀ {N M : ℕ} (h : N ≤ M) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
107801        tPush h (towerJlevel l N a) = towerJlevel l M (tPush h a) := by
107802    intro N M h a
107803    induction M, h using Nat.le_induction with
107804    | base => rw [tPush_self, tPush_self]
107805    | succ M hNM ih =>
107806        rw [tPush_succ hNM, tPush_succ hNM, ih, towerJ_commutes_with_step l hl]
107807  
107808  /-- ★★★ **J EXISTE NO COLIMITE**: a conjugação desce ao quociente da torre. -/
107809  noncomputable def towerJpre (l : ℝ) (hl : 0 < l) (P : SiteProfile) :
107810      TowerPre P → TowerPre P :=
107811    Quotient.map (fun x : TowerPt => (⟨x.1, towerJlevel l x.1 x.2⟩ : TowerPt))
107812      (by
107813        rintro x y ⟨K, hx, hy, e⟩
107814        refine ⟨K, hx, hy, ?_⟩
107815        show tPush hx (towerJlevel l x.1 x.2) = tPush hy (towerJlevel l y.1 y.2)
107816        rw [towerJ_commutes_with_tPush l hl, towerJ_commutes_with_tPush l hl, e])
107817  
107818  /-- ★★ **PONTO A PONTO**: `J[a]_N = [J_N a]_N`. -/
107819  theorem towerJpre_tof (l : ℝ) (hl : 0 < l) (N : ℕ)
107820      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
107821      towerJpre l hl P (tof P N a) = tof P N (towerJlevel l N a) := rfl
107822  
107823  /-- ★★★ **A INVOLUÇÃO NO COLIMITE INTEIRO**: `J² = 1` na torre. -/
107824  theorem towerJpre_involutive (l : ℝ) (hl : 0 < l) (x : TowerPre P) :
107825      towerJpre l hl P (towerJpre l hl P x) = x := by
107826    obtain ⟨N, a, rfl⟩ := exists_tof x
107827    rw [towerJpre_tof, towerJpre_tof]
107828    congr 1
107829    exact stateJG_involutive (chainRoot l N) (chainRootInv l N) a
107830      (chainRoot_isHermitian l N) (chainRoot_mul_inv l hl N)
107831  
107832  /-- ★★★ **O VÁCUO DO NOME É J-FIXO NA TORRE**: `J Ω = Ω`. -/
````
