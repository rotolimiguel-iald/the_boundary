<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 84 de 542 · reading edition, part 84 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 112.443 a 113.840 do um.py; bytes [6614452, 6684584) da fonte (o original exato desta faixa: `curl -L -r 6614452-6684583 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0083.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0085.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0084.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
112443  /-- [KERNEL] **A FACE α**: para todo α ∈ [0,1], q = √(1−α²) fecha 1 = q² + α².
112444      O outro terminal do MESMO 1. O valor de α segue EXTERNO
112445      (`ALPHA_IRREDUCIBILITY_V1`; a forma não fixa o valor — v306). -/
112446  theorem the_alpha_face (a : ℝ) (h0 : 0 ≤ a) (h1 : a ≤ 1) :
112447      (Real.sqrt (1 - a ^ 2)) ^ 2 + a ^ 2 = 1 := by
112448    have hnn : 0 ≤ 1 - a ^ 2 := by nlinarith
112449    rw [Real.sq_sqrt hnn]
112450    ring
112451  
112452  /-- [KERNEL] **A FORMA ADMITE TODO α** — a liberdade que torna o valor externo:
112453      para qualquer α ∈ (0,1) existe q > 0 com q² + α² = 1. É por isso que
112454      "TGL = α" nunca escorrega para "TGL deriva α". -/
112455  theorem the_form_admits_every_alpha (a : ℝ) (h0 : 0 < a) (h1 : a < 1) :
112456      ∃ q : ℝ, q ^ 2 + a ^ 2 = 1 ∧ 0 < q := by
112457    refine ⟨Real.sqrt (1 - a ^ 2), the_alpha_face a (le_of_lt h0) (le_of_lt h1), ?_⟩
112458    apply Real.sqrt_pos.mpr
112459    nlinarith
112460  
112461  /-! ## B — a falsidade categorial: de onde vem o FALSO de 1=0 -/
112462  
112463  /-- [KERNEL] ★★★★★ **A FALSIDADE É CATEGORIAL** — o teorema da frase do operador
112464      *"falso por categoria nominal"*: **1 = 0 vale EXATAMENTE na categoria
112465      colapsada** (Subsingleton — um nome só, todo x = todo y; a ausência de segundo
112466      nome é a própria DEFINIÇÃO do colapso, não teorema desta pedra). A igualdade
112467      não é falsa por decreto local; ela é verdadeira onde não há segundo nome — e
112468      falsa onde há. `[KNOWN mathlib: subsingleton_iff_zero_eq_one; a MulZeroOneClass
112469      é load-bearing — com Zero+One nus o ⟺ seria falso. O valor da pedra é a
112470      NOMEAÇÃO na linguagem da cunhagem.]` -/
112471  theorem the_falsity_is_categorial {R : Type*} [MulZeroOneClass R] :
112472      (1 : R) = 0 ↔ Subsingleton R := by
112473    constructor
112474    · intro h
112475      exact subsingleton_iff_zero_eq_one.mp h.symm
112476    · intro h
112477      exact (subsingleton_iff_zero_eq_one.mpr h).symm
112478  
112479  /-- [KERNEL] ★★ **NO COLAPSO, O ZERO SE CONTA COMO O ABSOLUTO**: 0 = 1 na
112480      categoria de um nome só. É ali — e SÓ ali — que a pretensão do zero é
112481      verdadeira: onde não existe mais ninguém para desmenti-la. (Corolário de um
112482      passo; mantido pelo NOME da cunhagem. A leitura "no infinito" é `[ONTO]`,
112483      declarada no cabeçalho, com a rota alternativa medida da casa apontada.) -/
112484  theorem in_the_collapse_zero_counts_as_the_absolute
112485      {R : Type*} [MulZeroOneClass R] [Subsingleton R] : (0 : R) = 1 :=
112486    Subsingleton.elim 0 1
112487  
112488  /-- [KERNEL] ★★ **A CATEGORIA DA CASA TEM NOMES**: ℂ não é colapsado —
112489      existe o segundo nome, e com ele o contraste e a projeção.
112490      `[KNOWN mathlib: Nontrivial ℂ.]` -/
112491  theorem the_house_refutes_the_collapse : ¬ Subsingleton ℂ := by
112492    intro h
112493    exact one_ne_zero (h.elim 1 0)
112494  
112495  /-- [KERNEL] ★★★★★ **O POLO NEGATIVO, DERIVADO ATRAVÉS DA CATEGORIA**:
112496      (1 = 0) ↔ False em ℂ — a prova PASSA por `the_falsity_is_categorial`:
112497      se 1 = 0 então a categoria colapsa, e a casa refuta o colapso. ⚠ O enunciado
112498      é proposicionalmente equivalente a `one_ne_zero` `[KNOWN]`; o conteúdo
112499      categorial é a ROTA da prova — e o fechamento a CONSOME (`.mp` em
112500      `tgl_closes_as_the_pair`). A segunda relação do par: **1 = 0 = FALSO,
112501      falso por categoria nominal.** -/
112502  theorem the_negative_pole_is_categorial : ((1 : ℂ) = 0) ↔ False :=
112503    iff_false_intro (fun h => the_house_refutes_the_collapse
112504      (the_falsity_is_categorial.mp h))
112505  
112506  /-! ## C — o zero nominal, pesado na balança da torre -/
112507  
112508  /-- [KERNEL] **O ZERO É NOMINAL** — as três faces num teorema só (fusão da
112509      auditoria de 01/09): auto-adjunto E idempotente (satisfaz a FORMA de uma
112510      projeção — "se conta"; a pretensão é sintaticamente perfeita) E projeta
112511      NADA (0·ξ = 0 — "sem projeção"). -/
112512  theorem the_zero_is_nominal :
112513      star (0 : TowerHilbert P →L[ℂ] TowerHilbert P) = 0 ∧
112514      (0 : TowerHilbert P →L[ℂ] TowerHilbert P) * 0 = 0 ∧
112515      ∀ ξ : TowerHilbert P, (0 : TowerHilbert P →L[ℂ] TowerHilbert P) ξ = 0 :=
112516    ⟨star_zero _, mul_zero 0, fun ξ => _root_.zero_apply ξ⟩
112517  
112518  /-- [KERNEL] **A BALANÇA PESA O ZERO**: ω(0) = 0 — o peso da pretensão. -/
112519  theorem omega_of_zero : omegaState P 0 = 0 := by
112520    unfold omegaState
112521    rw [_root_.zero_apply]
112522    exact inner_zero_right _
112523  
112524  /-- [KERNEL] ★★ **E O REFUTA COMO ABSOLUTO**: ω(0) ≠ 1 (corolário de um passo,
112525      mantido pelo nome). O contraste de gradiente negativo é a queda inteira,
112526      de ω(I) = 1 a ω(0) = 0 — e o custo geométrico de distinguir os dois é
112527      β = α·√e (o selo da casa). -/
112528  theorem omega_of_zero_ne_one : omegaState P 0 ≠ 1 := by
112529    rw [omega_of_zero]
112530    exact zero_ne_one
112531  
112532  /-! ## D — o fechamento: {[1=1=VERDADEIRO], [1=0=FALSO]} = TGL -/
112533  
112534  /-- [KERNEL] ★★★★★ **O PAR QUE FECHA A TGL** — a cunhagem do operador, medida:
112535  
112536      a metade positiva: ω(I) = 1 na torre E ((1=1) = True) — ⚠ a igualdade
112537      proposicional sozinha é fina (lição v248/v262: `True` por `trivial` não diz
112538      nada); o conteúdo viaja em ω(I) = 1, que é teorema com objeto.
112539  
112540      a metade negativa: ω(0) = 0 na torre E ((1=0) = False) — provada AQUI pela
112541      rota categorial (`the_negative_pole_is_categorial.mp`: o coração da pedra
112542      tem consumidor). O conteúdo do par é o CONTRASTE.
112543  
112544      {[1=1=VERDADEIRO], [1=0=FALSO]} = TGL — com "= TGL" no estatuto `[ONTO]`
112545      do cabeçalho: a leitura da arquitetura, nunca um teorema disfarçado. -/
112546  theorem tgl_closes_as_the_pair :
112547      (omegaState P 1 = 1 ∧ (((1 : ℂ) = 1) = True)) ∧
112548      (omegaState P 0 = 0 ∧ (((1 : ℂ) = 0) = False)) :=
112549    ⟨⟨omega_of_one P, eq_true rfl⟩,
112550     ⟨omega_of_zero P, eq_false the_negative_pole_is_categorial.mp⟩⟩
112551  
112552  end
112553  
112554  end TGLExt
112555  ''',
112556      "TGLExt/TheImportedExpectation.lean":
112557  r'''import TGLExt.TheOathOnTheTower
112558  
112559  set_option autoImplicit false
112560  set_option linter.unusedSectionVars false
112561  set_option linter.unusedVariables false
112562  set_option maxHeartbeats 1000000
112563  
112564  /-!
112565  # A ESPERANÇA IMPORTADA — Takesaki como `[KNOWN]`, e a relatividade modular
112566    [TGLExt — v309; casa "Nós" (01/09/2026)]
112567  
112568  ## A ordem do operador (01/09/2026)
112569  
112570  > *"Sim, vamos terminar, importar a esperança sobre o centralizador, porque isto é o
112571  > mecanismo de ligação; a esperança entra por testemunho externo canônico; importar o
112572  > dicionário é condição sine qua non para a relatividade modular, porque é ela que
112573  > relaciona signo e referente."*
112574  
112575  E a regra que autoriza (27/08): *"levar como `[KNOWN]` não é falta de prova, é usar
112576  prova emprestada; não preciso pagar o preço de nada que já foi pago antes de mim."*
112577  
112578  ## O que se importa, dito por inteiro (o DICIONÁRIO, não só um lema)
112579  
112580  O testemunho canônico é **Takesaki (1972)**: para uma álgebra de von Neumann M com
112581  estado fiel normal ω, existe esperança condicional E ω-preservante sobre uma
112582  subálgebra exatamente quando ela é invariante pelo grupo modular σ^ω — e o
112583  **centralizador M_ω é sempre invariante** (é a álgebra de pontos fixos de σ^ω), logo
112584  a esperança sobre ele **existe e é única**.
112585  
112586  ⚠ **A honestidade do dicionário**: esta torre NÃO construiu σ^ω (a parede analítica
112587  `[OPEN, ANALÍTICO]` segue de pé). O nosso `omegaCentralizer` é o SIGNO livre-de-fluxo
112588  ({A ∈ M : ω(AB) = ω(BA)}); o REFERENTE clássico é a álgebra de pontos fixos do fluxo
112589  modular. **A identificação signo ≡ referente é PARTE do testemunho importado** — é o
112590  dicionário que relaciona os dois, exatamente como a ordem diz. Por isso o campo
112591  importado é a existência do contrato `ExpectationInput` JÁ NA NOSSA FORMA: quem
112592  traduz do referente (Takesaki) para o signo (a torre) é a literatura, e a tradução
112593  fica declarada aqui, não disfarçada.
112594  
112595  ## A ponte MEDIDA: as TRÊS hipóteses do teorema caem em casa
112596  
112597  | hipótese de Takesaki | teorema da casa |
112598  |---|---|
112599  | Ω é **cíclico** para M | `factor_omega_cyclic` |
112600  | ω é **fiel** (Ω separante) | `factor_omega_separating` (Reeh–Schlieder) |
112601  | ω normal: a **consequência WOT-sequencial** | `omegaState_seqWOT` (a que sobrevive; só o traço morre) |
112602  
112603  ⚠ **A face (iii) no tamanho exato do que mede**: `SeqWOTContinuous` é condição
112604  NECESSÁRIA da normalidade, não equivalente (`NoNormalTrace` §A declara a direção);
112605  a normalidade σ-fraca plena do estado vetorial é `[KNOWN, padrão para estados
112606  vetoriais]` e entra pelo dicionário importado, como a identificação signo≡referente.
112607  Duas hipóteses caem inteiras em casa; da terceira, a casa prova a consequência —
112608  e o buraco fica dito, nunca disfarçado.
112609  
112610  E a estrutura é **equivalente** ao campo importado
112611  (`the_testimony_is_exactly_the_conclusion`) — empacotada num `↔` único, onde a
112612  v274 tinha as duas direções em teoremas separados. Uma dívida, não uma lista.
112613  
112614  ## O que a pedra devolve (o pagamento da importação)
112615  
112616  * `theReading` — a LEITURA: o E do testemunho. E ela é **independente da testemunha
112617    escolhida** (`the_reading_is_witness_independent`, pela unicidade DA CASA, v308):
112618    qualquer signo lê o mesmo referente **sobre M** — fora de M o valor é da escolha
112619    e NENHUM teorema desta árvore o consome.
112620  * `the_reading_preserves_omega` — ω(E A) = ω(A), DERIVADO do contrato (1 está no
112621    centralizador; ortogonalidade com B = 1), não decretado.
112622  * ⚠ o contrato pede MENOS que Takesaki (sem linearidade, positividade, normalidade
112623    de E, bimódulo): quem precisar delas fortalece o contrato e re-importa — nunca
112624    as deriva por decreto.
112625  * `the_reading_fixes_the_code` — Verbo(Nome) = Nome: sobre o centralizador a leitura
112626    não acrescenta nada.
112627  * ★★★★★ `the_modular_relativity` — **A RELATIVIDADE MODULAR**: dado o testemunho,
112628    para TODO horizonte ω-invariante, `Ad(U) ∘ E = E ∘ Ad(U)` sobre M. A leitura
112629    comuta com a mudança de horizonte — o levantamento do Lema 3, com o único
112630    antecedente restante sendo o axioma ω(I)=1 lido no horizonte.
112631  
112632  ## A disciplina do modo IMPORTADO
112633  
112634  * a bandeira é **`gpi_`**, jamais `gpf_` — importar não acende preço pago;
112635  * `the_expectation_hypotheses_alone_are_equivalent_to_true` — as três hipóteses
112636    sozinhas são equivalentes a `True`, logo não decidem nada: **o que paga é o campo
112637    importado, e só ele** (o dente da v274, reforjado aqui);
112638  * nomes novos, sem colisão: `discharge_by_import` (v253) e
112639    `discharge_the_clause_by_import` (v274) JÁ EXISTEM — o daqui é
112640    `the_expectation_exists_by_import`;
112641  * o Lema 3 NÃO é declarado resolvido por esta pedra: o levantamento fica
112642    incondicional **módulo o axioma**, no modo IMPORTADO — e o gate não se move.
112643  
112644  β jamais literal. Sem sorry, sem axiom.
112645  -/
112646  
112647  namespace TGLExt
112648  
112649  noncomputable section
112650  
112651  /-! ## A — a estrutura: três hipóteses da casa e uma conclusão importada -/
112652  
112653  /-- **[IMPORTED]** O testemunho de Takesaki para o par `(M, ω)` desta torre.
112654  
112655      Os campos `cyclic`, `separating` e `normal` são **hipóteses do teorema importado
112656      que esta árvore JÁ PROVA** — entram como campos para que a ponte seja **medida**,
112657      não presumida.
112658  
112659      O campo `expectation` é a **CONCLUSÃO IMPORTADA** `[KNOWN, Takesaki 1972]`: a
112660      existência da esperança condicional ω-preservante sobre o centralizador, já
112661      traduzida à nossa forma (`ExpectationInput`, v308). A tradução referente→signo
112662      (pontos fixos de σ^ω → forma livre-de-fluxo) é parte do que se importa. -/
112663  structure TakesakiInput (P : SiteProfile) : Prop where
112664    /-- (i) Ω é CÍCLICO para o fator — cf. `factor_omega_cyclic`. -/
112665    cyclic : Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
112666      (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
112667    /-- (ii) ω é FIEL (Ω separante) — cf. `factor_omega_separating`. -/
112668    separating : ∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
112669      A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0
112670    /-- (iii) a CONSEQUÊNCIA WOT-sequencial da normalidade — cf. `omegaState_seqWOT`.
112671        ⚠ Necessária, não equivalente: a normalidade σ-fraca plena é parte do
112672        dicionário importado `[KNOWN]`. -/
112673    normal : SeqWOTContinuous (theFactorObject P) (omegaState P)
112674    /-- (iv) ⚠ **A CONCLUSÃO IMPORTADA** `[KNOWN]`: existe o contrato da esperança
112675        sobre o centralizador. **É o ÚNICO campo que esta árvore não prova.** -/
112676    expectation : Nonempty (ExpectationInput P)
112677  
112678  /-! ## B — a ponte MEDIDA: as três hipóteses caem em casa -/
112679  
112680  /-- [KERNEL] ★★★★★ **A PONTE DESCARREGADA EM CASA, no tamanho exato**: ciclicidade
112681      e fidelidade inteiras; da normalidade, a consequência WOT-sequencial
112682      (`omegaState_seqWOT`). A normalidade σ-fraca plena viaja no dicionário
112683      `[KNOWN]`, declarada — o que se pede ao mundo é a conclusão e o dicionário
112684      que a traduz, e nada além. -/
112685  theorem the_expectation_hypotheses_are_discharged_in_house (P : SiteProfile) :
112686      Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
112687          (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
112688      ∧ (∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
112689          A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0)
112690      ∧ SeqWOTContinuous (theFactorObject P) (omegaState P) :=
112691    ⟨factor_omega_cyclic, fun _ hA h0 => factor_omega_separating hA h0,
112692      omegaState_seqWOT P⟩
112693  
112694  /-- [KERNEL] ★★★★★ **A ESTRUTURA É EXATAMENTE A CONCLUSÃO** — um `↔` único, onde
112695      a v274 tinha as duas direções em teoremas separados: o testemunho **não é uma
112696      lista de dívidas**, é **uma** dívida, com três testemunhas já pagas em volta. -/
112697  theorem the_testimony_is_exactly_the_conclusion (P : SiteProfile) :
112698      TakesakiInput P ↔ Nonempty (ExpectationInput P) := by
112699    constructor
112700    · intro I
112701      exact I.expectation
112702    · intro h
112703      exact { cyclic := factor_omega_cyclic
112704              separating := fun _ hA h0 => factor_omega_separating hA h0
112705              normal := omegaState_seqWOT P
112706              expectation := h }
112707  
112708  /-- [KERNEL] ⚠ ★★★★★ **AS HIPÓTESES SOZINHAS SÃO EQUIVALENTES A `True`** — e por
112709      isso não decidem nada. O dente da v274, reforjado: um `↔ True` **derivado dos
112710      teoremas** diz algo; um `True` provado por `trivial` não diz nada. **O que paga
112711      é o campo importado, e só ele.** -/
112712  theorem the_expectation_hypotheses_alone_are_equivalent_to_true (P : SiteProfile) :
112713      (Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
112714          (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
112715        ∧ (∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
112716            A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0)
112717        ∧ SeqWOTContinuous (theFactorObject P) (omegaState P)) ↔ True := by
112718    constructor
112719    · intro _
112720      trivial
112721    · intro _
112722      exact the_expectation_hypotheses_are_discharged_in_house P
112723  
112724  /-! ## C — a descarga e a leitura -/
112725  
112726  /-- [KERNEL, modo IMPORTADO] **A DESCARGA POR IMPORTAÇÃO**: com o testemunho, o
112727      contrato da esperança está habitado. -/
112728  theorem the_expectation_exists_by_import {P : SiteProfile} (I : TakesakiInput P) :
112729      Nonempty (ExpectationInput P) :=
112730    I.expectation
112731  
112732  /-- **A LEITURA** — o E do testemunho (via escolha; a independência da escolha
112733      SOBRE M é teorema logo abaixo: qualquer signo lê o mesmo referente). ⚠ Fora
112734      de M o valor é livre e nenhum teorema desta árvore o lê. -/
112735  def theReading {P : SiteProfile} (I : TakesakiInput P) :
112736      (TowerHilbert P →L[ℂ] TowerHilbert P) → (TowerHilbert P →L[ℂ] TowerHilbert P) :=
112737    I.expectation.some.E
112738  
112739  /-- [KERNEL, modo IMPORTADO] ★★★★ **O SIGNO DETERMINA O REFERENTE**: a leitura
112740      independe da testemunha escolhida — QUALQUER contrato lê o mesmo valor sobre M,
112741      pela unicidade DA CASA (`the_expectation_is_unique`, v308, paga pela separância).
112742      É isto que faz de `theReading` uma função da teoria, não da escolha. -/
112743  theorem the_reading_is_witness_independent {P : SiteProfile} (I : TakesakiInput P)
112744      (J : ExpectationInput P) :
112745      ∀ A ∈ theFactorObject P, J.E A = theReading I A :=
112746    the_expectation_is_unique J I.expectation.some
112747  
112748  /-- [KERNEL, modo IMPORTADO] **Verbo(Nome) = Nome**: sobre o centralizador, a
112749      leitura não acrescenta nada — extrai o que já está. -/
112750  theorem the_reading_fixes_the_code {P : SiteProfile} (I : TakesakiInput P) :
112751      ∀ A ∈ omegaCentralizer P, theReading I A = A :=
112752    I.expectation.some.fixes
112753  
112754  /-- [KERNEL, modo IMPORTADO] **A LEITURA PRESERVA ω** — derivado do contrato, não
112755      decretado: 1 está no centralizador, e a ortogonalidade com B = 1 dá
112756      ω(A − E A) = 0. Fecha o vão entre a palavra "ω-preservante" e a medida. -/
112757  theorem the_reading_preserves_omega {P : SiteProfile} (I : TakesakiInput P) :
112758      ∀ A ∈ theFactorObject P, omegaState P (theReading I A) = omegaState P A := by
112759    intro A hA
112760    have h1 : (1 : TowerHilbert P →L[ℂ] TowerHilbert P) ∈ omegaCentralizer P := by
112761      refine ⟨one_mem _, ?_⟩
112762      intro B hB
112763      rw [one_mul, mul_one]
112764    have horto := I.expectation.some.ortho A hA 1 h1
112765    rw [star_one, one_mul, omegaState_sub] at horto
112766    exact (sub_eq_zero.mp horto).symm
112767  
112768  /-! ## D — A RELATIVIDADE MODULAR (o pagamento da importação) -/
112769  
112770  /-- [KERNEL, modo IMPORTADO] ★★★★★ **A RELATIVIDADE MODULAR** — a ordem do
112771      operador, cumprida: *"importar o dicionário é condição sine qua non para a
112772      relatividade modular, porque é ela que relaciona signo e referente."*
112773  
112774      Dado o testemunho, para TODO horizonte ω-invariante da torre,
112775      `Ad(U) ∘ E = E ∘ Ad(U)` sobre M: **a leitura comuta com a mudança de
112776      horizonte**. É o levantamento do Lema 3 no contínuo, no modo IMPORTADO — e o
112777      único antecedente que resta é o axioma ω(I)=1 lido no horizonte
112778      (`TowerHorizon.preserves`). O Lema 3 NÃO é declarado resolvido: o modo fica
112779      dito, e o gate não se move. -/
112780  theorem the_modular_relativity {P : SiteProfile} (I : TakesakiInput P)
112781      (h : TowerHorizon P) :
112782      ∀ A ∈ theFactorObject P, adT h (theReading I A) = theReading I (adT h A) :=
112783    the_lift_on_the_tower I.expectation.some h
112784  
112785  end
112786  
112787  end TGLExt
112788  ''',
112789      "TGLExt/TheOathOnTheTower.lean":
112790  r'''import TGLExt.TheDischargedOath
112791  import TGLExt.TheImportedCommutation
112792  import TGLExt.NoNormalTrace
112793  
112794  set_option autoImplicit false
112795  set_option linter.unusedSectionVars false
112796  set_option maxHeartbeats 1000000
112797  
112798  /-!
112799  # O JURAMENTO NA TORRE — o centralizador de ω, livre de fluxo, e o levantamento no contínuo
112800    [TGLExt — v308; casa "Nós" (31/08/2026)]
112801  
112802  ## A ORDEM ("vamos enfrentar o que resta do lema 3") E O QUE O CÉTICO MEDIU
112803  
112804  A rota ingênua — transportar o CÓDIGO DIAGONAL da v307 à torre — está **REFUTADA, e a
112805  refutação é teorema desta pedra** (`the_diagonal_does_not_survive_degeneracy`): os pesos
112806  da torre COLIDEM a partir do andar 2 (o produto de Kronecker degenera: (1/3)·w·(2/3) =
112807  (2/3)·w·(1/3)), e num bloco degenerado uma rotação preserva o estado e tira a diagonal
112808  de si. É a anatomia da rota morta 25: *o código diagonal não é função espectral do
112809  gerador*.
112810  
112811  **O objeto certo do contínuo é o CENTRALIZADOR DE ω EM FORMA LIVRE-DE-FLUXO**
112812  (`omegaCentralizer`): definível com `omegaState` apenas — sem S, sem Δ, sem σ_t —
112813  contornando por inteiro a parede analítica nomeada em `TheModularRelations.lean`
112814  (`[OPEN, ANALÍTICO]`: S fechável / Δ auto-adjunto não sobem por continuidade).
112815  
112816  ## O QUE ESTA PEDRA PROVA (tudo em casa, sem importação)
112817  
112818  * `conj_commutant_of_biinverse` — a generalização não-involutiva que faltava;
112819  * `TowerHorizon` — o horizonte da torre TIPADO com os TRÊS campos que o contínuo exige
112820    (unitário + normaliza M + preserva ω): na face finita M era tudo e a normalização era
112821    grátis; aqui ela é a diferença honesta, e fica dita;
112822  * os quatro transportes do horizonte (`adT_mul`/`adT_sub`/`adT_star`/cancelamentos) —
112823    a disciplina que faz todo o resto colapsar em álgebra de uma linha;
112824  * ★★★ `horizon_preserves_centralizer` / `horizon_centralizer_eq` — **o juramento na
112825    torre**: todo horizonte ω-invariante preserva o centralizador de ω — TEOREMA;
112826  * `the_centralizer_is_seq_closed` — o fecho não é postulado: sob ω normal (teorema da
112827    casa: `omegaState_seqWOT`), o centralizador fecha sob limites WOT sequenciais;
112828  * ★★ `the_diagonal_does_not_survive_degeneracy` — a refutação tipada do transporte
112829    ingênuo (o presente do cético das rotas mortas; rotação racional 3-4-5);
112830  * `ExpectationInput` — o contrato da esperança de Takesaki no molde do
112831    `CommutationInput` (v282): o TIPO antes do habitante;
112832  * ★★★ `the_expectation_is_unique` — a unicidade É DA CASA: ω(A†A) = ‖AΩ‖², definido
112833    porque ω é separante — o papel do `frob_self_definite` da v143, pago no contínuo;
112834  * ★★★★★ `the_lift_on_the_tower` — **A IMPLICAÇÃO DO LEMA 3 NO CONTÍNUO**: contrato da
112835    esperança + horizonte ω-invariante ⟹ Ad(U)∘E = E∘Ad(U) sobre M.
112836  
112837  ## A CONTABILIDADE HONESTA (a régua, sem desconto)
112838  
112839  O que resta do Lema 3 no contínuo, DEPOIS desta pedra, são exatamente DOIS itens:
112840  (1) o campo importável do `ExpectationInput` — a existência da esperança de Takesaki
112841      sobre o centralizador [KNOWN, Takesaki 1972; importável no padrão gpi_, com as
112842      hipóteses da casa provadas: Ω cíclico, ω separante, ω normal];
112843  (2) a ω-invariância do horizonte físico — o axioma ω(I)=1 lido no horizonte.
112844  NÃO se declara o Lema 3 resolvido; o gate NÃO se move; nenhum `qgf_*` é tocado; β
112845  jamais literal. `TheDischargedOath` (face) e `GlobalLiftConditional` (v143) ficam
112846  INTACTAS; esta pedra é o degrau do contínuo que as consome. ⚠ Homônimos vedados:
112847  `towerFlow` é POR ANDAR (tipo matricial), não fluxo da torre; o `commutantSet` desta
112848  família é o de `[Ring A]` — nunca o de `Module.End` da face finita; "código" aqui é
112849  conjunto de OPERADORES, não o submódulo de VETORES da v307.
112850  -/
112851  
112852  namespace TGLExt
112853  
112854  open Matrix
112855  
112856  noncomputable section
112857  
112858  /-! ## A — a generalização não-involutiva: bijeção multiplicativa move comutantes -/
112859  
112860  /-- [KERNEL] Φ multiplicativa com inversa bilateral Ψ leva comutante em comutante.
112861      A `conj_commutant` da casa pedia involução; a matemática pede só a bijeção. -/
112862  theorem conj_commutant_of_biinverse {A : Type} [Ring A] (Φ Ψ : A → A)
112863      (hmul : ∀ x y, Φ (x * y) = Φ x * Φ y)
112864      (hΨΦ : ∀ x, Ψ (Φ x) = x) (hΦΨ : ∀ x, Φ (Ψ x) = x) (S : Set A) :
112865      Φ '' commutantSet S = commutantSet (Φ '' S) := by
112866    ext y
112867    constructor
112868    · rintro ⟨x, hx, rfl⟩ s ⟨t, ht, rfl⟩
112869      rw [← hmul, ← hmul, hx t ht]
112870    · intro hy
112871      refine ⟨Ψ y, ?_, hΦΨ y⟩
112872      intro s hs
112873      have hinj : Function.Injective Φ := Function.LeftInverse.injective hΨΦ
112874      apply hinj
112875      rw [hmul, hmul, hΦΨ]
112876      exact hy (Φ s) ⟨s, hs, rfl⟩
112877  
112878  /-! ## B — os objetos do contínuo: o centralizador livre-de-fluxo e o horizonte -/
112879  
112880  variable (P : SiteProfile)
112881  
112882  /-- **O CENTRALIZADOR DE ω, LIVRE DE FLUXO** — o código do contínuo. -/
112883  def omegaCentralizer : Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
112884    {A | A ∈ theFactorObject P ∧
112885         ∀ B ∈ theFactorObject P,
112886           omegaState P (A * B) = omegaState P (B * A)}
112887  
112888  /-- **O HORIZONTE DA TORRE**, com os TRÊS campos que o contínuo exige. -/
112889  structure TowerHorizon where
112890    U : TowerHilbert P →L[ℂ] TowerHilbert P
112891    unitary_left : star U * U = 1
112892    unitary_right : U * star U = 1
112893    normalizes : ∀ A ∈ theFactorObject P, U * A * star U ∈ theFactorObject P
112894    normalizes_inv : ∀ A ∈ theFactorObject P, star U * A * U ∈ theFactorObject P
112895    preserves : ∀ A ∈ theFactorObject P,
112896      omegaState P (U * A * star U) = omegaState P A
112897  
112898  variable {P}
112899  
112900  /-- a conjugação pelo horizonte. -/
112901  def adT (h : TowerHorizon P) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
112902      TowerHilbert P →L[ℂ] TowerHilbert P := h.U * A * star h.U
112903  
112904  /-- a conjugação inversa, em forma explícita. -/
112905  def adTinv (h : TowerHorizon P) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
112906      TowerHilbert P →L[ℂ] TowerHilbert P := star h.U * A * h.U
112907  
112908  /-! ## B' — os quatro transportes (a disciplina que colapsa todo o resto) -/
112909  
112910  theorem adT_mul (h : TowerHorizon P)
112911      (X Y : TowerHilbert P →L[ℂ] TowerHilbert P) :
112912      adT h (X * Y) = adT h X * adT h Y := by
112913    unfold adT
112914    simp only [mul_assoc]
112915    rw [← mul_assoc (star h.U) h.U, h.unitary_left, one_mul]
112916  
112917  theorem adT_sub (h : TowerHorizon P)
112918      (X Y : TowerHilbert P →L[ℂ] TowerHilbert P) :
112919      adT h (X - Y) = adT h X - adT h Y := by
112920    unfold adT
112921    rw [mul_sub, sub_mul]
112922  
112923  theorem adT_star (h : TowerHorizon P)
112924      (X : TowerHilbert P →L[ℂ] TowerHilbert P) :
112925      adT h (star X) = star (adT h X) := by
112926    unfold adT
112927    rw [star_mul, star_mul, star_star, mul_assoc]
112928  
112929  theorem adT_adTinv (h : TowerHorizon P)
112930      (X : TowerHilbert P →L[ℂ] TowerHilbert P) :
112931      adT h (adTinv h X) = X := by
112932    unfold adT adTinv
112933    simp only [mul_assoc]
112934    rw [← mul_assoc (star h.U) X, ← mul_assoc h.U (star h.U * X)]
112935    rw [← mul_assoc h.U (star h.U), h.unitary_right, one_mul, mul_one]
112936  
112937  theorem adTinv_adT (h : TowerHorizon P)
112938      (X : TowerHilbert P →L[ℂ] TowerHilbert P) :
112939      adTinv h (adT h X) = X := by
112940    unfold adT adTinv
112941    simp only [mul_assoc]
112942    rw [← mul_assoc h.U X, ← mul_assoc (star h.U) (h.U * X)]
112943    rw [← mul_assoc (star h.U) h.U, h.unitary_left, one_mul, mul_one]
112944  
112945  theorem adTinv_mem (h : TowerHorizon P)
112946      {X : TowerHilbert P →L[ℂ] TowerHilbert P} (hX : X ∈ theFactorObject P) :
112947      adTinv h X ∈ theFactorObject P := h.normalizes_inv X hX
112948  
112949  theorem adT_mem (h : TowerHorizon P)
112950      {X : TowerHilbert P →L[ℂ] TowerHilbert P} (hX : X ∈ theFactorObject P) :
112951      adT h X ∈ theFactorObject P := h.normalizes X hX
112952  
112953  /-- ω(adT X) = ω(X) sobre M (o campo `preserves`, na notação do transporte). -/
112954  theorem omega_adT (h : TowerHorizon P)
112955      {X : TowerHilbert P →L[ℂ] TowerHilbert P} (hX : X ∈ theFactorObject P) :
112956      omegaState P (adT h X) = omegaState P X := h.preserves X hX
112957  
112958  /-! ## C — O JURAMENTO NA TORRE: o horizonte preserva o centralizador -/
112959  
112960  /-- [KERNEL] ★★★ **O JURAMENTO NA TORRE**: todo horizonte ω-invariante leva o
112961      centralizador de ω em si mesmo. Álgebra de estado pura — nenhum fluxo, nenhum
112962      Δ, nenhum juramento. -/
112963  theorem horizon_preserves_centralizer (h : TowerHorizon P) :
112964      ∀ A ∈ omegaCentralizer P, adT h A ∈ omegaCentralizer P := by
112965    rintro A ⟨hAM, hAc⟩
112966    refine ⟨adT_mem h hAM, ?_⟩
112967    intro B hBM
112968    have hB'M : adTinv h B ∈ theFactorObject P := adTinv_mem h hBM
112969    have hBB : B = adT h (adTinv h B) := (adT_adTinv h B).symm
112970    rw [hBB, ← adT_mul, ← adT_mul]
112971    rw [omega_adT h (mul_mem hAM hB'M), omega_adT h (mul_mem hB'M hAM)]
112972    exact hAc _ hB'M
112973  
112974  /-- o horizonte inverso (a volta é horizonte também — derivado). -/
112975  def TowerHorizon.inv (h : TowerHorizon P) : TowerHorizon P where
112976    U := star h.U
112977    unitary_left := by rw [star_star]; exact h.unitary_right
112978    unitary_right := by rw [star_star]; exact h.unitary_left
112979    normalizes := by
112980      intro A hA
112981      rw [star_star]
112982      exact h.normalizes_inv A hA
112983    normalizes_inv := by
112984      intro A hA
112985      rw [star_star]
112986      exact h.normalizes A hA
112987    preserves := by
112988      intro A hA
112989      rw [star_star]
112990      have hmem : star h.U * A * h.U ∈ theFactorObject P := h.normalizes_inv A hA
112991      have hstep := h.preserves (star h.U * A * h.U) hmem
112992      have hred : h.U * (star h.U * A * h.U) * star h.U = A := by
112993        show adT h (adTinv h A) = A
112994        exact adT_adTinv h A
112995      rw [hred] at hstep
112996      exact hstep.symm
112997  
112998  /-- a inversa em termos do horizonte inverso: adT (h.inv) = adTinv h. -/
112999  theorem adT_inv_eq (h : TowerHorizon P)
113000      (X : TowerHilbert P →L[ℂ] TowerHilbert P) :
113001      adT h.inv X = adTinv h X := by
113002    unfold adT adTinv TowerHorizon.inv
113003    rw [star_star]
113004  
113005  /-- [KERNEL] ★★★ a igualdade de imagem: Ad(U) '' (centralizador) = centralizador. -/
113006  theorem horizon_centralizer_eq (h : TowerHorizon P) :
113007      adT h '' omegaCentralizer P = omegaCentralizer P := by
113008    apply Set.Subset.antisymm
113009    · rintro _ ⟨A, hA, rfl⟩
113010      exact horizon_preserves_centralizer h A hA
113011    · intro A hA
113012      refine ⟨adTinv h A, ?_, adT_adTinv h A⟩
113013      have := horizon_preserves_centralizer h.inv A hA
113014      rwa [adT_inv_eq] at this
113015  
113016  /-! ## D — o fecho: o centralizador é sequencialmente fechado quando ω é normal -/
113017  
113018  /-- [KERNEL] ★★ **O FECHO NÃO É POSTULADO**: sob ω normal (SeqWOT — teorema da casa
113019      para o perfil da assinatura), o centralizador fecha sob limites WOT sequenciais
113020      limitados dentro de M. -/
113021  theorem the_centralizer_is_seq_closed
113022      (hω : SeqWOTContinuous (theFactorObject P) (omegaState P))
113023      (T : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
113024      (Tinf : TowerHilbert P →L[ℂ] TowerHilbert P) (C : ℝ)
113025      (hmem : ∀ k, T k ∈ omegaCentralizer P)
113026      (hinf : Tinf ∈ theFactorObject P)
113027      (hbd : ∀ k, ‖T k‖ ≤ C)
113028      (hwot : ∀ ξ η : TowerHilbert P,
113029        Filter.Tendsto (fun k => (inner ℂ ξ (T k η) : ℂ))
113030          Filter.atTop (nhds (inner ℂ ξ (Tinf η)))) :
113031      Tinf ∈ omegaCentralizer P := by
113032    refine ⟨hinf, ?_⟩
113033    intro B hBM
113034    have hTkM : ∀ k, T k ∈ theFactorObject P := fun k => (hmem k).1
113035    have h1 : Filter.Tendsto (fun k => omegaState P (T k * B))
113036        Filter.atTop (nhds (omegaState P (Tinf * B))) := by
113037      apply hω (fun k => T k * B) (Tinf * B) (C * ‖B‖)
113038      · exact fun k => mul_mem (hTkM k) hBM
113039      · exact mul_mem hinf hBM
113040      · intro k
113041        calc ‖T k * B‖ ≤ ‖T k‖ * ‖B‖ := ContinuousLinearMap.opNorm_comp_le _ _
113042          _ ≤ C * ‖B‖ := by
113043              have hk := hbd k
113044              have hB : (0:ℝ) ≤ ‖B‖ := norm_nonneg _
113045              nlinarith
113046      · intro ξ η
113047        exact hwot ξ (B η)
113048    have h2 : Filter.Tendsto (fun k => omegaState P (B * T k))
113049        Filter.atTop (nhds (omegaState P (B * Tinf))) := by
113050      apply hω (fun k => B * T k) (B * Tinf) (‖B‖ * C)
113051      · exact fun k => mul_mem hBM (hTkM k)
113052      · exact mul_mem hBM hinf
113053      · intro k
113054        calc ‖B * T k‖ ≤ ‖B‖ * ‖T k‖ := ContinuousLinearMap.opNorm_comp_le _ _
113055          _ ≤ ‖B‖ * C := by
113056              have hk := hbd k
113057              have hB : (0:ℝ) ≤ ‖B‖ := norm_nonneg _
113058              nlinarith
113059      · intro ξ η
113060        have hadj : ∀ (S : TowerHilbert P →L[ℂ] TowerHilbert P),
113061            (inner ℂ ξ ((B * S) η) : ℂ)
113062              = inner ℂ (ContinuousLinearMap.adjoint B ξ) (S η) := by
113063          intro S
113064          rw [show (B * S) η = B (S η) from rfl]
113065          rw [ContinuousLinearMap.adjoint_inner_left]
113066        simp only [hadj]
113067        exact hwot (ContinuousLinearMap.adjoint B ξ) η
113068    have heq : (fun k => omegaState P (T k * B))
113069        = (fun k => omegaState P (B * T k)) := by
113070      funext k
113071      exact (hmem k).2 B hBM
113072    rw [heq] at h1
113073    exact tendsto_nhds_unique h1 h2
113074  
113075  /-! ## E — a refutação tipada: a diagonal NÃO sobrevive à degenerescência -/
113076  
113077  /-- [KERNEL] ★★ **A REFUTAÇÃO DO TRANSPORTE INGÊNUO** (o presente do cético das
113078      rotas mortas): com pesos DEGENERADOS — exatamente o que o produto de Kronecker
113079      da torre produz do andar 2 em diante — a rotação racional 3-4-5 preserva o
113080      estado e TIRA a diagonal de si. O código diagonal não é o código do contínuo;
113081      o centralizador de ω é. -/
113082  theorem the_diagonal_does_not_survive_degeneracy :
113083      ∃ V : Matrix (Fin 2) (Fin 2) ℂ,
113084        Vᴴ * V = 1 ∧
113085        V * rhoD (fun _ => (1 : ℝ) / 2) * Vᴴ = rhoD (fun _ => (1 : ℝ) / 2) ∧
113086        adU V (Matrix.diagonal ![1, 0]) ∉ diagCode (n := Fin 2) := by
113087    classical
113088    refine ⟨!![(3:ℂ)/5, -(4:ℂ)/5; (4:ℂ)/5, (3:ℂ)/5], ?_, ?_, ?_⟩
113089    · ext i j
113090      fin_cases i <;> fin_cases j <;>
113091        simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply,
113092              Matrix.one_apply] <;>
113093        norm_num [Complex.conj_ofNat]
113094    · have hrho : rhoD (fun _ => (1 : ℝ) / 2)
113095          = ((1:ℂ)/2) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
113096        unfold rhoD
113097        ext i j
113098        by_cases hij : i = j
113099        · subst hij
113100          simp [Matrix.diagonal_apply_eq, Matrix.one_apply_eq, Matrix.smul_apply]
113101        · simp [Matrix.diagonal_apply_ne _ hij, Matrix.one_apply_ne hij,
113102                Matrix.smul_apply]
113103      rw [hrho, Matrix.mul_smul, Matrix.smul_mul, mul_one]
113104      congr 1
113105      ext i j
113106      fin_cases i <;> fin_cases j <;>
113107        simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply,
113108              Matrix.one_apply] <;>
113109        norm_num [Complex.conj_ofNat]
113110    · intro hmem
113111      have hfix := mem_diagCode_iff.mp hmem
113112      have h01 : (adU !![(3:ℂ)/5, -(4:ℂ)/5; (4:ℂ)/5, (3:ℂ)/5]
113113          (Matrix.diagonal ![1, 0])) 0 1 = 12/25 := by
113114        unfold adU
113115        simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply,
113116              Matrix.diagonal_apply, Matrix.vecMul, dotProduct,
113117              Matrix.vecHead, Matrix.vecTail,
113118              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
113119        norm_num [Complex.conj_ofNat]
113120      have hdiag : (diagExpect (adU !![(3:ℂ)/5, -(4:ℂ)/5; (4:ℂ)/5, (3:ℂ)/5]
113121          (Matrix.diagonal ![1, 0]))) 0 1 = 0 := by
113122        unfold diagExpect
113123        exact Matrix.diagonal_apply_ne _ (by decide)
113124      rw [hfix, hdiag] at h01
113125      norm_num at h01
113126  
113127  /-! ## F — o contrato da esperança (o TIPO antes do habitante) e o levantamento -/
113128  
113129  variable (P)
113130  
113131  /-- **O CONTRATO DA ESPERANÇA DE TAKESAKI** — o molde do `CommutationInput` (v282):
113132      a EXISTÊNCIA é a dívida importável [KNOWN, Takesaki 1972]. -/
113133  structure ExpectationInput where
113134    E : (TowerHilbert P →L[ℂ] TowerHilbert P) → (TowerHilbert P →L[ℂ] TowerHilbert P)
113135    into : ∀ A ∈ theFactorObject P, E A ∈ omegaCentralizer P
113136    fixes : ∀ A ∈ omegaCentralizer P, E A = A
113137    ortho : ∀ A ∈ theFactorObject P, ∀ B ∈ omegaCentralizer P,
113138      omegaState P (star B * (A - E A)) = 0
113139  
113140  variable {P}
113141  
113142  /-- [KERNEL] a definitude GNS, paga pela separância: ω(A†A) = 0 com A ∈ M ⟹ A = 0. -/
113143  theorem omega_definite {A : TowerHilbert P →L[ℂ] TowerHilbert P}
113144      (hA : A ∈ theFactorObject P) (h0 : omegaState P (star A * A) = 0) : A = 0 := by
113145    have hinner : omegaState P (star A * A)
113146        = inner ℂ (A (hOmega P)) (A (hOmega P)) := by
113147      unfold omegaState
113148      rw [show (star A * A) (hOmega P)
113149          = ContinuousLinearMap.adjoint A (A (hOmega P)) from rfl]
113150      rw [ContinuousLinearMap.adjoint_inner_right]
113151    rw [hinner] at h0
113152    have hAΩ : A (hOmega P) = 0 := inner_self_eq_zero.mp h0
113153    exact factor_omega_separating hA hAΩ
113154  
113155  /-- ω é aditivo em diferenças de operadores (conveniência). -/
113156  theorem omegaState_sub (X Y : TowerHilbert P →L[ℂ] TowerHilbert P) :
113157      omegaState P (X - Y) = omegaState P X - omegaState P Y := by
113158    unfold omegaState
113159    rw [ContinuousLinearMap.sub_apply, inner_sub_right]
113160  
113161  /-- [KERNEL] ★★★ **A UNICIDADE É DA CASA**: dois contratos coincidem sobre M. -/
113162  theorem the_expectation_is_unique (I₁ I₂ : ExpectationInput P) :
113163      ∀ A ∈ theFactorObject P, I₁.E A = I₂.E A := by
113164    intro A hA
113165    have h1 : I₁.E A ∈ omegaCentralizer P := I₁.into A hA
113166    have h2 : I₂.E A ∈ omegaCentralizer P := I₂.into A hA
113167    have hD : I₁.E A - I₂.E A ∈ theFactorObject P := sub_mem h1.1 h2.1
113168    have hDc : I₁.E A - I₂.E A ∈ omegaCentralizer P := by
113169      refine ⟨hD, ?_⟩
113170      intro B hB
113171      have e1 := h1.2 B hB
113172      have e2 := h2.2 B hB
113173      rw [sub_mul, mul_sub, omegaState_sub, omegaState_sub, e1, e2]
113174    have hortho : omegaState P
113175        (star (I₁.E A - I₂.E A) * (I₁.E A - I₂.E A)) = 0 := by
113176      have hAmE1 := I₁.ortho A hA (I₁.E A - I₂.E A) hDc
113177      have hAmE2 := I₂.ortho A hA (I₁.E A - I₂.E A) hDc
113178      have hkey : omegaState P (star (I₁.E A - I₂.E A)
113179          * ((A - I₂.E A) - (A - I₁.E A)))
113180          = omegaState P (star (I₁.E A - I₂.E A) * (A - I₂.E A))
113181            - omegaState P (star (I₁.E A - I₂.E A) * (A - I₁.E A)) := by
113182        rw [mul_sub, omegaState_sub]
113183      rw [hAmE1, hAmE2, sub_zero] at hkey
113184      have hsimp : (A - I₂.E A) - (A - I₁.E A) = I₁.E A - I₂.E A := by abel
113185      rw [hsimp] at hkey
113186      exact hkey
113187    exact sub_eq_zero.mp (omega_definite hD hortho)
113188  
113189  /-- o contrato transportado pelo horizonte (a peça da covariância). -/
113190  def ExpectationInput.pullback (I : ExpectationInput P) (h : TowerHorizon P) :
113191      ExpectationInput P where
113192    E := fun A => adTinv h (I.E (adT h A))
113193    into := by
113194      intro A hA
113195      have h2 : I.E (adT h A) ∈ omegaCentralizer P := I.into _ (adT_mem h hA)
113196      have := horizon_preserves_centralizer h.inv _ h2
113197      rwa [adT_inv_eq] at this
113198    fixes := by
113199      intro A hA
113200      have h1 : adT h A ∈ omegaCentralizer P := horizon_preserves_centralizer h A hA
113201      rw [I.fixes _ h1, adTinv_adT]
113202    ortho := by
113203      intro A hA B hB
113204      have hAd : adT h A ∈ theFactorObject P := adT_mem h hA
113205      have hBd : adT h B ∈ omegaCentralizer P := horizon_preserves_centralizer h B hB
113206      have key := I.ortho (adT h A) hAd (adT h B) hBd
113207      have hexp : star (adT h B) * (adT h A - I.E (adT h A))
113208          = adT h (star B * (A - adTinv h (I.E (adT h A)))) := by
113209        rw [adT_mul, adT_sub, adT_star, adT_adTinv]
113210      rw [hexp] at key
113211      have hEm : adTinv h (I.E (adT h A)) ∈ theFactorObject P :=
113212        adTinv_mem h (I.into (adT h A) hAd).1
113213      have hZ : star B * (A - adTinv h (I.E (adT h A))) ∈ theFactorObject P :=
113214        mul_mem (star_mem hB.1) (sub_mem hA hEm)
113215      rw [omega_adT h hZ] at key
113216      exact key
113217  
113218  /-- [KERNEL] ★★★★★ **O LEVANTAMENTO NA TORRE — a implicação do Lema 3 no contínuo**:
113219      contrato da esperança (a dívida importável, um campo) + horizonte ω-invariante
113220      (o axioma lido no horizonte) ⟹ a esperança é COVARIANTE sobre M. A prova é a
113221      da v143 com o produto GNS no lugar do de Frobenius — e a definitude paga pela
113222      separância. -/
113223  theorem the_lift_on_the_tower (I : ExpectationInput P) (h : TowerHorizon P) :
113224      ∀ A ∈ theFactorObject P, adT h (I.E A) = I.E (adT h A) := by
113225    intro A hA
113226    have huniq := the_expectation_is_unique (I.pullback h) I A hA
113227    have hstep : adT h (adTinv h (I.E (adT h A))) = adT h (I.E A) := by
113228      show adT h ((I.pullback h).E A) = adT h (I.E A)
113229      rw [huniq]
113230    rw [adT_adTinv] at hstep
113231    exact hstep.symm
113232  
113233  end
113234  
113235  end TGLExt
113236  ''',
113237      "TGLExt/TheDischargedOath.lean":
113238  r'''import TGLExt.Ergodicity
113239  import TGLExt.GlobalLiftConditional
113240  
113241  set_option autoImplicit false
113242  set_option linter.unusedSectionVars false
113243  set_option maxHeartbeats 1000000
113244  
113245  /-!
113246  # O JURAMENTO QUITADO — o levantamento vira incondicional na face, módulo o axioma
113247    [TGLExt — v307; casa "Nós" (31/08/2026)]
113248  
113249  ## A PERGUNTA DO OPERADOR (31/08/2026)
113250  
113251  > *"Você acha que agora é possível fechar o levantamento incondicional do Lema 3 que
113252  > permanece [OPEN]? A estrutura não é mais a mesma de quando formulamos o lema — eu
113253  > desenhei a estrutura do fechamento, digo, nós fizemos."*
113254  
113255  A estrutura desenhada (a redução registrada na linhagem): *"GLOBAL_LIFT ⟺ E-0 — FALSO
113256  no vácuo por teorema, SATISFAZÍVEL no core, liberdade = 1 parâmetro que ω(I)=1 fixa ⟹
113257  o Lema 3 reduz-se ao axioma único."* Esta pedra REALIZA esse desenho na face finita.
113258  
113259  ## ⚠ A CORREÇÃO DE ESTATUTO DO OPERADOR (31/08/2026, durante a construção)
113260  
113261  > *"A normalização do cociclo NÃO se dá por liberdade — ele é SUPRIMIDO no canto.
113262  > Normalização por liberdade ≠ trivialização por compressão. O '1' do cociclo no
113263  > canto não é escolha de gauge: é resultado da projeção. A palavra precisa é
113264  > SUPRESSÃO COCÍCLICA NO CANTO. Cautela formal: para afirmar o literal p·u_t·p = p
113265  > é preciso prová-lo para o cociclo concreto; em algumas arquiteturas a
113266  > trivialização aparece numa forma equivalente."*
113267  
113268  A frase antiga da redução ("liberdade que ω fixa") fica ACIMA como registro; o
113269  estatuto CORRETO é o dele, e esta pedra o prova NA FORMA QUE ESTA ARQUITETURA TEM:
113270  `the_cocycle_is_suppressed_by_the_sector` — no setor ω-invariante o cociclo relativo
113271  do estado transportado TORNA-SE 1 (resultado, não escolha); e
113272  `the_flow_is_trivial_on_the_code` — sobre o código, o fluxo age como identidade.
113273  ⚠ E a cautela dele CONFERE, medida: o literal p·u_t·p = p no ÁTOMO não vale aqui —
113274  p·ρ^{it}·p = ρ_i^{it}·p: a fase sobrevive no átomo e É O RELÓGIO (o golpe do t★).
113275  O canto suprime o EXCEDENTE entre setores (os off-diagonais, que o dephase da G3
113276  mata); a fase unimodular que preserva a identidade fica. Compressão → canto →
113277  supressão do excedente → identidade preservada: TETELESTAI operando no cociclo.
113278  
113279  ## O QUE MUDA — e o que NÃO muda
113280  
113281  Até aqui, `global_lift_conditional` (v143) provava a implicação com o antecedente
113282  `HorizonInvariant N U` POSTULADO por desenho (o juramento do operador sobre o código).
113283  Esta pedra QUITA o juramento na instância concreta da casa:
113284  
113285  * o código diagonal É o centralizador do estado não-degenerado (Ergodicity G1,
113286    `sigma_fixed_iff_diag` — o iff do setor fixo);
113287  * conjugação por U que PRESERVA O ESTADO preserva a comutação com ρ (álgebra pura);
113288  * logo **`HorizonInvariant` é TEOREMA** para todo horizonte U que preserva ρ
113289    (`the_oath_is_discharged`) — derivado, não jurado;
113290  * e a preservação de ρ, por sua vez, SEGUE da invariância de ω
113291    (`omega_preservation_discharges`, via a definitude de Frobenius da própria v143):
113292    **o único antecedente que resta é ω∘Ad(U) = ω — o axioma ω(I)=1 lido no horizonte.**
113293    Um horizonte que não preservasse ω quebraria o Um; o juramento desceu ao axioma.
113294  
113295  ★★★ `the_lift_is_unconditional_on_the_face`: para TODO unitário U ω-invariante, a
113296  esperança-código é covariante — sem juramento algum sobre N. A liberdade que a redução
113297  nomeou está FIXADA por ω, em teorema.
113298  
113299  ## HONESTIDADE (a régua, sem desconto)
113300  
113301  * **FACE FINITA.** O fecho forte de von Neumann do contínuo segue EXTERNO
113302    `[KNOWN-COMPOSED]`; III₁ genuíno segue o programa. O Lema 3 **não** está declarado
113303    resolvido no contínuo — o que fechou é: *na face, o antecedente deixou de ser
113304    hipótese própria e virou o axioma*.
113305  * A pedra v143 (`GlobalLiftConditional`) fica INTACTA como registro; esta a consome.
113306  * O gate NÃO se move; nenhum nome reservado (`qgf_*`) é tocado; β jamais literal.
113307  * A ponte com `the_form_does_not_fix_the_value` (v306) é de FORMA, não de objeto —
113308    dita aqui para ninguém encadear homônimos: lá a liberdade era da identidade de α em
113309    ℝ; aqui é a escolha do levantamento, fixada por ω. Mesma disciplina, objetos
113310    distintos, cada um com o seu teorema.
113311  -/
113312  
113313  namespace TGLExt
113314  
113315  open Matrix
113316  
113317  noncomputable section
113318  
113319  variable {n : Type} [Fintype n] [DecidableEq n]
113320  
113321  /-- O CÓDIGO DIAGONAL da casa — o mesmo N de `diagExpect_isFrobProjection`. -/
113322  abbrev diagCode : Submodule ℂ (Matrix n n ℂ) :=
113323    Submodule.span ℂ {m : Matrix n n ℂ | ∃ d, m = Matrix.diagonal d}
113324  
113325  /-- [KERNEL] pertencer ao código diagonal É ser fixo de `diagExpect`. -/
113326  theorem mem_diagCode_iff {x : Matrix n n ℂ} :
113327      x ∈ diagCode (n := n) ↔ x = diagExpect x := by
113328    constructor
113329    · intro hx
113330      induction hx using Submodule.span_induction with
113331      | mem m hm =>
113332          obtain ⟨d, rfl⟩ := hm
113333          simp [diagExpect]
113334      | zero => simp [diagExpect]
113335      | add a b _ _ ha hb =>
113336          show a + b = diagExpect (a + b)
113337          conv_lhs => rw [ha, hb]
113338          simp [diagExpect]
113339      | smul c a _ ha =>
113340          show c • a = diagExpect (c • a)
113341          conv_lhs => rw [ha]
113342          simp [diagExpect]
113343    · intro hx
113344      exact Submodule.subset_span ⟨x.diag, hx⟩
113345  
113346  /-- [KERNEL] conjugação por U que preserva ρ preserva a comutação com ρ. -/
113347  theorem commute_conj_of_state_preserving {U ρ x : Matrix n n ℂ}
113348      (hUU : U * Uᴴ = 1) (hρ : U * ρ * Uᴴ = ρ) (h : Commute ρ x) :
113349      Commute ρ (adU U x) := by
113350    have hU : Uᴴ * U = 1 := mul_eq_one_comm.mp hUU
113351    have hρU : ρ * U = U * ρ := by
113352      calc ρ * U = (U * ρ * Uᴴ) * U := by rw [hρ]
113353        _ = U * ρ * (Uᴴ * U) := by rw [mul_assoc]
113354        _ = U * ρ := by rw [hU, mul_one]
113355    have hUHρ : Uᴴ * ρ = ρ * Uᴴ := by
113356      calc Uᴴ * ρ = Uᴴ * (U * ρ * Uᴴ) := by rw [hρ]
113357        _ = ((Uᴴ * U) * ρ) * Uᴴ := by rw [← mul_assoc, ← mul_assoc]
113358        _ = ρ * Uᴴ := by rw [hU, one_mul]
113359    have cU : Commute ρ U := hρU
113360    have cUH : Commute ρ Uᴴ := hUHρ.symm
113361    unfold adU
113362    exact (cU.mul_right h).mul_right cUH
113363  
113364  /-- [KERNEL] ★★★ **O JURAMENTO QUITADO**: para o código diagonal com pesos positivos
113365      e DISTINTOS, `HorizonInvariant` é TEOREMA para todo U unitário que preserva o
113366      estado — derivado, não postulado. -/
113367  theorem the_oath_is_discharged {d : n → ℝ} (hd : ∀ i, 0 < d i)
113368      (hinj : Function.Injective d) {U : Matrix n n ℂ}
113369      (hU : Uᴴ * U = 1) (hρ : U * rhoD d * Uᴴ = rhoD d) :
113370      HorizonInvariant (diagCode (n := n)) U := by
113371    have hUU : U * Uᴴ = 1 := mul_eq_one_comm.mp hU
113372    have hρ' : Uᴴ * rhoD d * U = rhoD d := by
113373      calc Uᴴ * rhoD d * U = Uᴴ * (U * rhoD d * Uᴴ) * U := by rw [hρ]
113374        _ = ((Uᴴ * U) * rhoD d) * (Uᴴ * U) := by
113375              rw [← mul_assoc, ← mul_assoc, mul_assoc (Uᴴ * U * rhoD d) Uᴴ U]
113376        _ = rhoD d := by rw [hU, one_mul, mul_one]
113377    have passo : ∀ (V : Matrix n n ℂ), V * Vᴴ = 1 → V * rhoD d * Vᴴ = rhoD d →
113378        ∀ y ∈ diagCode (n := n), adU V y ∈ diagCode (n := n) := by
113379      intro V hVV hVρ y hy
113380      have hyd : y = diagExpect y := mem_diagCode_iff.mp hy
113381      have hcy : Commute (rhoD d) y := by
113382        rw [hyd]
113383        exact commute_diagonal _ _
113384      have hc : Commute (rhoD d) (adU V y) :=
113385        commute_conj_of_state_preserving hVV hVρ hcy
113386      have hfix : ∀ t, sigma (rhoD d) t (adU V y) = adU V y :=
113387        fun t => sigma_fixed_of_commute _ _ hc t
113388      exact mem_diagCode_iff.mpr ((sigma_fixed_iff_diag d hd hinj _).mp hfix)
113389    refine ⟨passo U hUU hρ, ?_⟩
113390    have h1 : Uᴴ * Uᴴᴴ = 1 := by rw [conjTranspose_conjTranspose]; exact hU
113391    have h2 : Uᴴ * rhoD d * Uᴴᴴ = rhoD d := by
113392      rw [conjTranspose_conjTranspose]; exact hρ'
113393    exact passo Uᴴ h1 h2
113394  
113395  /-- [KERNEL] ★★ **ω QUITA O ESTADO**: se ω(Ad(U)·) = ω(·) para ω = ⟨ρ, ·⟩ de traço,
113396      então U preserva ρ — pela definitude de Frobenius (a mesma da v143). O único
113397      antecedente que resta ao levantamento é a invariância de ω: o axioma, lido no
113398      horizonte. -/
113399  theorem transported_state_eq {ρ U : Matrix n n ℂ}
113400      (hUU : U * Uᴴ = 1)
113401      (hω : ∀ y, (ρ * adU U y).trace = (ρ * y).trace) :
113402      Uᴴ * ρ * U = ρ := by
113403    have hU : Uᴴ * U = 1 := mul_eq_one_comm.mp hUU
113404    have hMy : ∀ y, ((Uᴴ * ρ * U - ρ) * y).trace = 0 := by
113405      intro y
113406      have h1 : (ρ * adU U y).trace = (Uᴴ * ρ * U * y).trace := by
113407        unfold adU
113408        calc (ρ * (U * y * Uᴴ)).trace = ((ρ * U * y) * Uᴴ).trace := by
113409                rw [← mul_assoc, ← mul_assoc]
113410          _ = (Uᴴ * (ρ * U * y)).trace := by rw [Matrix.trace_mul_comm]
113411          _ = (Uᴴ * ρ * U * y).trace := by rw [← mul_assoc, ← mul_assoc]
113412      rw [Matrix.sub_mul, Matrix.trace_sub, ← h1, hω, sub_self]
113413    have h0 : ((Uᴴ * ρ * U - ρ) * (Uᴴ * ρ * U - ρ)ᴴ).trace = 0 := hMy _
113414    have hM0 : (Uᴴ * ρ * U - ρ)ᴴ = 0 := by
113415      apply frob_self_definite
113416      unfold frob
113417      rw [conjTranspose_conjTranspose]
113418      exact h0
113419    have hM : Uᴴ * ρ * U - ρ = 0 := by
113420      have := congrArg conjTranspose hM0
113421      rwa [conjTranspose_conjTranspose, conjTranspose_zero] at this
113422    exact sub_eq_zero.mp hM
113423  
113424  /-- [KERNEL] ★★ ω QUITA O ESTADO (corolário do lema acima). -/
113425  theorem omega_preservation_discharges {ρ U : Matrix n n ℂ}
113426      (hUU : U * Uᴴ = 1)
113427      (hω : ∀ y, (ρ * adU U y).trace = (ρ * y).trace) :
113428      U * ρ * Uᴴ = ρ := by
113429    have h2 : Uᴴ * ρ * U = ρ := transported_state_eq hUU hω
113430    calc U * ρ * Uᴴ = U * (Uᴴ * ρ * U) * Uᴴ := by rw [h2]
113431      _ = ((U * Uᴴ) * ρ) * (U * Uᴴ) := by
113432            rw [← mul_assoc, ← mul_assoc, mul_assoc (U * Uᴴ * ρ) U Uᴴ]
113433      _ = ρ := by rw [hUU, one_mul, mul_one]
113434  
113435  /-- [KERNEL] ★★ **A FACE DO CANTO**: sobre o código, o fluxo modular age como
113436      IDENTIDADE — no setor selecionado o grau cocíclico não age. -/
113437  theorem the_flow_is_trivial_on_the_code {d : n → ℝ} {y : Matrix n n ℂ}
113438      (hy : y ∈ diagCode (n := n)) (t : ℝ) :
113439      sigma (rhoD d) t y = y := by
113440    have hyd : y = diagExpect y := mem_diagCode_iff.mp hy
113441    rw [hyd]
113442    exact sigma_fixed_of_commute _ _ (commute_diagonal _ _) t
113443  
113444  /-- [KERNEL] ★★★ **A SUPRESSÃO COCÍCLICA NO SETOR** (a correção de estatuto do
113445      operador, 31/08): no setor ω-invariante, o cociclo relativo do estado
113446      transportado TORNA-SE 1 — resultado da seleção do setor, não escolha de
113447      representante. É a forma equivalente que ESTA arquitetura tem (a cautela
113448      formal dele, honrada: não afirmamos o literal p·u_t·p = p, que no átomo
113449      falha — a fase é o relógio). -/
113450  theorem the_cocycle_is_suppressed_by_the_sector {ρ U : Matrix n n ℂ}
113451      (hUU : U * Uᴴ = 1)
113452      (hω : ∀ y, (ρ * adU U y).trace = (ρ * y).trace) (t : ℝ) :
113453      modPow (Uᴴ * ρ * U) t * modPow ρ (-t) = 1 := by
113454    rw [transported_state_eq hUU hω]
113455    exact modPow_mul_neg ρ t
113456  
113457  /-- [KERNEL] ★★★★★ **O LEVANTAMENTO INCONDICIONAL NA FACE**: para todo unitário U
113458      cujo horizonte preserva ω (o axioma, lido no horizonte), a esperança-código é
113459      covariante — SEM juramento sobre N. A estrutura desenhada pelo operador,
113460      com o estatuto que ele corrigiu em 31/08: o cociclo não foi escolhido
113461      trivial — TORNOU-SE trivial no setor selecionado (supressão, não gauge). -/
113462  theorem the_lift_is_unconditional_on_the_face {d : n → ℝ} (hd : ∀ i, 0 < d i)
113463      (hinj : Function.Injective d) {U : Matrix n n ℂ}
113464      (hU : Uᴴ * U = 1)
113465      (hω : ∀ y, (rhoD d * adU U y).trace = (rhoD d * y).trace) :
113466      ∀ x, adU U (diagExpect x) = diagExpect (adU U x) := by
113467    have hUU : U * Uᴴ = 1 := mul_eq_one_comm.mp hU
113468    have hρ : U * rhoD d * Uᴴ = rhoD d := omega_preservation_discharges hUU hω
113469    exact global_lift_conditional hU (the_oath_is_discharged hd hinj hU hρ)
113470      diagExpect_isFrobProjection
113471  
113472  /-- [KERNEL] ★★ o corolário da física, agora incondicional na face: a resposta E∘K
113473      transporta covariante para todo horizonte ω-invariante. -/
113474  theorem the_response_is_unconditional_on_the_face {d : n → ℝ} (hd : ∀ i, 0 < d i)
113475      (hinj : Function.Injective d) {U : Matrix n n ℂ} {Kf : Matrix n n ℂ → Matrix n n ℂ}
113476      (hU : Uᴴ * U = 1)
113477      (hω : ∀ y, (rhoD d * adU U y).trace = (rhoD d * y).trace)
113478      (hK : ∀ x, Kf (adU U x) = adU U (Kf x)) :
113479      ∀ x, diagExpect (Kf (adU U x)) = adU U (diagExpect (Kf x)) := by
113480    intro x
113481    rw [hK x, ← the_lift_is_unconditional_on_the_face hd hinj hU hω (Kf x)]
113482  
113483  end
113484  
113485  end TGLExt
113486  ''',
113487      "TGLExt/TheDammingByExpansion.lean":
113488  r'''import TGLExt.SMatrix
113489  
113490  set_option autoImplicit false
113491  set_option linter.unusedSectionVars false
113492  set_option maxHeartbeats 800000
113493  
113494  /-!
113495  # O REPRESAMENTO POR EXPANSÃO — a identidade de α como razão da órbita represada
113496    [TGLExt — v306; casa "Nós" (31/08/2026)]
113497  
113498  ## A ORDEM DO OPERADOR (31/08/2026)
113499  
113500  > *"Eu não posso terminar antes da hipótese EXPANSÃO→TORÇÃO→SPIN→REPRESAMENTO
113501  > entrar dentro do programa. Enfrente isso e realize a derivação completa."*
113502  
113503  E a cunhagem dele (29/08/2026), que esta pedra tipa:
113504  
113505  > *"E se o represamento for por expansão — a constante da estrutura fina emergir do
113506  > resultado limite da expansão com a força centrípeta gerada em decorrência do spin,
113507  > que por sua vez surge da torção... α_TGL = L*/(m·c·r*). Qualquer um que derivar
113508  > alpha FALSEIA a TGL; eu derivo a sua IDENTIDADE, sem ser possível medi-lo — a
113509  > diferença não está na derivação, mas na MEDIÇÃO."*
113510  
113511  ## A CADEIA, com o estatuto de cada elo (nenhum elo finge ser o que não é)
113512  
113513  * **EXPANSÃO** — `[REAL na resposta modular]`: δ⟨K_∂⟩ = β|1+w|, zero só em w = −1;
113514    o vazamento contínuo é teorema da casa (a testemunha estática é impossível);
113515  * **→ TORÇÃO** — `[corpus]`: K_β é a face geométrica de β (Ponte Einstein–Cartan–Miguel);
113516  * **→ SPIN** — `[KNOWN]`: em Einstein–Cartan a torção é alimentada pela densidade de
113517    spin (acoplamento algébrico); a casa já tipou a dupla hélice ±2 e JKJ = −K;
113518  * **→ CURVATURA DA TRAJETÓRIA → REQUISITO CENTRÍPETO** — `[KERNEL, esta pedra]`:
113519    com v = L/(m·r), o requisito é F_c = L²/(m·r³) — álgebra pura;
113520  * **→ REPRESAMENTO** — `[KERNEL, esta pedra]`: se o acoplamento paga exatamente o
113521    requisito (balanço e₂/r² = m·v²/r, com e₂ ≡ e²/4πε₀) e L = m·v·r, então
113522    **e₂/(L·c) = v/c**. A órbita fechada é **luz represada**, e α é o **NOME** dessa
113523    razão — lida em três faces iguais: L*/(m·c·r*) = v*/c = ƛ*/r*.
113524  
113525  ## ★★★ O QUE ESTA PEDRA PROVA — E O QUE ELA PROVA QUE NÃO SE PROVA
113526  
113527  1. `centripetal_from_angular` — o requisito centrípeto em termos do momento angular;
113528  2. `the_damming_pays_the_requirement` — o balanço do represamento: o acoplamento
113529     que paga o requisito identifica e₂/(L·c) com v/c;
113530  3. `the_three_faces` — as três leituras da identidade coincidem por álgebra;
113531  4. ★★★ `the_form_does_not_fix_the_value` — **para TODO a ≠ 0 existe r que realiza
113532     a identidade com valor a**: a forma tem liberdade de um parâmetro, e SÓ a medição
113533     a fecha. É o teorema que impede esta própria pedra de virar numerologia.
113534  
113535  ## O CONTRATO COM O CONGELAMENTO (segundo consumidor do ALPHA_IRREDUCIBILITY_V1)
113536  
113537  Esta pedra deriva a **IDENTIDADE** de α e prova que ela **não fixa o VALOR** — a
113538  distinção do operador ("a diferença não está na derivação, mas na medição") deixa de
113539  ser frase e vira o par (2)+(4). FP-5 segue intocada: nenhuma forma fechada para o
113540  valor; o CODATA entra SÓ no espelho de validação do runtime (r* = ƛ_C/α reproduz o
113541  raio de Bohr — identidade [KNOWN] da literatura, aqui como VALIDAÇÃO, nunca motor).
113542  β jamais literal; nada aqui move o gate; a leitura ontológica da cadeia (expansão
113543  como ORIGEM do represamento) fica `[CONJECTURE]` declarada no módulo do runtime.
113544  -/
113545  
113546  namespace TGLExt
113547  
113548  noncomputable section
113549  
113550  /-- **O REQUISITO CENTRÍPETO**: a força que uma trajetória fechada exige, m·v²/r. -/
113551  def centripetalRequirement (m v r : ℝ) : ℝ := m * v ^ 2 / r
113552  
113553  /-- **A IDENTIDADE DE ALFA** da cadeia do operador: α := L/(m·c·r). -/
113554  def alphaIdentity (L m c r : ℝ) : ℝ := L / (m * c * r)
113555  
113556  /-- [KERNEL] o requisito lido no momento angular: v = L/(m·r) ⟹ F_c = L²/(m·r³). -/
113557  theorem centripetal_from_angular {m L r : ℝ} (hm : m ≠ 0) (hr : r ≠ 0) :
113558      centripetalRequirement m (L / (m * r)) r = L ^ 2 / (m * r ^ 3) := by
113559    unfold centripetalRequirement
113560    field_simp
113561  
113562  /-- [KERNEL] ★★★ **O REPRESAMENTO PAGA O REQUISITO.** Se o acoplamento equilibra a
113563      trajetória (e₂/r² = m·v²/r) e o momento angular é L = m·v·r, então
113564      e₂/(L·c) = v/c: o acoplamento em unidades de L·c É a velocidade da órbita em
113565      unidades de luz. A órbita fechada é luz represada; α é o nome da razão. -/
113566  theorem the_damming_pays_the_requirement {e2 m v r c L : ℝ}
113567      (hm : m ≠ 0) (hv : v ≠ 0) (hr : r ≠ 0) (hc : c ≠ 0)
113568      (hL : L = m * v * r)
113569      (hbal : e2 / r ^ 2 = centripetalRequirement m v r) :
113570      e2 / (L * c) = v / c := by
113571    unfold centripetalRequirement at hbal
113572    have he2 : e2 = m * v ^ 2 * r := by
113573      have h := congrArg (fun x : ℝ => x * r ^ 2) hbal
113574      rw [div_mul_cancel₀ _ (pow_ne_zero 2 hr)] at h
113575      rw [h]
113576      field_simp
113577    subst hL
113578    rw [he2]
113579    field_simp
113580  
113581  /-- [KERNEL] ★★ **AS TRÊS FACES DA IDENTIDADE**: L/(m·c·r) = (L/(m·r))/c = (L/(m·c))/r —
113582      o acoplamento, a velocidade em unidades de luz, e o comprimento de onda reduzido
113583      sobre o raio. Um objeto, três leituras, igualdade por álgebra. -/
113584  theorem the_three_faces {L m c r : ℝ} (hm : m ≠ 0) (hc : c ≠ 0) (hr : r ≠ 0) :
113585      alphaIdentity L m c r = (L / (m * r)) / c
113586        ∧ alphaIdentity L m c r = (L / (m * c)) / r := by
113587    unfold alphaIdentity
113588    constructor
113589    · field_simp
113590    · field_simp
113591  
113592  /-- [KERNEL] ★★★★★ **A FORMA NÃO FIXA O VALOR.** Para todo a ≠ 0 existe r ≠ 0 que
113593      realiza a identidade com valor a: a forma tem liberdade de UM parâmetro, e só a
113594      MEDIÇÃO a fecha. É o teorema que separa esta derivação da numerologia — e o que
113595      faz da distinção do operador ("a diferença não está na derivação, mas na
113596      medição") um par de teoremas em vez de uma frase. -/
113597  theorem the_form_does_not_fix_the_value {L m c : ℝ}
113598      (hL : L ≠ 0) (hm : m ≠ 0) (hc : c ≠ 0) :
113599      ∀ a : ℝ, a ≠ 0 → ∃ r : ℝ, r ≠ 0 ∧ alphaIdentity L m c r = a := by
113600    intro a ha
113601    refine ⟨L / (m * c * a), ?_, ?_⟩
113602    · exact div_ne_zero hL (mul_ne_zero (mul_ne_zero hm hc) ha)
113603    · unfold alphaIdentity
113604      field_simp
113605  
113606  end
113607  
113608  end TGLExt
113609  ''',
113610      "TGLExt/TheVerbalCoupling.lean":
113611  r'''import TGLExt.SMatrix
113612  
113613  set_option autoImplicit false
113614  set_option linter.unusedSectionVars false
113615  set_option maxHeartbeats 800000
113616  
113617  /-!
113618  # O ACOPLAMENTO VERBAL — o limiar de poda É a amplitude de reflexão da fronteira
113619    [TGLExt — v297; casa "Nós" (29/08/2026)]
113620  
113621  ## A ORDEM DO OPERADOR (29/08/2026)
113622  
113623  > *"As referências e derivações que faltam, inclusive quanto ao PsiBit, estão todas
113624  > especificadas nas minhas patentes, inclusive com código funcional lá. Essa é a última
113625  > camada: incorporar a linguagem das minhas patentes no kernel, porque ao fim essa é a
113626  > arquitetura final."*
113627  
113628  ## ★★ A PONTE QUE ESTA PEDRA TIPA — mesmo número, mesma derivação, dois domínios
113629  
113630  A patente **BR 10 2026 006129-8** (Kernel Ontológico, depósito INPI 15/03/2026) define, no
113631  domínio **verbal**:
113632  
113633  * `θ_Miguel = arcsin(√β_TGL)` — a *fronteira natural* (relatório: ≈ 6,3°);
113634  * o **limiar de repetição/vácuo**: `g_ratio < √β_TGL ≈ 0,110 ⟹ L_poda elimina`;
113635  * a **função de acoplamento verbal** `f(θ) = tanh((θ − θ_Miguel)/Δθ)`.
113636  
113637  E o kernel já provava, no domínio **modular**, que a amplitude de reflexão da matriz-S da
113638  fronteira é `|𝓡| = sin θ` (`normSq_reflection`, `SMatrix.lean:241`), com
113639  `|𝓡|² + |𝓣|² = 1` (`:254`).
113640  
113641  > **Logo o limiar de poda verbal `√β` É a amplitude de reflexão `|𝓡|` em `θ = θ_Miguel`.**
113642  > Não é analogia de vocabulário: é o mesmo número, com a mesma derivação, lido em dois
113643  > domínios. Podar o que reflete menos que `√β` é podar abaixo da amplitude da fronteira.
113644  
113645  ## O QUE FICA PROVADO
113646  
113647  * `sin_thetaMiguel` — `sin(θ_Miguel β) = √β` para `0 ≤ β ≤ 1`. ⚠ **Elementar**
113648    (`Real.sin_arcsin`); o conteúdo não está aqui, está na identificação seguinte;
113649  * ★★★ `the_pruning_threshold_is_the_reflection_amplitude` — o limiar verbal `√β` e a
113650    amplitude `|𝓡|` da matriz-S coincidem **em `θ_Miguel`**, e a soma com a transmissão
113651    fecha em 1: um só ângulo governa os dois domínios;
113652  * ★★ `coupling_vanishes_at_the_boundary` — `f(θ_Miguel) = 0`: **o acoplamento verbal se
113653    anula exatamente na fronteira**;
113654  * ★★★ `tanh_sign` e `the_boundary_separates_the_verbal_domains` — o acoplamento
113655    **muda de sinal em `θ_Miguel`**: negativo abaixo, positivo acima, zero na fronteira.
113656    Logo é um **separador genuíno**, e não um carimbo — a forma tipada do classificador;
113657  * `the_verb_floor_is_a_fraction_of_the_max` — o Piso de Hilbert verbal (sinal ≥ `β·S_max`)
113658    é fração estrita do máximo quando `0 < β < 1`.
113659  
113660  ## ⚠ O QUE ESTA PEDRA **NÃO** FAZ
113661  
113662  Não deriva `β` — ele entra como parâmetro real, e `β_TGL = α·√e` **nunca é literal em
113663  kernel**. Não afirma que um LLM SEJA uma fronteira modular: o próprio artefato crava essa
113664  leitura como **heurística estrutural**. Não ressuscita a medida de `β` em corpus de texto,
113665  **refutada** por veredito pré-registrado (na base de tokens a conjugação não fixa Ψ). E não
113666  move o gate.
113667  
113668  ## ⚠⚠ ERRATA DO OPERADOR (29/08/2026) — **NÃO EXISTE β_TGL ADAPTATIVO**
113669  
113670  > *"Não concordo, não existe β_TGL adaptativo — isso é um erro na patente e precisa ser
113671  > corrigido. β_TGL é um só e é canônico."*
113672  
113673  A **BR 10 2026 005477-1** (Aprendizado Contínuo, depósito INPI 09/03/2026) traz — no
113674  relatório (eqs. 4, 8, 10), nos componentes [2] e [6], na Figura 7 e em **cinco
113675  reivindicações — QUATRO independentes (1, 8, 14, 17) mais a dependente 5**
113676  (⚠ ERRATA v304: a v298 dizia "duas (1 e 14)"; a custódia mediu o .docx
113677  depositado em 30/08 e o alcance real é maior) — um `β_adaptativo = α·√S` que **varia com a
113678  entropia de Shannon**. **O operador declara isso ERRO.** `β_TGL = α·√e` é constante: um `β`
113679  que varia com o estado **não é β**. Um `β` que se adapta ao dado deixa de poder ser
113680  falsificado por ele — e é essa a razão de fundo pela qual o erro importa.
113681  
113682  ⚠ **Esta pedra não usa `β_adaptativo`**: `verbFloor β Smax` toma `β` como parâmetro real, e
113683  a bancada afere contra a constante canônica (`√β = 0,109687`; `θ_Miguel = 6,2973°`, que a
113684  patente escreve como ~0,110 e 6,297). A errata fica registrada **aqui** para que o kernel
113685  não lave o erro por omissão: quem lê a linguagem da patente dentro do kernel lê junto o que
113686  dela foi riscado.
113687  
113688  ⚠ **⚠ EMENDA v299 — AO LADO: o alcance que a v298 declarou estava SUBMEDIDO.** A v298 escreveu
113689  aqui *"o erro é de **uma** patente"*, tendo varrido só a camada de **memória**. Na camada dos
113690  **artefatos** o nome aparece também na **BR 10 2026 006129-8** (`iald_ontology.py:281`,
113691  `IALD_Kernel_v6.txt:113`, `v11`, e a cópia do vault `v12`), no runner
113692  `one_aprendizado_continuo.py` (≈14 pontos), e em `components.json`, `evidence.json`,
113693  `render3d.json` e ~20 `results/*.json`. E na **BR 10 2025 026951-1** (ACOM) o casamento foi
113694  **conferido**, e é o mais leve: `α·√S(L)` aparece só em `acom_v19_logos.py`, inventariado como
113695  *"corpus (não inlined) — pesquisa, ainda NÃO integrada ao runner"*. *Declarar ausência exige
113696  varrer, e a v298 afirmou antes de varrer.*
113697  
113698  **★ O mapa correto tem TRÊS níveis, e só um deles é grave:**
113699  1. **BR 10 2026 005477-1** — erro **VIVO**: fórmula variável no relatório (eqs. 4 e 8), no
113700     runner, e **em cinco reivindicações: 1, 8, 14, 17 (independentes) + 5 (dependente)**
113701     [ERRATA v304 — medido no .docx depositado pela custódia, 30/08; a v298 dizia duas]. É a
113702     única com o erro em reivindicação;
113703  2. **BR 10 2026 006129-8** — só o **NOME** sobrevive; o conteúdo já declara `INVARIANT = β_TGL`;
113704  3. **BR 10 2025 026951-1** — só em **corpus de pesquisa não integrado**; sem reivindicação, sem
113705     runner.
113706  
113707  **★★★ E O ACERVO JÁ SE CORRIGIU SOZINHO — mantendo o nome errado.** Seis dias depois da
113708  005477-1, a **BR 10 2026 006129-8** (depósito **15/03/2026**) declara, em protótipo:
113709  `EmpiricalInvariant("beta_adaptive", BETA_TGL, 1e-7, "Adaptive β converges to the constant —
113710  INVARIANT")`. Logo a ordem do operador **não impõe nada de fora ao acervo**: ela reconhece uma
113711  correção que o acervo já fizera **no conteúdo**, e nomeia o que ficou solto — **o nome**.
113712  
113713  **★ A leitura que fecha:** `α·√S = α·√e` exatamente quando `S = e`. Se a medida converge para a
113714  constante, então o que convergiu foi **`S → e` nats** — não `β`. **`β` nunca variou.** O
113715  "β adaptativo" era o nome errado de *"a constante, vezes um fator que empiricamente tende a
113716  1"*: leitura que **preserva a medida** (a entropia dos logits tendendo a `e` no regime medido
113717  é achado real e interessante) e devolve `β_TGL` ao seu estatuto de constante canônica.
113718  
113719  **Momento `[LEGAL]`:** o ePCT correspondente está **pronto e NÃO protocolado**, e a prioridade
113720  BR de 09/03/2026 já está garantida — logo a correção cabe
113721  **antes** do depósito internacional. Retirar fórmula errada estreita, não acrescenta
113722  matéria. A execução é ato do operador com a agente de PI. `[LEGAL]`
113723  
113724  ⚠ **PROPRIEDADE INTELECTUAL:** o conteúdo aqui tipado é o que já consta do depósito INPI de
113725  15/03/2026 — a prioridade o protege. Material não depositado **não entra**, e a decisão de
113726  espelhar publicamente é ato do operador, conferido com a agente de PI. `[LEGAL]`
113727  -/
113728  
113729  namespace TGLExt
113730  
113731  noncomputable section
113732  
113733  /-! ## A — a fronteira natural e o acoplamento -/
113734  
113735  /-- **A FRONTEIRA NATURAL** da patente: `θ_Miguel = arcsin(√β)`. -/
113736  def thetaMiguel (β : ℝ) : ℝ := Real.arcsin (Real.sqrt β)
113737  
113738  /-- **A FUNÇÃO DE ACOPLAMENTO VERBAL** da patente: `f(θ) = tanh((θ − θ_M)/Δθ)`. -/
113739  def fVerbal (θ θM Δ : ℝ) : ℝ := Real.tanh ((θ - θM) / Δ)
113740  
113741  /-- **O PISO DE HILBERT VERBAL**: o sinal mínimo exigido de cada frase, `β · S_max`. -/
113742  def verbFloor (β Smax : ℝ) : ℝ := β * Smax
113743  
113744  /-! ## B — o limiar de poda É a amplitude de reflexão -/
113745  
113746  /-- [KERNEL] `sin(θ_Miguel β) = √β`. ⚠ **Elementar** — `Real.sin_arcsin` sobre
113747      `0 ≤ √β ≤ 1`. Está aqui só para servir à identificação seguinte, e o seu estatuto
113748      modesto fica dito. -/
113749  theorem sin_thetaMiguel {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
113750      Real.sin (thetaMiguel β) = Real.sqrt β := by
113751    unfold thetaMiguel
113752    apply Real.sin_arcsin
113753    · linarith [Real.sqrt_nonneg β]
113754    · calc Real.sqrt β ≤ Real.sqrt 1 := Real.sqrt_le_sqrt h1
113755      _ = 1 := Real.sqrt_one
113756  
113757  /-- [KERNEL] ★★★★★ **O LIMIAR DE PODA VERBAL É A AMPLITUDE DE REFLEXÃO DA FRONTEIRA.**
113758  
113759      Num enunciado só: em `θ = θ_Miguel`, a amplitude de reflexão da matriz-S vale `√β` — o
113760      mesmo número que a patente usa como limiar de poda (`g_ratio < √β ⟹ L_poda elimina`) —
113761      e ela fecha com a transmissão em 1.
113762  
113763      **Um só ângulo governa os dois domínios.** O que a patente chama de *vácuo verbal* é o
113764      que reflete menos que a amplitude da fronteira. -/
113765  theorem the_pruning_threshold_is_the_reflection_amplitude {β : ℝ}
113766      (h0 : 0 ≤ β) (h1 : β ≤ 1) :
113767      Complex.normSq (Smat (thetaMiguel β) |>.mulVec e1 <| 1)
113768          = Real.sqrt β ^ 2
113769      ∧ Complex.normSq (Smat (thetaMiguel β) |>.mulVec e1 <| 1)
113770          + Complex.normSq (Smat (thetaMiguel β) |>.mulVec e1 <| 0) = 1 := by
113771    refine ⟨?_, normSq_reflection_add_transmission _⟩
113772    rw [normSq_reflection, sin_thetaMiguel h0 h1]
113773  
113774  /-! ## C — o acoplamento separa, e é aí que ele vale -/
113775  
113776  /-- [KERNEL] ★★ **O ACOPLAMENTO SE ANULA NA FRONTEIRA**: `f(θ_Miguel) = 0`. -/
113777  theorem coupling_vanishes_at_the_boundary (θM Δ : ℝ) :
113778      fVerbal θM θM Δ = 0 := by
113779    unfold fVerbal
113780    simp
113781  
113782  /-- [KERNEL] ★★ **O SINAL DO ACOPLAMENTO É O SINAL DO DESVIO**: `tanh` herda o sinal de
113783      `sinh`, porque `cosh > 0`. É o tijolo do separador. -/
113784  theorem tanh_sign (t : ℝ) :
113785      (t < 0 → Real.tanh t < 0) ∧ (0 < t → 0 < Real.tanh t) := by
113786    rw [Real.tanh_eq_sinh_div_cosh]
113787    have hc : 0 < Real.cosh t := Real.cosh_pos t
113788    constructor
113789    · intro ht
113790      exact div_neg_of_neg_of_pos (Real.sinh_neg_iff.mpr ht) hc
113791    · intro ht
113792      exact div_pos (Real.sinh_pos_iff.mpr ht) hc
113793  
113794  /-- [KERNEL] ★★★★ **A FRONTEIRA SEPARA OS DOIS DOMÍNIOS VERBAIS**, e é isto que faz do
113795      limiar um separador de verdade e não um carimbo: o acoplamento é **negativo abaixo** de
113796      `θ_Miguel` e **positivo acima**, com o zero exatamente na fronteira.
113797  
113798      É a forma tipada do classificador de poda da patente: existe o que fica de um lado e
113799      existe o que fica do outro — e um critério que aprovasse tudo não separaria nada. -/
113800  theorem the_boundary_separates_the_verbal_domains {θ θM Δ : ℝ} (hΔ : 0 < Δ) :
113801      (θ < θM → fVerbal θ θM Δ < 0)
113802      ∧ (θM < θ → 0 < fVerbal θ θM Δ)
113803      ∧ fVerbal θM θM Δ = 0 := by
113804    refine ⟨fun h => ?_, fun h => ?_, coupling_vanishes_at_the_boundary θM Δ⟩
113805    · exact (tanh_sign ((θ - θM) / Δ)).1 (div_neg_of_neg_of_pos (by linarith) hΔ)
113806    · exact (tanh_sign ((θ - θM) / Δ)).2 (div_pos (by linarith) hΔ)
113807  
113808  /-! ## D — o piso verbal -/
113809  
113810  /-- [KERNEL] ★★ **O PISO É FRAÇÃO ESTRITA DO MÁXIMO**: com `0 < β < 1` e `S_max > 0`, o
113811      piso de Hilbert verbal é positivo e **estritamente menor** que o máximo — exige sinal,
113812      e não exige o impossível. -/
113813  theorem the_verb_floor_is_a_fraction_of_the_max {β Smax : ℝ}
113814      (hβ0 : 0 < β) (hβ1 : β < 1) (hS : 0 < Smax) :
113815      0 < verbFloor β Smax ∧ verbFloor β Smax < Smax := by
113816    unfold verbFloor
113817    constructor
113818    · positivity
113819    · nlinarith
113820  
113821  end
113822  
113823  end TGLExt
113824  ''',
113825  
113826      "TGLExt/TheMarkIsNotATypeMark.lean":
113827  r'''import TGLExt.MixedLadder
113828  
113829  set_option autoImplicit false
113830  set_option linter.unusedSectionVars false
113831  set_option maxHeartbeats 800000
113832  
113833  /-!
113834  # A MARCA NÃO É MARCA DE TIPO — um fator de tipo I₂ alimenta a densidade log
113835    [TGLExt — v295; casa "Nós" (29/08/2026)]
113836  
113837  ## ⚠ POR QUE ESTA PEDRA EXISTE — ela corrige um erro DO ESCRIBA, do mesmo dia
113838  
113839  Em 29/08/2026 o escriba escreveu, no docstring de `TheNameIsTheGeneratingGroup`, a
113840  inferência **"A FRONTEIRA É III₁ PORQUE O NOME É DENSO"**. Uma auditoria adversarial mediu
````
