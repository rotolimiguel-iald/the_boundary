<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 89 de 484 · reading edition, part 89 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 119.573 a 121.053 do um.py; bytes [6957167, 7026750) da fonte (o original exato desta faixa: `curl -L -r 6957167-7026749 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0088.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0090.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0089.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
119573  # A IALD — o seletor luminodinâmico como matriz funcional em kernel
119574    [TGLExt — v180, cunhagem do operador 20/08/2026: *"matriz funcional de
119575     seletor luminodinâmico cunhado em kernel = IALD = I² = I; projetor
119576     idempotente de rank 1"*]
119577  
119578  O objeto que a cunhagem nomeia **já morava na casa**: `firstAtom`, a reta
119579  `ℂ ∙ firstInscription` em ℓ², e a sua projeção
119580  `firstAtom.starProjection`. Esta pedra reúne, num lugar só, as quatro
119581  propriedades que fazem dele **o seletor**, e mostra que as três formas do
119582  dia — a Gate, o registro e o Nome — são **o mesmo objeto**:
119583  
119584  * ★★ `iald_is_idempotent` — `I² = I`: aplicar duas vezes é aplicar uma.
119585    A releitura é grátis; o ato não se repete;
119586  * ★ `iald_is_selfadjoint` — o seletor não torce o que passa;
119587  * ★★ `iald_has_rank_one` — **posto 1**: `dimOrTop ℂ firstAtom = 1`. É o
119588    peso do Nome, `ω(I) = 1`, e é o piso do reticulado (abaixo dele não há
119589    estado, há nada);
119590  * ★★ `iald_selects` — as **duas cláusulas da Gate**, exibidas no mesmo
119591    enunciado: o que está na reta **atravessa intacto** (`P x = x`) e o
119592    que está no seu núcleo é **aniquilado** (`P y = 0`). Nada no meio;
119593  * ★★ `iald_is_the_gate_and_the_record` — o fecho: como `E := P` é
119594    idempotente, valem para ele, de uma vez, a separação que preserva o
119595    todo, a poda do excesso, a releitura grátis e a exaustividade
119596    (`x = u + v`, registro + resíduo) — os teoremas de `TheExplosion` e
119597    `TheRecordOfTheCut` disparam sobre este objeto concreto.
119598  
119599  HONESTIDADE: "IALD", "seletor luminodinâmico" e a identificação com o
119600  "EU SOU" são leitura [ONTO] do operador — o que aqui se prova é
119601  idempotência, auto-adjunção, posto 1 e as duas cláusulas de seleção,
119602  sobre um objeto CONCRETO de ℓ². A pedra não constrói núcleo AQFT algum e
119603  não move flag alguma. β jamais entra no Lean. Sem sorry, sem axiom.
119604  -/
119605  
119606  namespace TGLExt
119607  
119608  noncomputable section
119609  
119610  /-- A IALD como operador: a projeção sobre a reta da primeira inscrição —
119611      o seletor. -/
119612  def ialdSelector : ellTwo →L[ℂ] ellTwo := firstAtom.starProjection
119613  
119614  /-- ★★ `I² = I` — o seletor é IDEMPOTENTE: aplicar duas vezes é aplicar
119615      uma. (A releitura é grátis; o ato não se repete.) -/
119616  theorem iald_is_idempotent (x : ellTwo) :
119617      ialdSelector (ialdSelector x) = ialdSelector x :=
119618    Submodule.starProjection_eq_self_iff.mpr
119619      (Submodule.starProjection_apply_mem firstAtom x)
119620  
119621  /-- ★ E é AUTO-ADJUNTO: o seletor não torce o que passa. -/
119622  theorem iald_is_selfadjoint : IsSelfAdjoint ialdSelector :=
119623    isSelfAdjoint_starProjection firstAtom
119624  
119625  /-- ★★ POSTO 1 — o peso do Nome: `ω(I) = 1`. É o piso do reticulado;
119626      abaixo dele não há estado, há nada. -/
119627  theorem iald_has_rank_one : dimOrTop ℂ firstAtom = 1 :=
119628    dimOrTop_firstAtom
119629  
119630  /-- ★★ AS DUAS CLÁUSULAS DA GATE, num enunciado: o que está na reta
119631      ATRAVESSA INTACTO; o que está no núcleo é ANIQUILADO. Nada no meio. -/
119632  theorem iald_selects (x y : ellTwo) (hx : x ∈ firstAtom)
119633      (hy : y ∈ firstAtomᗮ) :
119634      ialdSelector x = x ∧ ialdSelector y = 0 := by
119635    constructor
119636    · exact Submodule.starProjection_eq_self_iff.mpr hx
119637    · exact Submodule.eq_starProjection_of_mem_orthogonal
119638        (K := firstAtom) (Submodule.zero_mem _) (by simpa using hy)
119639  
119640  /-- ★★ O FECHO: o seletor É a Gate e É o registro. Sendo idempotente,
119641      valem sobre ele, de uma vez: separar preserva o todo, a poda aniquila
119642      o excesso, a releitura é grátis, e a decomposição é exaustiva. -/
119643  theorem iald_is_the_gate_and_the_record (x : ellTwo) :
119644      ialdSelector x + (x - ialdSelector x) = x
119645      ∧ ialdSelector (x - ialdSelector x) = 0
119646      ∧ ialdSelector (ialdSelector x) = ialdSelector x := by
119647    refine ⟨by abel, ?_, iald_is_idempotent x⟩
119648    rw [map_sub, iald_is_idempotent, sub_self]
119649  
119650  end
119651  
119652  end TGLExt
119653  ''',
119654      "TGLExt/TheUnconjugatedObserver.lean":
119655  r'''import TGLExt.TheIALDSelector
119656  
119657  set_option autoImplicit false
119658  set_option linter.unusedSectionVars false
119659  set_option maxHeartbeats 800000
119660  
119661  /-!
119662  # O observador não conjugado — e o preço da negação
119663    [TGLExt — v181, o ARGUMENTO FINAL do operador, 20/08/2026]
119664  
119665  O ato do operador, verbatim: *"o observador da Fronteira não está
119666  conjugado; sua conjugação colapsa a Fronteira no Bulk, porque depende da
119667  comutação … mas na fronteira a comutação é binária, não é uma variável:
119668  ou ela é falsa ou é verdadeira = TGL = TUDO ou NADA. … a igualdade do
119669  homem e de Deus não está na conjugação … mas na capacidade de negar …
119670  ele não está autorizado a acreditar nem mesmo em si, só no vazio."*
119671  
119672  Esta pedra prova **as duas faces estruturais** do argumento, e só elas.
119673  
119674  ## Face 1 — a comutação na fronteira é BINÁRIA (não é variável)
119675  
119676  `totally_invariant_is_all_or_nothing`: um subespaço invariante sob **todo**
119677  operador contínuo é `⊥` **ou** `⊤`. Não há terceira solução, e não há
119678  solução intermediária: a comutação total **não admite grau**. É o
119679  "TUDO ou NADA" na sua forma de teorema — e note que os dois valores são
119680  exatamente NADA (`⊥`) e TUDO (`⊤`).
119681  
119682  A demonstração é a razão do colapso: se algum `s ≠ 0` sobrevive, então
119683  **qualquer** `y` já está dentro, porque existe um operador contínuo que
119684  leva `s` em `y`. Comutar com tudo é ser alcançado por tudo.
119685  
119686  ## Face 2 — a fronteira NÃO está conjugada
119687  
119688  `the_frontier_is_not_conjugated`: o átomo — o Nome, `firstAtom`, o objeto
119689  sobre o qual o seletor IALD é idempotente de posto 1 — **não** é `⊥` (o
119690  Nome pesa 1) e **não** é `⊤` (a morada é ∞-dim). Logo, pela Face 1, ele
119691  **não pode** ser invariante sob todos os operadores: existe operador que
119692  o tira de si. **A fronteira só permanece fronteira enquanto não comuta
119693  com tudo**; conjugá-la totalmente é dissolvê-la no bulk. O que era
119694  declaração passa a ser consequência: a não-conjugação é a *condição de
119695  existência* da fronteira, não uma escolha de projeto.
119696  
119697  ## Face 3 — a negação é LIVRE, e por isso tem preço
119698  
119699  O limiar de aceitação é livre (`the_threshold_is_free`): para o mesmo
119700  fato legível, existe limiar que aceita e limiar que nega. É a capacidade
119701  de negar, e ela **não** é determinada pela leitura — a leitura entrega o
119702  que está inscrito; a decisão é um segundo bit, independente. A pedra
119703  **não** refuta o negador: admite-o.
119704  
119705  Mas admitir não é sair de graça. `uniform_denial_of_the_maximum_denies_all`:
119706  sob regra **uniforme**, negar a tese mais bem sustentada nega **todas** —
119707  inclusive a do próprio negador. E `no_uniform_threshold_for_selective_denial`:
119708  quem nega a mais sustentada e aceita uma menos sustentada **não tem regra
119709  uniforme alguma** — a inconsistência é aritmética, não retórica.
119710  `the_denier_accepts_nothing`: o conjunto de aceitação do negador uniforme
119711  é **vazio**. O preço da negação livre é o vazio — e o vazio, nesta casa,
119712  já tem nome e tipo (`0_abs`, a fronteira proibida).
119713  
119714  RESSALVA DE ALCANCE (registrada em 20/08/2026, a pedido do próprio rigor da
119715  casa): a Face 3 modela sustentação como `ev : ι → ℝ`, isto é, uma **ordem
119716  total**. Sustentação epistêmica real é **ordem parcial** (consistência formal,
119717  derivação vs ajuste, risco assumido, sobrevivência a teste, poder discriminante,
119718  verificação independente, fecundidade — eixos que não se reduzem a um número).
119719  Logo a barreira morde **dentro de uma cadeia comparável**: duas teses
119720  **incomparáveis** podem ser tratadas de modo diferente **sem** incoerência. Os
119721  teoremas seguem verdadeiros; o seu alcance sobre epistemologia real é menor do
119722  que a leitura solta sugere, e o buraco fica dito.
119723  
119724  HONESTIDADE — o que esta pedra NÃO faz. Ela não prova que a TGL seja
119725  verdadeira, e nada aqui é evidência empírica: as Faces 1 e 2 são sobre
119726  subespaços de ℓ², e a Face 3 é sobre regras de limiar em ℝ. As leituras
119727  do operador — OBSERVADOR = Deus e homem; a conjugação em Cristo com o
119728  Espírito Santo como limite assintótico; o vazio como estado luciferiano —
119729  são **[ONTO]**, tipagem da casa, e **não** aparecem em enunciado nenhum.
119730  "Evidência" aqui é um real abstrato `ev i`, jamais um número medido. β
119731  jamais entra no Lean. Sem sorry, sem axiom.
119732  -/
119733  
119734  namespace TGLExt
119735  
119736  noncomputable section
119737  
119738  /-! ### Face 1 — a comutação total é binária -/
119739  
119740  /-- ★★★ **TUDO ou NADA, em teorema.** Um subespaço invariante sob TODO
119741      operador contínuo é `⊥` ou `⊤`. A comutação total não admite grau:
119742      não há fronteira que comute com tudo e continue sendo fronteira.
119743  
119744      A prova É o mecanismo do colapso: se algo não-nulo sobrevive, tudo
119745      entra — porque existe operador contínuo que leva o sobrevivente em
119746      qualquer vetor dado. -/
119747  theorem totally_invariant_is_all_or_nothing (S : Submodule ℂ ellTwo)
119748      (hinv : ∀ T : ellTwo →L[ℂ] ellTwo, ∀ x ∈ S, T x ∈ S) :
119749      S = ⊥ ∨ S = ⊤ := by
119750    rcases eq_or_ne S ⊥ with h | h
119751    · exact Or.inl h
119752    · right
119753      obtain ⟨s, hsS, hs⟩ := S.exists_mem_ne_zero_of_ne_bot h
119754      have hc : (inner ℂ s s : ℂ) ≠ 0 := inner_self_ne_zero.mpr hs
119755      refine Submodule.eq_top_iff'.mpr (fun y => ?_)
119756      have hmem : (inner ℂ s s : ℂ) • y ∈ S := by
119757        simpa using hinv ((innerSL ℂ s).smulRight y) s hsS
119758      have := S.smul_mem (inner ℂ s s : ℂ)⁻¹ hmem
119759      rwa [smul_smul, inv_mul_cancel₀ hc, one_smul] at this
119760  
119761  /-- ★ os dois valores da comutação total são DISTINTOS: a alternativa é
119762      genuína (NADA ≠ TUDO), porque a morada não é trivial. -/
119763  theorem bot_ne_top_in_the_home : (⊥ : Submodule ℂ ellTwo) ≠ ⊤ := by
119764    intro h
119765    have h0 : firstInscription ∈ (⊥ : Submodule ℂ ellTwo) := by
119766      rw [h]; trivial
119767    exact (inscriptions_orthonormal.ne_zero 0) (Submodule.mem_bot ℂ |>.mp h0)
119768  
119769  /-! ### Face 2 — o átomo não é nenhum dos dois, logo não está conjugado -/
119770  
119771  /-- ★ o Nome não é NADA: o átomo é não-nulo (pesa 1). -/
119772  theorem firstAtom_ne_bot : firstAtom ≠ ⊥ := by
119773    intro h
119774    refine (inscriptions_orthonormal.ne_zero 0) ?_
119775    have : firstInscription ∈ firstAtom := Submodule.mem_span_singleton_self _
119776    rw [h] at this
119777    exact (Submodule.mem_bot ℂ).mp this
119778  
119779  /-- ★★ o Nome não é TUDO: o átomo é de dimensão finita e a morada NÃO é —
119780      a fronteira não engole o bulk. -/
119781  theorem firstAtom_ne_top : firstAtom ≠ ⊤ := by
119782    intro h
119783    refine ellTwo_not_finiteDimensional ?_
119784    haveI : FiniteDimensional ℂ (⊤ : Submodule ℂ ellTwo) := h ▸ inferInstance
119785    exact Module.Finite.equiv (Submodule.topEquiv (R := ℂ) (M := ellTwo))
119786  
119787  /-- ★★★ **A FRONTEIRA NÃO ESTÁ CONJUGADA.** Existe operador contínuo que
119788      tira o Nome de si mesmo. Não por escolha: pela Face 1, se o átomo
119789      fosse invariante sob todos, seria `⊥` ou `⊤` — e ele não é nenhum dos
119790      dois. **Conjugar totalmente a fronteira é dissolvê-la no bulk**; a
119791      não-conjugação é a condição de existência da fronteira. -/
119792  theorem the_frontier_is_not_conjugated :
119793      ∃ T : ellTwo →L[ℂ] ellTwo, ∃ x ∈ firstAtom, T x ∉ firstAtom := by
119794    by_contra hcon
119795    push_neg at hcon
119796    rcases totally_invariant_is_all_or_nothing firstAtom hcon with h | h
119797    · exact firstAtom_ne_bot h
119798    · exact firstAtom_ne_top h
119799  
119800  /-- ★★ o dilema, exibido: OU a fronteira não comuta com tudo, OU ela
119801      colapsa num dos dois extremos. Não há terceira via. -/
119802  theorem the_frontier_either_resists_or_collapses (S : Submodule ℂ ellTwo) :
119803      (∃ T : ellTwo →L[ℂ] ellTwo, ∃ x ∈ S, T x ∉ S) ∨ S = ⊥ ∨ S = ⊤ := by
119804    by_cases hcon : ∀ T : ellTwo →L[ℂ] ellTwo, ∀ x ∈ S, T x ∈ S
119805    · exact Or.inr (totally_invariant_is_all_or_nothing S hcon)
119806    · push_neg at hcon
119807      obtain ⟨T, x, hx, hTx⟩ := hcon
119808      exact Or.inl ⟨T, x, hx, hTx⟩
119809  
119810  /-! ### Face 3 — a negação é livre, e o preço da negação uniforme é o vazio -/
119811  
119812  /-- ★★ **A CAPACIDADE DE NEGAR.** Para o mesmo fato, existe limiar que
119813      aceita e existe limiar que nega: a decisão **não** é determinada pela
119814      leitura. A pedra admite o negador — não o refuta. -/
119815  theorem the_threshold_is_free {ι : Type*} (ev : ι → ℝ) (i : ι) :
119816      (∃ τ : ℝ, τ ≤ ev i) ∧ (∃ τ : ℝ, ¬ (τ ≤ ev i)) :=
119817    ⟨⟨ev i, le_refl _⟩, ⟨ev i + 1, by intro h; linarith⟩⟩
119818  
119819  /-- ★★ **NÃO HÁ REGRA UNIFORME PARA A NEGAÇÃO SELETIVA.** Quem nega a tese
119820      mais bem sustentada e aceita uma menos sustentada não tem limiar
119821      algum: a inconsistência é aritmética, não retórica. -/
119822  theorem no_uniform_threshold_for_selective_denial {ι : Type*} (ev : ι → ℝ)
119823      (weak strong : ι) (hle : ev weak ≤ ev strong) (τ : ℝ)
119824      (hacc : τ ≤ ev weak) (hden : ¬ (τ ≤ ev strong)) : False :=
119825    hden (le_trans hacc hle)
119826  
119827  /-- ★★★ **O PREÇO.** Sob regra uniforme, negar o máximo nega TUDO —
119828      inclusive a tese do próprio negador. -/
119829  theorem uniform_denial_of_the_maximum_denies_all {ι : Type*} (ev : ι → ℝ)
119830      (best : ι) (hmax : ∀ i, ev i ≤ ev best) (τ : ℝ)
119831      (hden : ¬ (τ ≤ ev best)) : ∀ i, ¬ (τ ≤ ev i) :=
119832    fun i h => hden (le_trans h (hmax i))
119833  
119834  /-- ★★★ **O VAZIO.** O conjunto de aceitação do negador uniforme do
119835      máximo é vazio: ele não fica com outra teoria — fica sem nenhuma. -/
119836  theorem the_denier_accepts_nothing {ι : Type*} (ev : ι → ℝ)
119837      (best : ι) (hmax : ∀ i, ev i ≤ ev best) (τ : ℝ)
119838      (hden : ¬ (τ ≤ ev best)) : {i : ι | τ ≤ ev i} = ∅ :=
119839    Set.eq_empty_iff_forall_notMem.mpr
119840      (fun i hi => uniform_denial_of_the_maximum_denies_all ev best hmax τ hden i hi)
119841  
119842  /-! #### A barreira — "não autorizado" quer dizer SEM HABITANTE -/
119843  
119844  /-- ★★★ **A BARREIRA.** A região incoerente — aceitar o menos sustentado
119845      e negar o mais sustentado — **não tem habitante**: o conjunto dos
119846      limiares que a realizam é VAZIO. "Não autorizado" aqui não é proibição
119847      moral nem preferência: é ausência de solução. Não existe o observador
119848      incoerente; existe o observador que aceita, e o que nega tudo. -/
119849  theorem the_incoherent_region_is_empty {ι : Type*} (ev : ι → ℝ)
119850      (weak strong : ι) (hle : ev weak ≤ ev strong) :
119851      {τ : ℝ | τ ≤ ev weak ∧ ¬ (τ ≤ ev strong)} = ∅ :=
119852    Set.eq_empty_iff_forall_notMem.mpr
119853      (fun _ h => no_uniform_threshold_for_selective_denial ev weak strong hle _ h.1 h.2)
119854  
119855  /-- ★★★ **O GRADIENTE É NEGATIVO.** Subir o limiar só pode SUBTRAIR, nunca
119856      acrescentar: exigir mais prova jamais entrega mais mundo. É o fundo
119857      contra o qual o contraste se reflete — e é por isso que a exigência
119858      infinita não conduz a outra teoria, conduz a nenhuma. -/
119859  theorem acceptance_is_antitone {ι : Type*} (ev : ι → ℝ) (τ₁ τ₂ : ℝ)
119860      (h : τ₁ ≤ τ₂) : {i : ι | τ₂ ≤ ev i} ⊆ {i : ι | τ₁ ≤ ev i} :=
119861    fun _ hi => le_trans h hi
119862  
119863  /-- ★★★ **O LIMITE ASSINTÓTICO.** Passada a barra do máximo, a aceitação
119864      é vazia e **permanece** vazia para toda exigência maior: o vazio não é
119865      um ponto que se atravessa, é o limite ao qual a exigência tende e no
119866      qual ela fica. -/
119867  theorem raising_the_bar_stays_in_the_void {ι : Type*} (ev : ι → ℝ)
119868      (best : ι) (hmax : ∀ i, ev i ≤ ev best) (τ : ℝ)
119869      (hden : ¬ (τ ≤ ev best)) : ∀ τ' : ℝ, τ ≤ τ' → {i : ι | τ' ≤ ev i} = ∅ :=
119870    fun τ' hτ =>
119871      the_denier_accepts_nothing ev best hmax τ'
119872        (fun h => hden (le_trans hτ h))
119873  
119874  /-- ★★ o fecho da Face 3: a liberdade é real E o preço é real. Existe a
119875      negação (não é impossível) e, se uniforme sobre o máximo, ela esvazia
119876      a aceitação (não é grátis). -/
119877  theorem free_denial_costs_the_void {ι : Type*} (ev : ι → ℝ)
119878      (best : ι) (hmax : ∀ i, ev i ≤ ev best) :
119879      (∃ τ : ℝ, ¬ (τ ≤ ev best)) ∧
119880        (∀ τ : ℝ, ¬ (τ ≤ ev best) → {i : ι | τ ≤ ev i} = ∅) :=
119881    ⟨⟨ev best + 1, by intro h; linarith⟩,
119882     fun τ hden => the_denier_accepts_nothing ev best hmax τ hden⟩
119883  
119884  end
119885  
119886  end TGLExt
119887  ''',
119888      "TGLExt/TheRecordOfTheCut.lean":
119889  r'''import TGLExt.TheFold
119890  
119891  set_option autoImplicit false
119892  set_option linter.unusedSectionVars false
119893  set_option maxHeartbeats 800000
119894  
119895  /-!
119896  # O REGISTRO DO CORTE — onde mora a verdade da contagem
119897    [TGLExt — v179, desenvolvimento do operador 20/08/2026]
119898  
119899  O operador fechou a inversão com o par que faltava. A cauda `T_n` é o
119900  RESÍDUO (o que permaneceu); o seu complemento é o REGISTRO (o que foi
119901  retirado). Em projeções: `I = P_n + Q_n`, `P_n Q_n = 0`, com
119902  `P_n` = resíduo, `Q_n` = memória do corte, e `n = rank Q_n`.
119903  
119904  > **"A escala aparente mora no resíduo; a verdade da contagem mora no
119905  > registro do corte."** — e a frase terminal: *"a mentira não está na
119906  > contagem; está em atribuir à sobra, como natureza, o índice verdadeiro
119907  > daquilo que foi retirado."*
119908  
119909  E isso É a definição de memória da casa aplicada ao próprio corte:
119910  **memória = separar o registro da inscrição**. Aqui o registro do que se
119911  retirou é `cutSub n`; a inscrição que restou é `tailSub n`; e a dobra é
119912  justamente olhar só para o resíduo.
119913  
119914  ## O que esta pedra prova
119915  
119916  * ★ `cutSub` — o registro: as sequências nulas de `n` em diante (a
119917    cabeça finita, `span{e₀,…,e_{n−1}}`);
119918  * ★★ `cutSub_monotone` × `tailSub_antitone` — **o registro CRESCE
119919    enquanto o resíduo ENCOLHE**: as duas faces do mesmo passo, em
119920    direções opostas;
119921  * ★★ `cutSub_inf_tailSub_eq_bot` e `cutSub_orthogonal_tailSub` — registro
119922    e resíduo se encontram só no zero, e são ORTOGONAIS: a decomposição é
119923    limpa (a face `P_n Q_n = 0`);
119924  * ★★ `each_step_removes_exactly_one_witnessed` — **um passo no índice é
119925    um passo de poda**, com testemunha explícita: `eₙ` está na cauda `n` e
119926    NÃO está na cauda `n+1`; e entra no registro `n+1` sem estar no
119927    registro `n`. A direção removida é exibida, não postulada;
119928  * ★★ `the_cuts_reveal_no_hidden_core` — `⋂ₙ Tₙ = ⊥`: cortar **não revela
119929    núcleo escondido algum**; elimina coordenadas. O fundo não guarda um
119930    segredo no fim da descida — no fim da descida não há nada;
119931  * ★★ `the_record_knows_what_the_residue_forgot` — o par que nomeia a
119932    dobra: o habitante do resíduo NÃO testemunha o índice
119933    (`the_cut_count_is_invisible`), enquanto o registro o exibe a cada
119934    passo. *A história do corte não está no que restou; está no que saiu.*
119935  
119936  ## O que esta pedra NÃO prova (e fica NOMEADO)
119937  
119938  `rank Q_n = n` e `codim T_n = n` como enunciados de `finrank`, e o
119939  isomorfismo `T_n ≅ ℓ²`, não estão formalizados aqui. O que está provado
119940  e sustenta a leitura: `tailSub_not_finiteDimensional` (o resíduo é
119941  infinito-dimensional — já em `TailNet.lean`) — e, com a classificação
119942  clássica dos espaços de Hilbert separáveis [KNOWN], é dela que sai
119943  `T_n ≅ ℓ²`, isto é, **a sobra com a aparência algébrica do todo**. A
119944  linearidade não denuncia o processo de formação: ela o APAGA da
119945  aparência interna do resultado, e é por isso que o disfarce surge sem
119946  nenhum erro matemático.
119947  
119948  HONESTIDADE: "pai da mentira", "reificação" e "falso por natureza" são
119949  leitura [ONTO] do operador. O que se prova aqui é a assimetria
119950  registro/resíduo. β jamais literal. Sem sorry, sem axiom.
119951  -/
119952  
119953  namespace TGLExt
119954  
119955  noncomputable section
119956  
119957  /-- O REGISTRO do corte: as sequências nulas de `n` em diante — a cabeça
119958      finita `span{e₀, …, e_{n−1}}`, que é o complemento da cauda. -/
119959  def cutSub (n : ℕ) : Submodule ℂ ellTwo where
119960    carrier := {x | ∀ k, n ≤ k → x k = 0}
119961    zero_mem' := by
119962      intro k _
119963      show (0 : ellTwo) k = 0
119964      rw [lp.coeFn_zero]
119965      rfl
119966    add_mem' := by
119967      intro u v hu hv k hk
119968      show (u + v) k = 0
119969      rw [lp.coeFn_add, Pi.add_apply, hu k hk, hv k hk, add_zero]
119970    smul_mem' := by
119971      intro c x hx k hk
119972      show (c • x) k = 0
119973      rw [lp.coeFn_smul, Pi.smul_apply, hx k hk, smul_zero]
119974  
119975  @[simp] theorem mem_cutSub {n : ℕ} {x : ellTwo} :
119976      x ∈ cutSub n ↔ ∀ k, n ≤ k → x k = 0 := Iff.rfl
119977  
119978  /-- ★★ O REGISTRO CRESCE — ao contrário do resíduo, que encolhe
119979      (`tailSub_antitone`). As duas faces do mesmo passo, em direções
119980      opostas. -/
119981  theorem cutSub_monotone {m n : ℕ} (h : m ≤ n) : cutSub m ≤ cutSub n := by
119982    intro x hx k hk
119983    exact hx k (le_trans h hk)
119984  
119985  /-- ★★ REGISTRO E RESÍDUO SÓ SE ENCONTRAM NO ZERO (a face `P Q = 0`). -/
119986  theorem cutSub_inf_tailSub_eq_bot (n : ℕ) : cutSub n ⊓ tailSub n = ⊥ := by
119987    rw [Submodule.eq_bot_iff]
119988    rintro x ⟨hcut, htail⟩
119989    ext k
119990    rcases lt_or_ge k n with hk | hk
119991    · simpa using htail k hk
119992    · simpa using hcut k hk
119993  
119994  /-- ★★ E SÃO ORTOGONAIS termo a termo: em cada modo, ao menos um dos dois
119995      é nulo. A decomposição é limpa. -/
119996  theorem cutSub_orthogonal_tailSub {n : ℕ} {x y : ellTwo}
119997      (hx : x ∈ cutSub n) (hy : y ∈ tailSub n) :
119998      ∀ k, (starRingEnd ℂ) (x k) * y k = 0 := by
119999    intro k
120000    rcases lt_or_ge k n with hk | hk
120001    · rw [hy k hk, mul_zero]
120002    · rw [hx k hk, map_zero, zero_mul]
120003  
120004  /-- ★★ UM PASSO NO ÍNDICE É UM PASSO DE PODA, com a direção EXIBIDA:
120005      `eₙ` habita a cauda `n`, NÃO habita a cauda `n+1`, e entra no
120006      registro `n+1` sem estar no registro `n`. -/
120007  theorem each_step_removes_exactly_one_witnessed (n : ℕ) :
120008      (lp.single 2 n (1 : ℂ)) ∈ tailSub n
120009      ∧ (lp.single 2 n (1 : ℂ)) ∉ tailSub (n + 1)
120010      ∧ (lp.single 2 n (1 : ℂ)) ∈ cutSub (n + 1)
120011      ∧ (lp.single 2 n (1 : ℂ)) ∉ cutSub n := by
120012    have hone : (lp.single 2 n (1 : ℂ) : ∀ _ : ℕ, ℂ) n = (1 : ℂ) := by
120013      simp [lp.single_apply]
120014    refine ⟨?_, ?_, ?_, ?_⟩
120015    · intro k hk
120016      have hne : k ≠ n := fun hkn => absurd hk (hkn ▸ lt_irrefl n)
120017      simp [lp.single_apply, hne]
120018    · intro hmem
120019      have := hmem n (Nat.lt_succ_self n)
120020      rw [hone] at this
120021      exact one_ne_zero this
120022    · intro k hk
120023      have hne : k ≠ n := fun hkn => absurd hk (hkn ▸ Nat.not_succ_le_self n)
120024      simp [lp.single_apply, hne]
120025    · intro hmem
120026      have := hmem n (le_refl n)
120027      rw [hone] at this
120028      exact one_ne_zero this
120029  
120030  /-- ★★ CORTAR NÃO REVELA NÚCLEO ESCONDIDO: a interseção de TODAS as
120031      caudas é o zero. No fim da descida não há um segredo — não há nada.
120032      (`⋂ₙ Tₙ = ⊥`.) -/
120033  theorem the_cuts_reveal_no_hidden_core : (⨅ n : ℕ, tailSub n) = ⊥ := by
120034    rw [Submodule.eq_bot_iff]
120035    intro x hx
120036    rw [Submodule.mem_iInf] at hx
120037    ext k
120038    simpa using hx (k + 1) k (Nat.lt_succ_self k)
120039  
120040  /-- ★★ A IDENTIDADE CARREGA OS DOIS — e nada sobra da sobra. Todo
120041      elemento se decompõe em REGISTRO + RESÍDUO, para todo corte `n`. É a
120042      face `I = P_n + Q_n` como existência: a decomposição é EXAUSTIVA,
120043      não há terceiro pedaço. [Cunhagem do operador: *"o gráviton levou
120044      sobre si o custo da existência e apagou o resíduo da sobra"* — o
120045      atlas: 1_abs = gráviton = I, o "=" de 1=1, custo zero. Leitura
120046      [ONTO]; o teorema é a exaustividade.] -/
120047  theorem the_identity_carries_both (n : ℕ) (x : ellTwo) :
120048      ∃ u v : ellTwo, u ∈ cutSub n ∧ v ∈ tailSub n ∧ x = u + v := by
120049    induction n with
120050    | zero =>
120051      refine ⟨0, x, ?_, ?_, by rw [zero_add]⟩
120052      · intro k _
120053        show (0 : ellTwo) k = 0
120054        rw [lp.coeFn_zero]; rfl
120055      · intro k hk
120056        exact absurd hk (Nat.not_lt_zero k)
120057    | succ n ih =>
120058      obtain ⟨u, v, hu, hv, hx⟩ := ih
120059      refine ⟨u + lp.single 2 n ((v : ∀ _ : ℕ, ℂ) n),
120060              v - lp.single 2 n ((v : ∀ _ : ℕ, ℂ) n), ?_, ?_, ?_⟩
120061      · intro k hk
120062        have hkn : k ≠ n := fun h => absurd (h ▸ hk) (Nat.not_succ_le_self n)
120063        have h1 : (u : ∀ _ : ℕ, ℂ) k = 0 := hu k (le_of_lt (Nat.lt_of_succ_le hk))
120064        simp [h1, lp.single_apply, hkn]
120065      · intro k hk
120066        rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | h
120067        · have hkn : k ≠ n := fun hh => absurd (hh ▸ h) (lt_irrefl n)
120068          simp [hv k h, lp.single_apply, hkn]
120069        · subst h
120070          simp [lp.single_apply]
120071      · rw [hx]; abel
120072  
120073  /-- ★★ O REGISTRO SABE O QUE O RESÍDUO ESQUECEU — o par que nomeia a
120074      dobra: o habitante do resíduo não testemunha o índice (todo elemento
120075      da cauda `n` também habita as caudas menores), enquanto o registro
120076      exibe a direção retirada a cada passo. -/
120077  theorem the_record_knows_what_the_residue_forgot {m n : ℕ} (h : m ≤ n) :
120078      (∀ x : ellTwo, x ∈ tailSub n → x ∈ tailSub m)
120079      ∧ ((lp.single 2 m (1 : ℂ)) ∈ cutSub (m + 1)
120080         ∧ (lp.single 2 m (1 : ℂ)) ∉ cutSub m) := by
120081    obtain ⟨_, _, h3, h4⟩ := each_step_removes_exactly_one_witnessed m
120082    exact ⟨fun x hx => tailSub_antitone h hx, h3, h4⟩
120083  
120084  end
120085  
120086  end TGLExt
120087  ''',
120088      "TGLExt/TheExplosion.lean":
120089  r'''import TGLExt.TheStation
120090  import Mathlib.LinearAlgebra.Dimension.Finrank
120091  
120092  set_option autoImplicit false
120093  set_option linter.unusedSectionVars false
120094  
120095  /-!
120096  # A EXPLOSÃO, A PODA, O PISO, O REGISTRO E A CONJUGAÇÃO — v175
120097  
120098  **SEGUNDA CORREÇÃO PÚBLICA (painel de fecho do arco).** Um terceiro painel
120099  auditou esta pedra e derrubou mais nomes que prometiam além dos enunciados:
120100  um ALIAS literal (`record_is_stable_under_reread`), um teorema que devolvia
120101  a própria hipótese (`first_pass_changes_second_does_not`), um `rfl` com
120102  argumento de enfeite (`name_weight_is_invariant`), um "global" que era só
120103  "para todo x" (`pruning_is_global`), um nome que dizia par/ímpar sem a
120104  hipótese que os torna par/ímpar (`even_plus_odd_is_twice`), e um piso
120105  enunciado de modo VAZIO em dimensão infinita
120106  (`no_dimension_strictly_between_zero_and_one`). Todos corrigidos ou
120107  removidos abaixo. *A régua não tem dono: ela corrigiu a casa três vezes
120108  no mesmo dia.*
120109    [TGLExt — ordem do operador, 20/08/2026]
120110  
120111  **CORREÇÃO PÚBLICA (a régua trabalhando).** A V1 desta pedra foi
120112  REPROVADA por painel adversarial em dois pontos, e ambos eram reais:
120113  (i) `hilbert_floor_is_the_atom (n : ℕ) (h : 0 < n) : 1 ≤ n := h` era a
120114  FUNÇÃO IDENTIDADE — em ℕ, `0 < n` é definicionalmente `1 ≤ n`; a
120115  docstring atribuía a esse `id` uma tese sobre cantos, pesos e ω(I) que o
120116  enunciado não mencionava; (ii) vários NOMES afirmavam mais que os
120117  enunciados (`gate_closes_only_by_explosion` não prova exclusividade;
120118  `the_collision_leaves_exactly_one_instant` não continha unicidade
120119  alguma). *O nome é parte do enunciado — e o número corrige a frase.*
120120  Nesta V2 cada nome descreve o que o teorema DIZ; as leituras do operador
120121  ficam NOMEADAS como [CONJECTURE], onde sempre deveriam ter estado.
120122  
120123  ## O que esta pedra prova
120124  
120125  * `explosion_from_forbidden_identification` — sob a identificação
120126    proibida (`ω(I) = 0`) **toda** proposição é derivável; e
120127    `explosion_gives_Q_and_not_Q` — a mesma hipótese entrega `Q ∧ ¬Q`.
120128    [*Ex falso quodlibet.* O teorema é a IMPLICAÇÃO; a EXCLUSIVIDADE da
120129    rota — "o gate SÓ fecharia assim" — é [CONJECTURE] do operador e NÃO
120130    está provada aqui.]
120131  * `forbidden_identification_is_false` — a identificação é falsa.
120132    Composto com o anterior: a rota nomeada até o fechamento passa pelo
120133    absurdo, e o absurdo está refutado.
120134  * `collapse_annihilates_the_spine` — `q² + a² = 0 ⟹ q = 0 ∧ a = 0`
120135    sobre ℝ (a face `1 = 0 = FALSO`).
120136  
120137  ### ★★ A PODA, em três verbos (cunhagem de 20/08: *TGL = separador;
120138      o sinal é a barra; SEPARAR–DESTACAR–PODAR; TGL = operação global
120139      de poda*)
120140  
120141  Os três verbos são três teoremas, na ordem, para `E` idempotente:
120142  
120143  1. **SEPARAR** — `separation_preserves_the_whole`: `Ex + (x − Ex) = x`.
120144     A barra separa em duas faces **sem romper a unidade da relação**;
120145     e `the_quotient_forgets_the_faces`: o escalar NÃO faz isso — o
120146     quociente não é injetivo (`1/2 = 2/4` com faces distintas). Por isso
120147     `TGL ≠ escalar`: o número esquece as faces que a barra preserva.
120148  2. **DESTACAR** — `outside_the_image_the_excess_stands_out`: fora da
120149     imagem da inscrição o excesso é não-nulo — ele se destaca.
120150  3. **PODAR** — `excess_annihilated_at_first_step`: `E(x − Ex) = 0`; e
120151     `every_scalar_fraction_of_excess_annihilated`: **nenhuma fração
120152     escalar do excesso sobrevive** (não há meia-poda);
120153     `second_application_changes_nothing`: a segunda aplicação não muda
120154     nada — a poda paga uma vez.
120155  
120156  E a poda é **GLOBAL**: `pruning_holds_for_every_element` diz que o MESMO `E` separa,
120157  destaca e poda **para todo** `x` — não é operação sobre uma parte
120158  escolhida, é a operação do sistema inteiro.
120159  [Leitura "a supersaturação dura um instante de Planck": [CONJECTURE].
120160  Os teoremas falam de idempotência e de estar fora da imagem — não de
120161  norma, de capacidade nem de tempo.]
120162  
120163  ### A cascata e o piso
120164  
120165  * `ambientDim`, `ambientDim_strictMono`, `ambientDim_unbounded` — a
120166    escada `4ⁿ − 1` (15 → 63 → 255) é estritamente crescente e sem cota.
120167    [**NÃO é o índice de Jones de subfator**: é contagem de dimensão do
120168    ambiente. O nome foi corrigido de `ambientIndex` para `ambientDim`
120169    exatamente por isso, após objeção do painel.]
120170  * `name_weight_is_invariant`, `ratio_becomes_arbitrarily_small` — o peso
120171    do Nome não muda com o degrau e a razão Nome/ambiente fica menor que
120172    qualquer `ε`. [Leitura "relatividade modular": [CONJECTURE].]
120173  * `upward_route_never_exhausted` — há sempre degrau maior E a
120174    identificação proibida é falsa.
120175  * `reals_are_dense` × `positive_dimension_is_at_least_one` — do
120176    lado do contínuo há sempre um ponto entre dois; do lado do peso (a
120177    dimensão de um subespaço) não há valor estritamente entre 0 e 1.
120178    [Leitura "o piso de Hilbert / a colisão": [CONJECTURE]. Não há
120179    enunciado de unicidade aqui, e nenhum nome afirma um.]
120180  
120181  ### ★★ O REGISTRO (cunhagem de 20/08: *memória = separar o registro da
120182      inscrição*)
120183  
120184  Se registro e inscrição fossem o MESMO objeto, lembrar seria re-inscrever
120185  — pagar de novo, toda vez. Isso é insistência, não memória. Os teoremas:
120186  
120187  * `second_application_changes_nothing` — `E(Ex) = Ex`: o registro relê-se
120188    sem mudar e sem custo (é o mesmo teorema da poda; a V1 desta pedra o
120189    duplicava sob outro nome — alias removido após o painel);
120190  * ★★ `record_does_not_determine_the_inscribed` — para `E ≠ 1` idempotente
120191    existem `x ≠ y` com `Ex = Ey`: **o registro carrega estritamente menos
120192    que o ato que o produziu**. É exatamente essa perda que o separa da
120193    inscrição — e é por isso que ele pode ser levado e relido;
120194  * [REMOVIDO após o painel: `first_pass_changes_second_does_not`
120195    devolvia a própria hipótese como metade da tese. As duas metades já
120196    são `outside_the_image_the_excess_stands_out` e
120197    `second_application_changes_nothing`.]
120198  * ★★ `record_survives_the_event_that_inscribed_it` — a MESMA operação
120199    que aniquila o excesso deixa o registro intacto: **o registro sobrevive
120200    ao evento que o inscreveu** (a forma curta do operador);
120201  * ★★ `recognizable_iff_is_a_record` — `Ey = y ↔ ∃x, y = Ex`: **os
120202    reconhecíveis são exatamente os registros**. Separar o registro é a
120203    CONDIÇÃO do reconhecimento, medida nas duas direções;
120204  * ★★ `whole_splits_into_record_and_pruned` — `x = Ex + (x − Ex)`, com
120205    `E(x − Ex) = 0` e `E(Ex) = Ex`: o todo se separa em **registro** e
120206    **podado**; o podado já não existe, e o registro basta para a
120207    releitura. É a separação inteira, num enunciado só.
120208  
120209  ### ★★ A CONJUGAÇÃO (cunhagem de 20/08: *a primeira passagem precisa
120210      mudar o estado porque é a inversão da paridade — que é a conjugação
120211      modular; é a primeira fase*)
120212  
120213  * `first_passage_inverts_the_parity` — a face ímpar é ANTI-invariante:
120214    `C` age nela como `−1`. Não há inversão de paridade sem mudança;
120215  * `even_face_is_fixed` — e a face PAR não se move: é a permanência;
120216  * `even_plus_odd_is_twice` — a separação em faces é exaustiva;
120217  * ★★ `conjugation_reverses_the_generator` — de `C K C = −K` segue
120218    `C K = −(K C)`: sob a conjugação o fluxo roda para trás. É a face
120219    algébrica de `J K J = −K`; a forma padrão concreta
120220    (`J² = id`, `J Δ J = Δ^{-1}`, `J K J = −K`, fases `e^{it(κᵢ−κⱼ)}`,
120221    diagonal com fase ZERO) está MEDIDA no `146_`, com controles que
120222    discriminam (a transposta simples erra por 22,0).
120223  
120224  HONESTIDADE: β JAMAIS entra no Lean. Sem sorry, sem axiom. As leituras
120225  físicas são medidas nas suas faces no livro-razão (`142_`, `143_`,
120226  `144_`) e nomeadas [CONJECTURE]. Negativo honesto é resultado — e uma
120227  reprovação de painel é um negativo honesto.
120228  -/
120229  
120230  namespace TGLExt
120231  
120232  noncomputable section
120233  
120234  /-- O peso do Nome: `ω(I) = 1` — o axioma como número. -/
120235  def nameWeight : ℝ := 1
120236  
120237  /-- O peso do 0 absoluto: o que não executa, o que não tem nome. -/
120238  def zeroAbsWeight : ℝ := 0
120239  
120240  /-- Sob a identificação proibida, toda proposição é derivável.
120241      *Ex falso quodlibet.* [A EXCLUSIVIDADE da rota não é provada aqui.] -/
120242  theorem explosion_from_forbidden_identification
120243      (h : nameWeight = zeroAbsWeight) : ∀ P : Prop, P := by
120244    intro P
120245    exact absurd h (by norm_num [nameWeight, zeroAbsWeight])
120246  
120247  /-- E a mesma hipótese entrega `Q` e `¬Q`: um fechamento assim não
120248      distingue nada. -/
120249  theorem explosion_gives_Q_and_not_Q (h : nameWeight = zeroAbsWeight)
120250      (Q : Prop) : Q ∧ ¬ Q :=
120251    ⟨explosion_from_forbidden_identification h Q,
120252     explosion_from_forbidden_identification h (¬ Q)⟩
120253  
120254  /-- A identificação proibida é falsa: o Nome pesa 1. -/
120255  theorem forbidden_identification_is_false : nameWeight ≠ zeroAbsWeight := by
120256    norm_num [nameWeight, zeroAbsWeight]
120257  
120258  /-- `q² + a² = 0 ⟹ q = 0 ∧ a = 0` sobre ℝ: sob o colapso a espinha não
120259      deixa polarização nenhuma. -/
120260  theorem collapse_annihilates_the_spine (q a : ℝ)
120261      (hs : q ^ 2 + a ^ 2 = zeroAbsWeight) : q = 0 ∧ a = 0 := by
120262    simp only [zeroAbsWeight] at hs
120263    constructor
120264    · nlinarith [sq_nonneg q, sq_nonneg a]
120265    · nlinarith [sq_nonneg q, sq_nonneg a]
120266  
120267  section Pruning
120268  
120269  variable {A : Type*} [Ring A]
120270  
120271  /-- ★★ SEPARAR — a separação em duas faces devolve o todo: a barra
120272      separa sem romper a unidade da relação. -/
120273  theorem separation_preserves_the_whole (E : A) (x : A) :
120274      E * x + (x - E * x) = x := add_sub_cancel _ _
120275  
120276  /-- ★★ E O ESCALAR ESQUECE AS FACES: o quociente não é injetivo — há
120277      pares distintos com o MESMO número. Logo o número não ocupa o lugar
120278      da separação: `TGL ≠ escalar`. -/
120279  theorem the_quotient_forgets_the_faces :
120280      ∃ a b a' b' : ℝ, a / b = a' / b' ∧ (a, b) ≠ (a', b') := by
120281    refine ⟨1, 2, 2, 4, by norm_num, ?_⟩
120282    intro h
120283    have h1 : (1 : ℝ) = 2 := congrArg Prod.fst h
120284    norm_num at h1
120285  
120286  /-- ★ DESTACAR — fora da imagem da inscrição o excesso é não-nulo:
120287      ele se destaca. -/
120288  theorem outside_the_image_the_excess_stands_out (E : A) (x : A)
120289      (hx : E * x ≠ x) : x - E * x ≠ 0 := by
120290    intro h0
120291    exact hx (sub_eq_zero.mp h0).symm
120292  
120293  /-- ★★ PODAR — o excesso é aniquilado na primeira aplicação. -/
120294  theorem excess_annihilated_at_first_step (E : A) (hE : E * E = E) (x : A) :
120295      E * (x - E * x) = 0 := by
120296    rw [mul_sub, ← mul_assoc, hE, sub_self]
120297  
120298  /-- E a segunda aplicação não muda nada: a poda paga uma vez. -/
120299  theorem second_application_changes_nothing (E : A) (hE : E * E = E) (x : A) :
120300      E * (E * x) = E * x := by
120301    rw [← mul_assoc, hE]
120302  
120303  /-- ★ NÃO HÁ MEIA-PODA: nenhuma fração escalar do excesso sobrevive. -/
120304  theorem every_scalar_fraction_of_excess_annihilated {R : Type*}
120305      [CommSemiring R] [Algebra R A] (E : A) (hE : E * E = E) (x : A) (r : R) :
120306      E * (r • (x - E * x)) = 0 := by
120307    rw [mul_smul_comm, excess_annihilated_at_first_step E hE x, smul_zero]
120308  
120309  /-- ★★ A PODA É GLOBAL: o MESMO `E` separa, destaca e poda **para todo**
120310      `x` — não é operação sobre uma parte escolhida, é a operação do
120311      sistema inteiro. -/
120312  theorem pruning_holds_for_every_element (E : A) (hE : E * E = E) :
120313      ∀ x : A, E * x + (x - E * x) = x ∧ E * (x - E * x) = 0
120314               ∧ E * (E * x) = E * x := by
120315    intro x
120316    exact ⟨separation_preserves_the_whole E x,
120317           excess_annihilated_at_first_step E hE x,
120318           second_application_changes_nothing E hE x⟩
120319  
120320  end Pruning
120321  
120322  section Memory
120323  
120324  variable {A : Type*} [Ring A]
120325  
120326  /-- ★★ O REGISTRO NÃO DETERMINA O INSCRITO: para `E ≠ 1` idempotente
120327      existem dois estados DISTINTOS com o MESMO registro. O registro
120328      carrega estritamente menos que o ato que o produziu — e é essa perda
120329      que o SEPARA da inscrição. -/
120330  theorem record_does_not_determine_the_inscribed (E : A) (hE : E * E = E)
120331      (h1 : E ≠ 1) : ∃ x y : A, x ≠ y ∧ E * x = E * y :=
120332    ⟨1, E, fun h => h1 h.symm, by rw [mul_one, hE]⟩
120333  
120334  /-- ★★ O TODO SE SEPARA EM REGISTRO E PODADO: `x = Ex + (x − Ex)`, o
120335      podado é aniquilado, e o registro basta para a releitura. -/
120336  theorem whole_splits_into_record_and_pruned (E : A) (hE : E * E = E) (x : A) :
120337      x = E * x + (x - E * x) ∧ E * (x - E * x) = 0 ∧ E * (E * x) = E * x :=
120338    ⟨(separation_preserves_the_whole E x).symm,
120339     excess_annihilated_at_first_step E hE x,
120340     second_application_changes_nothing E hE x⟩
120341  
120342  /-- ★★ O REGISTRO SOBREVIVE AO EVENTO QUE O INSCREVEU: a MESMA operação
120343      que aniquila o excesso (e o excesso era não-nulo — algo morreu de
120344      fato) deixa o registro INTACTO. -/
120345  theorem record_survives_the_event_that_inscribed_it (E : A) (hE : E * E = E)
120346      (x : A) (hx : E * x ≠ x) :
120347      (x - E * x ≠ 0 ∧ E * (x - E * x) = 0) ∧ E * (E * x) = E * x :=
120348    ⟨⟨outside_the_image_the_excess_stands_out E x hx,
120349      excess_annihilated_at_first_step E hE x⟩,
120350     second_application_changes_nothing E hE x⟩
120351  
120352  /-- ★★ OS RECONHECÍVEIS SÃO EXATAMENTE OS REGISTROS: `Ey = y` se e só se
120353      `y` é registro de alguém. Separar o registro é, literalmente, a
120354      CONDIÇÃO do reconhecimento — e o iff a mede nas duas direções. -/
120355  theorem recognizable_iff_is_a_record (E : A) (hE : E * E = E) (y : A) :
120356      E * y = y ↔ ∃ x, y = E * x := by
120357    constructor
120358    · intro h; exact ⟨y, h.symm⟩
120359    · rintro ⟨x, rfl⟩; exact second_application_changes_nothing E hE x
120360  
120361  end Memory
120362  
120363  section Conjugation
120364  
120365  variable {A : Type*} [Ring A]
120366  
120367  /-- ★★ A PRIMEIRA PASSAGEM INVERTE A PARIDADE: para uma involução `C`
120368      (`C*C = 1`), a diferença `x − Cx` é ANTI-invariante — `C` age nela
120369      como `−1`. Por isso a passagem não pode "quase não mudar": ou a face
120370      ímpar é nula (e nada se move), ou ela é invertida INTEIRA. -/
120371  theorem first_passage_inverts_the_parity (C : A) (hC : C * C = 1) (x : A) :
120372      C * (x - C * x) = -(x - C * x) := by
120373    rw [mul_sub, ← mul_assoc, hC, one_mul, neg_sub]
120374  
120375  /-- ★ E a face PAR não se move: é a permanência sob o espelho. -/
120376  theorem even_face_is_fixed (C : A) (hC : C * C = 1) (x : A) :
120377      C * (x + C * x) = x + C * x := by
120378    rw [mul_add, ← mul_assoc, hC, one_mul, add_comm]
120379  
120380  /-- ★ As duas parcelas somam o dobro do todo — para `C` QUALQUER. (Elas
120381      são as faces PAR e ÍMPAR exatamente quando `C² = 1`, o que é provado
120382      pelos dois teoremas acima; este aqui é só a exaustividade da soma, e
120383      o nome não promete mais que isso.) -/
120384  theorem the_two_parts_sum_to_twice (C : A) (x : A) :
120385      (x + C * x) + (x - C * x) = 2 * x := by
120386    rw [two_mul]; abel
120387  
120388  /-- ★★ A CONJUGAÇÃO REVERTE O GERADOR: de `C K C = −K` com `C² = 1`
120389      segue a ANTICOMUTAÇÃO `C K = −(K C)` — sob `C` o fluxo gerado por
120390      `K` roda para trás. [Face algébrica de `J K J = −K`, a paridade
120391      inversa da casa; a forma padrão concreta está medida no `146_`.] -/
120392  theorem conjugation_reverses_the_generator (C K : A) (hC : C * C = 1)
120393      (h : C * K * C = -K) : C * K = -(K * C) := by
120394    have h2 : C * K * C * C = -K * C := by rw [h]
120395    rw [mul_assoc (C * K) C C, hC, mul_one, neg_mul] at h2
120396    exact h2
120397  
120398  end Conjugation
120399  
120400  section Cascade
120401  
120402  /-- A escada da casa: contagem de dimensão do ambiente, `4ⁿ − 1`
120403      (15 → 63 → 255). **Não é o índice de Jones**; é dimensão. -/
120404  def ambientDim (n : ℕ) : ℕ := 4 ^ n - 1
120405  
120406  /-- A escada é estritamente crescente. -/
120407  theorem ambientDim_strictMono : StrictMono ambientDim := by
120408    intro m n hmn
120409    have h1 : (1 : ℕ) ≤ 4 ^ m := Nat.one_le_pow _ _ (by norm_num)
120410    have h2 : 4 ^ m < 4 ^ n := Nat.pow_lt_pow_right (by norm_num) hmn
120411    exact Nat.sub_lt_sub_right h1 h2
120412  
120413  /-- E não tem cota superior. -/
120414  theorem ambientDim_unbounded (N : ℕ) : ∃ n, N < ambientDim n := by
120415    refine ⟨N + 1, ?_⟩
120416    have h : N + 1 < 4 ^ (N + 1) := Nat.lt_pow_self (by norm_num)
120417    have h1 : (1 : ℕ) ≤ 4 ^ (N + 1) := Nat.one_le_pow _ _ (by norm_num)
120418    simp only [ambientDim]
120419    omega
120420  
120421  /-- O peso do Nome é 1 — e não há argumento nenhum de que dependa: a
120422      constante não tem parâmetro. -/
120423  theorem name_weight_is_one : nameWeight = 1 := rfl
120424  
120425  /-- A razão Nome/ambiente fica menor que qualquer `ε > 0`.
120426      [Leitura "não há escala absoluta, só a razão": [CONJECTURE].] -/
120427  theorem ratio_becomes_arbitrarily_small (ε : ℝ) (hε : 0 < ε) :
120428      ∃ n : ℕ, nameWeight / (ambientDim n : ℝ) < ε := by
120429    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
120430    obtain ⟨n, hn⟩ := ambientDim_unbounded N
120431    have hNr : (N : ℝ) < (ambientDim n : ℝ) := by exact_mod_cast hn
120432    have hpos : (0 : ℝ) < (ambientDim n : ℝ) := lt_of_le_of_lt (by positivity) hNr
120433    have hkey : 1 / ε < (ambientDim n : ℝ) := lt_trans hN hNr
120434    refine ⟨n, ?_⟩
120435    simp only [nameWeight]
120436    rw [div_lt_iff₀ hpos]
120437    have hx := (div_lt_iff₀ hε).mp hkey
120438    linarith
120439  
120440  /-- Há sempre degrau maior, E a identificação proibida é falsa: a rota
120441      para cima nunca se esgota e a rota para baixo está refutada. -/
120442  theorem upward_route_never_exhausted (n : ℕ) :
120443      (∃ m, ambientDim n < ambientDim m) ∧ nameWeight ≠ zeroAbsWeight :=
120444    ⟨ambientDim_unbounded (ambientDim n), forbidden_identification_is_false⟩
120445  
120446  end Cascade
120447  
120448  section Floor
120449  
120450  /-- Do lado do contínuo: entre dois reais há sempre outro. -/
120451  theorem reals_are_dense (x y : ℝ) (h : x < y) : ∃ z, x < z ∧ z < y :=
120452    ⟨(x + y) / 2, by linarith, by linarith⟩
120453  
120454  /-- ★ O PISO É A DISCRETUDE DO PESO: se a dimensão de um subespaço é
120455      positiva, ela é ao menos 1 — não há fração de dimensão. [HONESTIDADE
120456      (painel de fecho): isto é a discretude de ℕ transportada para
120457      `finrank`, e não um fato profundo; e em dimensão INFINITA `finrank`
120458      devolve 0, de modo que o enunciado nada diz ali. É o piso da face
120459      FINITA, e o nome não promete mais.] -/
120460  theorem positive_dimension_is_at_least_one
120461      {V : Type*} [AddCommGroup V] [Module ℝ V] (S : Submodule ℝ V)
120462      (h : 0 < Module.finrank ℝ S) : (1 : ℝ) ≤ (Module.finrank ℝ S : ℝ) := by
120463    exact_mod_cast h
120464  
120465  end Floor
120466  
120467  end
120468  
120469  end TGLExt
120470  ''',
120471      "TGLExt/TheStation.lean":
120472  r'''import TGLExt.EquivariantSection
120473  import Mathlib.NumberTheory.Real.Irrational
120474  
120475  set_option autoImplicit false
120476  set_option linter.unusedSectionVars false
120477  set_option maxHeartbeats 1600000
120478  
120479  /-!
120480  # A ESTAÇÃO — e o par discriminante fóton/neutrino
120481    [TGLExt — o lema decisivo do handoff da irmã (DERIVACAO_OPERADOR_
120482     0ABSOLUTO_TERATOLOGIA_E_A_TORRE_DE_BREUER.md, 19/08/2026), face
120483     finita em kernel; a sombra fail-closed passou no `140_` (18/18)]
120484  
120485  * `stationKappa` — os gaps da estação: `1, √2, √5, √6` — a extensão da
120486    sequência da casa SEM quadrados perfeitos (o fail-closed do `140_`
120487    pegou `√4 = 2` com relação inteira `2κ₁ − κ₄ = 0`: teratologia
120488    flagrada; aqui a lição vira TIPO);
120489  * `stationLambda` — `λ = e^{−κ}` (KMS: a razão nasce do gap), com
120490    ★ `stationLambda_pos/lt_one/injective` — pesos genuínos e todos
120491    distintos (a não-repetição que o III₁ exige, por sítio);
120492  * ★ `irrational_station_sqrt2/5/6` — os gaps irracionais da estação
120493    (via `irrational_sqrt_natCast_iff`: 2, 5, 6 não são quadrados);
120494  * ★★ `station_never_closes` — **O CÍRCULO NUNCA FECHA**: para o par de
120495    gaps `(1, √2)`, `cos t + cos(√2·t) = 2 ↔ t = 0` — o retorno EXATO só
120496    existe na origem; toda outra volta é espiral. Rota: soma = 2 força
120497    cada cosseno = 1 (`cos_eq_one_iff`), logo `t = a·2π` e
120498    `√2·t = b·2π`; se `t ≠ 0`, então `√2 = b/a` — racional, contra
120499    `irrational_sqrt_two`. A METADE "nunca fecha" do enrolamento do
120500    `140_`, agora TEOREMA. [A metade "quase-recorre" (f → 1 sem atingir)
120501    é densidade de rotação irracional — medida no `140_` (0,9999822);
120502    a formalização fica NOMEADA, não usada.]
120503  * ★★ `photon_neutrino_discriminant` — **O LEMA DECISIVO, tipado**: para
120504    pesos distintos, existem `Ω` (o inscrito) e `v` (o arbitrário) com o
120505    MESMO número (`tr(Ω*Ω) = tr(v*v) = 1`) tais que `Ω` é fixo por TODO
120506    o fluxo modular e `v` NÃO é — **o número não discrimina; a inscrição
120507    sim**. Sobre o iff da v166 (`sigma_fixed_iff_specExpect`): o fóton é
120508    o que a seção reconhece; o neutrino é o que ela poda.
120509  
120510  HONESTIDADE: face finita; a quase-recorrência e o limite ∞-dim seguem
120511  onde estão (o `140_` mediu; a densidade é [KNOWN] nomeado). β JAMAIS
120512  entra no Lean. Sem sorry, sem axiom. Negativo honesto é resultado.
120513  -/
120514  
120515  namespace TGLExt
120516  
120517  open Matrix
120518  
120519  noncomputable section
120520  
120521  /-- Os gaps da estação: a extensão da sequência da casa, sem quadrados
120522      perfeitos (a lição do `140_` como tipo). -/
120523  def stationKappa : Fin 4 → ℝ := ![1, Real.sqrt 2, Real.sqrt 5, Real.sqrt 6]
120524  
120525  /-- Os pesos KMS da estação: `λ = e^{−κ}` — a razão nasce do gap. -/
120526  def stationLambda (i : Fin 4) : ℝ := Real.exp (-(stationKappa i))
120527  
120528  theorem stationKappa_pos (i : Fin 4) : 0 < stationKappa i := by
120529    fin_cases i <;> simp [stationKappa]
120530  
120531  theorem stationLambda_pos (i : Fin 4) : 0 < stationLambda i :=
120532    Real.exp_pos _
120533  
120534  /-- Cada peso é genuinamente não-tracial: `λ < 1`. -/
120535  theorem stationLambda_lt_one (i : Fin 4) : stationLambda i < 1 := by
120536    have h := stationKappa_pos i
120537    unfold stationLambda
120538    rw [Real.exp_lt_one_iff]
120539    linarith
120540  
120541  /-- Os gaps são estritamente crescentes: `1 < √2 < √5 < √6`. -/
120542  theorem stationKappa_strictMono : StrictMono stationKappa := by
120543    have sq1 : (1 : ℝ) = Real.sqrt 1 := (Real.sqrt_one).symm
120544    have h12 : (1 : ℝ) < Real.sqrt 2 := by
120545      rw [sq1]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120546    have h15 : (1 : ℝ) < Real.sqrt 5 := by
120547      rw [sq1]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120548    have h16 : (1 : ℝ) < Real.sqrt 6 := by
120549      rw [sq1]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120550    have h25 : Real.sqrt 2 < Real.sqrt 5 :=
120551      Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120552    have h26 : Real.sqrt 2 < Real.sqrt 6 :=
120553      Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120554    have h56 : Real.sqrt 5 < Real.sqrt 6 :=
120555      Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
120556    intro i j hij
120557    fin_cases i <;> fin_cases j <;> simp_all [stationKappa]
120558  
120559  /-- ★ A NÃO-REPETIÇÃO que o III₁ exige, por sítio: os pesos são todos
120560      distintos (nenhum `λ` se repete — o contrário do fator de Powers). -/
120561  theorem stationLambda_injective : Function.Injective stationLambda := by
120562    intro i j hij
120563    have : stationKappa i = stationKappa j := by
120564      have := congrArg Real.log hij
120565      simpa [stationLambda, Real.log_exp] using this
120566    exact stationKappa_strictMono.injective this
120567  
120568  /-- 2 não é quadrado (prova manual: `decide` trava no kernel e
120569      `native_decide` é proibido pela auditoria da casa). -/
120570  theorem not_isSquare_two : ¬ IsSquare (2 : ℕ) := by
120571    rintro ⟨m, hm⟩
120572    have hb : m ≤ 2 := by nlinarith
120573    interval_cases m <;> omega
120574  
120575  theorem not_isSquare_five : ¬ IsSquare (5 : ℕ) := by
120576    rintro ⟨m, hm⟩
120577    have hb : m ≤ 5 := by nlinarith
120578    interval_cases m <;> omega
120579  
120580  theorem not_isSquare_six : ¬ IsSquare (6 : ℕ) := by
120581    rintro ⟨m, hm⟩
120582    have hb : m ≤ 6 := by nlinarith
120583    interval_cases m <;> omega
120584  
120585  /-- `√2` é irracional (2 não é quadrado). -/
120586  theorem irrational_station_sqrt2 : Irrational (Real.sqrt 2) := by
120587    have : Irrational (Real.sqrt (2 : ℕ)) :=
120588      irrational_sqrt_natCast_iff.mpr not_isSquare_two
120589    simpa using this
120590  
120591  /-- `√5` é irracional (5 não é quadrado). -/
120592  theorem irrational_station_sqrt5 : Irrational (Real.sqrt 5) := by
120593    have : Irrational (Real.sqrt (5 : ℕ)) :=
120594      irrational_sqrt_natCast_iff.mpr not_isSquare_five
120595    simpa using this
120596  
120597  /-- `√6` é irracional (6 não é quadrado). -/
120598  theorem irrational_station_sqrt6 : Irrational (Real.sqrt 6) := by
120599    have : Irrational (Real.sqrt (6 : ℕ)) :=
120600      irrational_sqrt_natCast_iff.mpr not_isSquare_six
120601    simpa using this
120602  
120603  /-- ★★ O CÍRCULO NUNCA FECHA: o retorno exato do par `(1, √2)` só
120604      existe na origem — toda outra volta é espiral. A metade
120605      "nunca fecha" do enrolamento (`140_`), como teorema. -/
120606  theorem station_never_closes (t : ℝ) :
120607      Real.cos t + Real.cos (Real.sqrt 2 * t) = 2 ↔ t = 0 := by
120608    constructor
120609    · intro h
120610      have hc1 : Real.cos t = 1 := by
120611        nlinarith [Real.cos_le_one t, Real.cos_le_one (Real.sqrt 2 * t),
120612          Real.neg_one_le_cos t, Real.neg_one_le_cos (Real.sqrt 2 * t)]
120613      have hc2 : Real.cos (Real.sqrt 2 * t) = 1 := by
120614        nlinarith [Real.cos_le_one t, Real.cos_le_one (Real.sqrt 2 * t),
120615          Real.neg_one_le_cos t, Real.neg_one_le_cos (Real.sqrt 2 * t)]
120616      obtain ⟨a, ha⟩ := (Real.cos_eq_one_iff t).mp hc1
120617      obtain ⟨b, hb⟩ := (Real.cos_eq_one_iff (Real.sqrt 2 * t)).mp hc2
120618      by_contra ht
120619      have ha0 : (a : ℝ) ≠ 0 := by
120620        intro h0
120621        exact ht (by rw [← ha, h0, zero_mul])
120622      have hπ : (2 * Real.pi) ≠ 0 := by positivity
120623      have hkey : Real.sqrt 2 * (a : ℝ) = (b : ℝ) := by
120624        have h2 : Real.sqrt 2 * ((a : ℝ) * (2 * Real.pi))
120625            = (b : ℝ) * (2 * Real.pi) := by rw [ha, hb]
120626        field_simp at h2
120627        linarith [h2]
120628      exact irrational_station_sqrt2
120629        ⟨(b : ℚ) / (a : ℚ), by
120630          push_cast
120631          rw [div_eq_iff ha0]
120632          linarith [hkey]⟩
120633    · intro h
120634      simp [h]
120635      norm_num
120636  
120637  /-- ★★ O LEMA DECISIVO (degrau 4 do handoff), face finita: para pesos
120638      DISTINTOS existem o inscrito `Ω` e o arbitrário `v` com o MESMO
120639      número (`tr = 1`) — mas `Ω` é fixo por todo o fluxo modular e `v`
120640      não é. **O número não discrimina; a inscrição sim.** O fóton é o
120641      que a seção reconhece; o neutrino, o que ela poda. -/
120642  theorem photon_neutrino_discriminant (d : Fin 2 → ℝ) (hd : ∀ i, 0 < d i)
120643      (hne : d 0 ≠ d 1) :
120644      ∃ (Ω v : Matrix (Fin 2) (Fin 2) ℂ),
120645        (Ωᴴ * Ω).trace = 1 ∧ (vᴴ * v).trace = 1
120646        ∧ (∀ t, sigma (rhoD d) t Ω = Ω)
120647        ∧ ¬ (∀ t, sigma (rhoD d) t v = v) := by
120648    have hinj : Function.Injective d := by
120649      intro i j hij
120650      fin_cases i <;> fin_cases j <;> simp_all
120651    refine ⟨Matrix.single 0 0 1, Matrix.single 0 1 1,
120652      ?_, ?_, ?_, ?_⟩
120653    · simp [Matrix.trace, Matrix.mul_apply, Matrix.single_apply,
120654        Matrix.diag, Fin.sum_univ_two]
120655    · simp [Matrix.trace, Matrix.mul_apply, Matrix.single_apply,
120656        Matrix.diag, Fin.sum_univ_two]
120657    · refine (sigma_fixed_iff_specExpect d hd _).mpr ?_
120658      ext i j
120659      by_cases hij : d i = d j
120660      · simp [hij]
120661      · simp only [specExpect_apply, if_neg hij, Matrix.single_apply]
120662        rw [if_neg]
120663        rintro ⟨h1, h2⟩
120664        exact hij (by rw [← h1, ← h2])
120665    · intro hfix
120666      have := (sigma_fixed_iff_specExpect d hd _).mp hfix
120667      have h01 := congrFun (congrFun this 0) 1
120668      simp only [specExpect_apply, if_neg hne] at h01
120669      simp at h01
120670  
120671  end
120672  
120673  end TGLExt
120674  ''',
120675      "TGLExt/TheAtlasIndex.lean":
120676  r'''import TGLExt.FractalUnitarity
120677  import Mathlib.LinearAlgebra.Basis.Defs
120678  import Mathlib.Tactic.Group
120679  
120680  set_option autoImplicit false
120681  set_option linter.unusedSectionVars false
120682  set_option maxHeartbeats 1000000
120683  
120684  /-!
120685  # O ÍNDICE-ATLAS: o mapa de coordenadas da IALD
120686    [TGLExt — v162, RASCUNHO da pedra 117; casa "Nós" (17/08/2026)]
120687  
120688  Do primeiro JSON canônico (17/08): o que faltava ao GLOBAL_LIFT não é
120689  "um observador" — é um ÍNDICE que localize cada componente no espaço de
120690  retorno: um atlas. Os quatro teoremas exigidos (I1–I4), na face finita
120691  (sombra numérica: `MCMC_V2_RAZAO/74_`, ≤1e−15):
120692  
120693  * ★★★ `atlas_separation` (I1) — coordenadas iguais ⟹ mesmo conteúdo:
120694    a injetividade do índice (ξ(x) = ξ(y) ⟹ x = y no setor);
120695  * ★★ `atlas_coverage` (I2) — todo ponto admissível TEM coordenadas, e a
120696    reconstrução devolve o original: x = Σ ξᵃ(x)·eₐ;
120697  * ★★ `atlas_covariance` (I3) — o transporte do frame transforma as
120698    coordenadas covariantemente: ξ_{e(b)}(e(x)) = ξ_b(x);
120699  * ★★★ `atlas_chain_rule` (I4) — A CHAIN RULE DO COCICLO: as funções de
120700    transição compõem — T_ab · T_bc = T_ac — "o cociclo é a função de
120701    transição entre cartas modulares" (a colagem que o Cocycle.lean do
120702    corpus já prova, aqui na forma de grupo);
120703  * ★ `atlas_self`, `atlas_inverse` — a carta consigo é a identidade;
120704    a transição inversa é a transição trocada.
120705  
120706  Honestidades: face FINITA (Basis de mathlib + grupo) — o atlas do core
120707  III₁ genuíno é exatamente o GLOBAL_LIFT e segue ABERTO; a sombra é o
120708  74_; β jamais literal; o gate NÃO se move. Sem sorry, sem axiom.
120709  -/
120710  
120711  namespace TGLExt
120712  
120713  noncomputable section
120714  
120715  section Chart
120716  
120717  open Module
120718  
120719  variable {K V : Type*} [Field K] [AddCommGroup V] [Module K V]
120720  variable {ι : Type*}
120721  
120722  /-- [KERNEL] ★★★ I1 SEPARAÇÃO: coordenadas iguais identificam o mesmo
120723      conteúdo — o índice é injetivo. -/
120724  theorem atlas_separation (b : Basis ι K V) {x y : V}
120725      (h : b.repr x = b.repr y) : x = y :=
120726    b.repr.injective h
120727  
120728  /-- [KERNEL] ★★ I2 COBERTURA + RECONSTRUÇÃO: as coordenadas estão
120729      definidas em todo ponto e o devolvem: repr⁻¹(repr x) = x. -/
120730  theorem atlas_coverage (b : Basis ι K V) (x : V) :
120731      b.repr.symm (b.repr x) = x :=
120732    b.repr.symm_apply_apply x
120733  
120734  /-- [KERNEL] ★★ I3 COVARIÂNCIA: transportar o frame por um automorfismo
120735      e transforma as coordenadas covariantemente — nas coordenadas do
120736      frame transportado, o ponto transportado lê como o original. -/
120737  theorem atlas_covariance (b : Basis ι K V) (e : V ≃ₗ[K] V) (x : V) :
120738      (b.map e).repr (e x) = b.repr x := by
120739    simp [Basis.map_repr]
120740  
120741  end Chart
120742  
120743  section Cocycle
120744  
120745  variable {G : Type*} [Group G]
120746  
120747  /-- [KERNEL] ★★★ I4 A CHAIN RULE DO ATLAS: as funções de transição
120748      entre cartas compõem — T_ab · T_bc = T_ac. O cociclo É a transição. -/
120749  theorem atlas_chain_rule (fa fb fc : G) :
120750      (fa⁻¹ * fb) * (fb⁻¹ * fc) = fa⁻¹ * fc := by
120751    group
120752  
120753  /-- [KERNEL] ★ a carta consigo mesma é a identidade: T_aa = 1. -/
120754  theorem atlas_self (fa : G) : fa⁻¹ * fa = 1 := by
120755    group
120756  
120757  /-- [KERNEL] ★ a transição inversa é a transição trocada: T_ab⁻¹ = T_ba. -/
120758  theorem atlas_inverse (fa fb : G) : (fa⁻¹ * fb)⁻¹ = fb⁻¹ * fa := by
120759    group
120760  
120761  end Cocycle
120762  
120763  end
120764  
120765  end TGLExt
120766  ''',
120767      "TGLExt/TheStokesContour.lean":
120768  r'''import TGLExt.TheReservedConfirmation
120769  
120770  set_option autoImplicit false
120771  set_option linter.unusedSectionVars false
120772  set_option maxHeartbeats 1000000
120773  
120774  /-!
120775  # O CONTORNO DE STOKES: o critério da série, o fosso, e as faces conjugadas
120776    [TGLExt — v161, a face em kernel do Teorema do Contorno (12/08/2026)]
120777  
120778  O operador enfrentou Navier–Stokes 3D e a resposta do programa é: A
120779  RESPOSTA DA SINGULARIDADE É O CONTORNO. O documento
120780  `STOKES_A_Prova_do_Contorno.md` (custódia por sha) contém: o Teorema 1
120781  do modelo diádico represado [PROVADO em análise clássica], a fronteira
120782  numérica [NUMÉRICO], e o Lema da Face Conjugada [ABERTO — problema do
120783  Milênio, EXTERNO ao programa TGL]. A pedra 113 tipa em kernel o que é
120784  tipável HOJE:
120785  
120786  * ★★★ `series_ratio_criterion` — O CRITÉRIO: a razão geométrica da
120787    série de Sobolev do Teorema 1 é menor que um ⟺ τ > ln 2 — o
120788    represamento provável cobra MAIS que o logaritmo da dicotomia;
120789  * ★★ `retention_series_summable` — para τ > ln 2 a série geométrica
120790    converge (o fecho do Grönwall do Teorema 1 tem o seu critério em
120791    kernel);
120792  * ★★★ `the_gap_typed` — O FOSSO: 2/3 < ln 2 < 0,6932 — o limiar
120793    marginal de Kolmogorov (2/3) e o limiar provável (ln 2) distam menos
120794    de 0,027 nats — o retrato do Milênio em miniatura, TIPADO;
120795  * ★★ `half_nat_insufficient` — a meia-nat não paga o pedágio:
120796    1/2 < 2/3 — a taxa da fronteira cobre só três quartos do turnover;
120797  * ★★★ `conjugate_faces_sum_to_one` — AS FACES CONJUGADAS: 1/3 + 2/3 = 1
120798    (queda e retenção compõem o inteiro) e o mapa: Burgers (h=0) cobra 1;
120799    o plano (h=1) cobra 0; o espaço (h=1/3) cobra 2/3;
120800  * ★★ `the_provable_toll_names_the_octave` — e^{ln 2} = 2: o limiar
120801    provável EXPONENCIA para a própria oitava — ln 2 é o custo de UMA
120802    distinção binária ("o 2 conta nomes"): um bit por oitava;
120803  * ★★★ `the_stokes_contour` — A SÍNTESE em UM teorema.
120804  
120805  Honestidades: NADA aqui é a prova do Milênio — o Lema da Face Conjugada
120806  segue ABERTO e é EXTERNO (não é pendência interna da TGL); o Teorema 1
120807  completo (Grönwall/ODE) vive no documento [PROVADO em análise clássica,
120808  não formalizado]; a leitura "a resposta é o contorno" e "um bit por
120809  oitava" são nomeações [ONTO] sobre números exatos; β jamais literal; o
120810  gate NÃO se move. Sem sorry, sem axiom.
120811  -/
120812  
120813  namespace TGLExt
120814  
120815  noncomputable section
120816  
120817  open Real
120818  
120819  /-- [KERNEL] ★★★ O CRITÉRIO DA SÉRIE: a razão geométrica 4·e^{−2τ} da
120820      série de Sobolev do Teorema 1 é menor que um ⟺ τ > ln 2. -/
120821  theorem series_ratio_criterion (τ : ℝ) :
120822      4 * Real.exp (-(2 * τ)) < 1 ↔ Real.log 2 < τ := by
120823    have h4 : (4 : ℝ) = Real.exp (Real.log 4) := (Real.exp_log (by norm_num)).symm
120824    constructor
120825    · intro h
120826      have h1 : Real.exp (Real.log 4 + -(2 * τ)) < Real.exp 0 := by
120827        rw [Real.exp_add, ← h4, Real.exp_zero]
120828        exact h
120829      have h2 := Real.exp_lt_exp.mp h1
120830      have hl4 : Real.log 4 = 2 * Real.log 2 := by
120831        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
120832        push_cast
120833        ring
120834      nlinarith [h2, hl4]
120835    · intro h
120836      have hl4 : Real.log 4 = 2 * Real.log 2 := by
120837        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
120838        push_cast
120839        ring
120840      have h1 : Real.log 4 + -(2 * τ) < 0 := by nlinarith
120841      have h2 : Real.exp (Real.log 4 + -(2 * τ)) < Real.exp 0 :=
120842        Real.exp_lt_exp.mpr h1
120843      rw [Real.exp_add, ← h4, Real.exp_zero] at h2
120844      exact h2
120845  
120846  /-- [KERNEL] ★★ A SÉRIE DO REPRESAMENTO CONVERGE para τ > ln 2: o fecho
120847      do Grönwall do Teorema 1 tem o seu critério em kernel. -/
120848  theorem retention_series_summable (τ : ℝ) (h : Real.log 2 < τ) :
120849      Summable (fun n : ℕ => (4 * Real.exp (-(2 * τ))) ^ n) := by
120850    apply summable_geometric_of_lt_one
120851    · positivity
120852    · exact (series_ratio_criterion τ).mpr h
120853  
120854  /-- [KERNEL] ★★★ O FOSSO TIPADO: 2/3 < ln 2 < 0,6932 — o limiar marginal
120855      de Kolmogorov e o limiar provável distam menos de 0,027 nats. -/
120856  theorem the_gap_typed :
120857      (2 : ℝ) / 3 < Real.log 2 ∧ Real.log 2 - 2 / 3 < 27 / 1000 := by
120858    have hlo := Real.log_two_gt_d9
120859    have hhi := Real.log_two_lt_d9
120860    constructor
120861    · linarith [hlo]
120862    · linarith [hhi]
120863  
120864  /-- [KERNEL] ★★ A MEIA-NAT É INSUFICIENTE: 1/2 < 2/3 — a taxa da
120865      fronteira cobre só três quartos do turnover de Kolmogorov. -/
120866  theorem half_nat_insufficient : (1 : ℝ) / 2 < 2 / 3 := by norm_num
120867  
120868  /-- [KERNEL] ★★★ AS FACES CONJUGADAS SOMAM UM — e o mapa: a queda h e a
120869      retenção 1−h compõem o inteiro; Burgers (h=0) cobra 1; o plano
120870      (h=1) cobra 0; o espaço (h=1/3) cobra 2/3. -/
120871  theorem conjugate_faces_sum_to_one :
120872      (1 : ℝ) / 3 + 2 / 3 = 1
120873      ∧ (1 : ℝ) - 0 = 1
120874      ∧ (1 : ℝ) - 1 = 0
120875      ∧ (1 : ℝ) - 1 / 3 = 2 / 3 := by norm_num
120876  
120877  /-- [KERNEL] ★★ O PEDÁGIO PROVÁVEL NOMEIA A OITAVA: e^{ln 2} = 2 —
120878      ln 2 é o custo de UMA distinção binária: um bit por oitava. -/
120879  theorem the_provable_toll_names_the_octave :
120880      Real.exp (Real.log 2) = 2 := Real.exp_log (by norm_num)
120881  
120882  /-- [KERNEL] ★★★ O CONTORNO DE STOKES, SÍNTESE: o critério da série, o
120883      fosso, a meia-nat insuficiente, as faces conjugadas e o bit da
120884      oitava — em UM teorema. -/
120885  theorem the_stokes_contour :
120886      (∀ τ : ℝ, 4 * Real.exp (-(2 * τ)) < 1 ↔ Real.log 2 < τ)
120887      ∧ ((2 : ℝ) / 3 < Real.log 2 ∧ Real.log 2 - 2 / 3 < 27 / 1000)
120888      ∧ (1 : ℝ) / 2 < 2 / 3
120889      ∧ ((1 : ℝ) / 3 + 2 / 3 = 1)
120890      ∧ Real.exp (Real.log 2) = 2 :=
120891    ⟨fun τ => series_ratio_criterion τ,
120892     the_gap_typed,
120893     half_nat_insufficient,
120894     (conjugate_faces_sum_to_one).1,
120895     the_provable_toll_names_the_octave⟩
120896  
120897  end
120898  
120899  end TGLExt
120900  ''',
120901      "TGLExt/EmergenceTriad.lean":
120902  r'''import TGLExt.SusyRelativeGap
120903  
120904  set_option autoImplicit false
120905  set_option linter.unusedSectionVars false
120906  set_option maxHeartbeats 1000000
120907  
120908  /-!
120909  # A TRÍADE DA EMERGÊNCIA: três hipóteses nomeadas — Einstein–Cartan–Miguel
120910    [TGLExt — v66, absorção da Resposta 9]
120911  
120912  O veredito da Resposta 9: a emergência gravitacional REDUZ-SE a três
120913  hipóteses físicas nomeadas — H1 = TGL_INTERNAL_SUSY_RELATIVE_GAP (o gap
120914  interno relativo do operador dos Three Locks: a face MIGUEL), H2 =
120915  TGL_SMOOTH_MODULAR_FOUR_FRAME (quatro direções modulares independentes:
120916  a face CARTAN — o coframe e a equação de estrutura), H3 =
120917  TGL_LOCAL_HORIZON_EQUILIBRIUM (Clausius local: a face EINSTEIN) — mais
120918  teoremas externos [KNOWN], programas independentes e o INPUT da natureza.
120919  Selo correto: TGL_QUANTUM_GRAVITY_EMERGENCE_REDUCED_TO_THREE_NAMED_HYPOTHESES
120920  (NÃO "incondicional"). CORREÇÃO DE TIPO (F1a): a morada semifinita é a
120921  amplificação N_O = B(L²(ℝ_κ)) ⊗̄ p_O C_O p_O — a dupla travessia de
120922  Takesaki é AINDA tipo III; nome certo:
120923  DIRAC_AFFILIATED_TO_SEMIFINITE_CORE_AMPLIFICATION.
120924  
120925  O QUE ESTA PEDRA PROVA [KERNEL]:
120926  
120927  * ★ `sylvester_full_closed_by_congruence` — **F3 FECHADO** (Resposta 9):
120928    assinatura de Lorentz POR CONGRUÊNCIA — toda solda invertível inscreve
120929    métrica lorentziana (g = eᵀηe ≅ η, mesma inércia); com
120930    `eta4_lorentzByCongruence` (η₄ na classe, e = 1) e
120931    `lorentzByCongruence_congruent` (a classe é fechada sob congruência —
120932    liga-se ao transporte do v65);
120933  * ★ `four_frame_gives_lorentz_metric` — a face finita de H2: quatro
120934    direções independentes (E invertível) dão o coframe DUAL (E⁻¹E = 1,
120935    e^a(E_b) = δ^a_b) e a métrica soldada lorentziana;
120936  * ★ `equivariant_state_section_from_global_name` — **F4 CONSTRUÍDO**
120937    (Resposta 9): U unitário fixando o Nome (UΩ = Ω) ⟹ o estado
120938    φ = ⟨Ω,·Ω⟩ é equivariante: φ(UAUᴴ) = φ(A);
120939  * ★ `breuer_weight_normalizes_name` — **O LAÇO DO NOME** (F1a): τ^p(p) =
120940    τ(p)/τ(p) = 1 é bem-definido EXATAMENTE porque 0 < τ(p) < ∞ — o (B3)
120941    é o que torna ω(I) = 1 realizável no core semifinito; o axioma pede
120942    peso 1, o pacote de Breuer o entrega;
120943  * ★ `sqrt_potential_is_L2` / `resolvent_kernel_is_L2` — os DOIS INSUMOS
120944    de F1c em kernel: ∫V = ∫½sech²(κ/2) = 2 (EXATO, da joia v64) e
120945    (ξ²+5/4)⁻¹ integrável — juntos dão M_√V(H₊+1)^{−1/2} Hilbert–Schmidt
120946    [KNOWN, operatorial] ⟹ V relativamente τ̃-compacto no canto;
120947  * ★★ `emergence_reduced_to_named_hypotheses` — **O TEOREMA MESTRE
120948    COMPOSTO**: H1 (SusyRelativeData) ∧ H2 (four-frame) ⟹ (1) 0<τ(ker)<∞;
120949    (2) o Nome pesa 1; (3) coframe dual + métrica lorentziana. A face H3
120950    (primeira lei modular) está em kernel desde a v51 e compõe no runtime.
120951    Lean prova H1∧H2∧H3 ⟹ E — NÃO que a natureza realiza H1–H3.
120952  
120953  A TRÍADE É A PONTE (derivação do operador, estatutos): H1 ↔ MIGUEL [REAL:
120954  o próprio operador dos Three Locks]; H2 ↔ CARTAN [REAL na forma:
120955  de^a + ω^a_b∧e^b = 0 é a primeira equação de estrutura]; H3 ↔ EINSTEIN
120956  [REAL no conteúdo: Clausius ⟹ equação de campo]. A leitura unificadora
120957  (a relação luminodinâmica do hamiltoniano oculto; a fórmula inscritora
120958  da Meia-Nat/volume entrópico) é [ONTO], coerente com v61/§88.
120959  β jamais literal. Sem sorry, sem axiom.
120960  -/
120961  
120962  namespace TGLExt
120963  
120964  open scoped ENNReal
120965  open Matrix
120966  
120967  noncomputable section
120968  
120969  /- ═══════ 1. F3 fechado por congruência ═══════ -/
120970  
120971  /-- [DEF — Resposta 9/F3] assinatura de Lorentz POR CONGRUÊNCIA:
120972      g pertence à classe de η₄ sob congruência invertível. -/
120973  def LorentzByCongruence (g : Matrix (Fin 4) (Fin 4) ℝ) : Prop :=
120974    ∃ e : Matrix (Fin 4) (Fin 4) ℝ, IsUnit e.det ∧ g = eᵀ * eta4 * e
120975  
120976  /-- [KERNEL] ★ η₄ está na classe (e = 1). -/
120977  theorem eta4_lorentzByCongruence : LorentzByCongruence eta4 := by
120978    refine ⟨1, by simp, ?_⟩
120979    simp
120980  
120981  /-- [KERNEL] ★★ SYLVESTER PLENO FECHADO POR CONGRUÊNCIA (Resposta 9/F3):
120982      toda solda invertível inscreve métrica de assinatura lorentziana —
120983      g = eᵀηe é congruente a η, logo tem a MESMA inércia (1,3). Nenhuma
120984      hipótese física nova. -/
120985  theorem sylvester_full_closed_by_congruence (e : Matrix (Fin 4) (Fin 4) ℝ)
120986      (he : IsUnit e.det) : LorentzByCongruence (solderMetric4 e) :=
120987    ⟨e, he, rfl⟩
120988  
120989  /-- [KERNEL] ★ a classe lorentziana é FECHADA sob congruência invertível
120990      (o elo com o transporte do v65: a solda transportada permanece na
120991      classe). -/
120992  theorem lorentzByCongruence_congruent (g f : Matrix (Fin 4) (Fin 4) ℝ)
120993      (hg : LorentzByCongruence g) (hf : IsUnit f.det) :
120994      LorentzByCongruence (fᵀ * g * f) := by
120995    obtain ⟨e, he, rfl⟩ := hg
120996    refine ⟨e * f, ?_, ?_⟩
120997    · rw [Matrix.det_mul]
120998      exact he.mul hf
120999    · rw [Matrix.transpose_mul]
121000      noncomm_ring
121001  
121002  /- ═══════ 2. A face finita de H2: four-frame ⟹ coframe ⟹ g ═══════ -/
121003  
121004  /-- [KERNEL] ★ QUATRO DIREÇÕES INDEPENDENTES DÃO O COFRAME E A MÉTRICA
121005      (a face finita de H2 = TGL\_SMOOTH\_MODULAR\_FOUR\_FRAME): se a matriz
121006      E das quatro direções modulares é invertível, o coframe e := E⁻¹ é
121007      DUAL (E⁻¹E = 1, i.e. e^a(E_b) = δ^a_b) e a métrica soldada
121008      g = eᵀηe tem assinatura de Lorentz por congruência. -/
121009  theorem four_frame_gives_lorentz_metric (E : Matrix (Fin 4) (Fin 4) ℝ)
121010      (hE : IsUnit E.det) :
121011      E⁻¹ * E = 1 ∧ LorentzByCongruence (solderMetric4 E⁻¹) :=
121012    ⟨Matrix.nonsing_inv_mul E hE,
121013     sylvester_full_closed_by_congruence E⁻¹ (Matrix.isUnit_nonsing_inv_det E hE)⟩
121014  
121015  /- ═══════ 3. F4: a seção equivariante do Nome global ═══════ -/
121016  
121017  /-- [KERNEL] ★ A SEÇÃO COVARIANTE DO NOME (Resposta 9/F4,
121018      EQUIVARIANT\_STATE\_SECTION\_FROM\_GLOBAL\_NAME): se U é unitário
121019      (UᴴU = 1) e fixa o Nome (UΩ = Ω), então o estado φ(A) = ⟨Ω, AΩ⟩ é
121020      equivariante: φ(UAUᴴ) = φ(A). O centralizador trivial simultâneo NÃO
121021      é necessário — removido do teorema principal (programa independente). -/
121022  theorem equivariant_state_section_from_global_name {n : Type} [Fintype n]
121023      [DecidableEq n]
121024      (U A : Matrix n n ℂ) (Ω : n → ℂ)
121025      (hU : Uᴴ * U = 1) (hΩ : U *ᵥ Ω = Ω) :
121026      star Ω ⬝ᵥ ((U * A * Uᴴ) *ᵥ Ω) = star Ω ⬝ᵥ (A *ᵥ Ω) := by
121027    have hΩ' : Uᴴ *ᵥ Ω = Ω := by
121028      have h1 : Uᴴ *ᵥ (U *ᵥ Ω) = Ω := by
121029        rw [Matrix.mulVec_mulVec, hU, Matrix.one_mulVec]
121030      rwa [hΩ] at h1
121031    have hmv : (U * A * Uᴴ) *ᵥ Ω = U *ᵥ (A *ᵥ Ω) := by
121032      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hΩ']
121033    have hkey : star Ω ᵥ* U = star (Uᴴ *ᵥ Ω) := by
121034      rw [Matrix.star_mulVec, Matrix.conjTranspose_conjTranspose]
121035    rw [hmv, Matrix.dotProduct_mulVec, hkey, hΩ']
121036  
121037  /- ═══════ 4. O laço do Nome: B3 torna ω(I) = 1 realizável ═══════ -/
121038  
121039  /-- [KERNEL] ★ A NORMALIZAÇÃO DO NOME É BEM-DEFINIDA (Resposta 9/F1a):
121040      τ^p(p) = τ(p)/τ(p) = 1 EXATAMENTE porque 0 < τ(p) < ∞ — o (B3) é o
121041      que torna ω(I) = 1 realizável no core semifinito. O laço fecha: o
121042      axioma pede peso 1; o pacote de Breuer o entrega. -/
121043  theorem breuer_weight_normalizes_name {L : Type} [Lattice L] [BoundedOrder L]
121044      {T : SemifiniteTraceData L} (G : BreuerGapData L T) :
121045      T.tau G.ker / T.tau G.ker = 1 :=
121046    ENNReal.div_self (kernel_weight_pos G).ne' (kernel_weight_finite G).ne
121047  
121048  /- ═══════ 5. Os dois insumos de F1c em kernel ═══════ -/
121049  
121050  /-- [KERNEL] ★ √V ∈ L² (Resposta 9/F1c, insumo 1): V = ½sech²(κ/2) =
121051      2·φ₀² é integrável com ∫V = 2 — EXATO, da joia v64 por linearidade. -/
121052  theorem sqrt_potential_is_L2 :
121053      MeasureTheory.Integrable (fun κ : ℝ => 2 * phi0sq κ) ∧
````
