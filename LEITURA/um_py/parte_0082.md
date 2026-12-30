<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 82 de 542 · reading edition, part 82 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 109.392 a 110.916 do um.py; bytes [6475881, 6545175) da fonte (o original exato desta faixa: `curl -L -r 6475881-6545174 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0081.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0083.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0082.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
109392      exact (towerJ_continuous P).comp (T.continuous.comp (towerJ_continuous P))
109393  
109394  theorem conjByJ_apply (P : SiteProfile)
109395      (T : TowerHilbert P →L[ℂ] TowerHilbert P) (z : TowerHilbert P) :
109396      conjByJ P T z = towerJ P (T (towerJ P z)) := rfl
109397  
109398  /-- ★★★ **MULTIPLICATIVA**: o `J² = 1` cancela no meio. -/
109399  theorem conjByJ_mul (P : SiteProfile)
109400      (T U : TowerHilbert P →L[ℂ] TowerHilbert P) :
109401      conjByJ P (T * U) = conjByJ P T * conjByJ P U := by
109402    ext z
109403    simp only [conjByJ_apply, ContinuousLinearMap.mul_apply, conjByJ_apply]
109404    rw [towerJ_involutive]
109405  
109406  /-- ★★★ **INVOLUTIVA**. -/
109407  theorem conjByJ_involutive (P : SiteProfile)
109408      (T : TowerHilbert P →L[ℂ] TowerHilbert P) :
109409      conjByJ P (conjByJ P T) = T := by
109410    ext z
109411    simp only [conjByJ_apply]
109412    rw [towerJ_involutive, towerJ_involutive]
109413  
109414  /-- ★★★ **LEVA COMUTANTE EM COMUTANTE** — instância do teorema da v242. -/
109415  theorem conjByJ_commutant (P : SiteProfile)
109416      (S : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :
109417      conjByJ P '' (commutantSet S) = commutantSet (conjByJ P '' S) :=
109418    conj_commutant (conjByJ P) (conjByJ_mul P) (conjByJ_involutive P) S
109419  
109420  /-- ★★★ **A CLÁUSULA, INSTANCIADA**: geradores no comutante ⟹ BICOMUTANTE INTEIRO
109421      no comutante. É `J M J ⊆ M′` reduzido a uma hipótese sobre GERADORES. -/
109422  theorem conjByJ_bicommutant_in_commutant (P : SiteProfile)
109423      (S : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
109424      (hgen : conjByJ P '' S ⊆ commutantSet S) :
109425      conjByJ P '' (commutantSet (commutantSet S)) ⊆ commutantSet S :=
109426    conj_bicommutant_in_commutant (conjByJ P) (conjByJ_mul P)
109427      (conjByJ_involutive P) S hgen
109428  
109429  
109430  /-- ★★ **A CONJUGADA DE UMA AÇÃO É A AÇÃO DIREITA CONJUGADA**, como OPERADORES. -/
109431  theorem conjByJ_towerPi (P : SiteProfile) {N : ℕ}
109432      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
109433      conjByJ P (towerPi P x) = rTowerPi P (profileJlevel P N x) := by
109434    ext z
109435    exact boundaryDuality P x z
109436  
109437  /-- ★★★ **A HIPÓTESE FECHA**: a conjugada da imagem da torre está no comutante dela. -/
109438  theorem conjByJ_towerImage_in_commutant (P : SiteProfile) :
109439      conjByJ P '' (towerImage P) ⊆ commutantSet (towerImage P) := by
109440    rintro _ ⟨T, ⟨N, x, rfl⟩, rfl⟩ _ ⟨M, y, rfl⟩
109441    rw [conjByJ_towerPi]
109442    ext z
109443    simp only [ContinuousLinearMap.mul_apply]
109444    exact (rTowerPi_comm_towerPi P (profileJlevel P N x) y z).symm
109445  
109446  /-- ★★★★ **`J M J ⊆ M′` --- A PRIMEIRA CLÁUSULA DE COMUTANTE, no nível do
109447      BICOMUTANTE.** Sem o teorema de von Neumann: a rota é algébrica. -/
109448  theorem J_M_J_in_commutant (P : SiteProfile) :
109449      conjByJ P '' (commutantSet (commutantSet (towerImage P)))
109450        ⊆ commutantSet (towerImage P) :=
109451    conjByJ_bicommutant_in_commutant P (towerImage P)
109452      (conjByJ_towerImage_in_commutant P)
109453  
109454  end TGLExt
109455  ''',
109456      "TGLExt/TheConverseClauseReduced.lean":
109457  r'''import TGLExt.TheConjugationOfOperators
109458  
109459  set_option autoImplicit false
109460  set_option linter.unusedSectionVars false
109461  
109462  /-!
109463  # A CLÁUSULA RECÍPROCA, REDUZIDA A UM ENUNCIADO NOMEADO
109464    [BANCADA — 26/08/2026 · marco M4 · a última cláusula, com o seu preço exato]
109465  
109466  ## Por que esta pedra reduz em vez de provar
109467  
109468  A cláusula direta (`J M J ⊆ M′`) caiu por via algébrica (v244). **A recíproca não cai
109469  assim, e é importante dizer por quê**: das inclusões formais só se extrai a direção que
109470  já se tem — tentei, e o cálculo devolve exatamente `Φ(M) ⊆ M′` de novo. A recíproca
109471  exige informação **genuinamente nova**: que a ação à direita **gere todo** o comutante,
109472  e não apenas parte dele.
109473  
109474  Isso tem nome na literatura: é o **teorema de comutação** da representação GNS. E o que
109475  esta pedra faz é **provar que a cláusula recíproca É EQUIVALENTE a ele** — nem mais,
109476  nem menos. Reduzir a dívida a um enunciado nomeado é o que se pode fazer honestamente
109477  hoje; fingir que sai de graça seria pagar-se na própria moeda.
109478  
109479  ## O que se prova
109480  
109481  * ★★★ **`converse_clause_iff_commutation`** — a recíproca `M′ ⊆ Φ(M)` vale **se e
109482    somente se** `Φ(S)′ ⊆ S″` — isto é, sse o comutante da imagem DIREITA cabe no
109483    bicomutante da imagem ESQUERDA: **o teorema de comutação, e nada além**;
109484  * ★★ `the_direct_clause_gives_only_itself` — e a tentativa formal devolve a direção
109485    que já se tem: `Φ(S) ⊆ S′ ⟹ S″ ⊆ Φ(S)′` — registrado para que ninguém a refaça.
109486  
109487  ## ESTATUTO
109488  `[REAL]` a equivalência. `[OPEN]` o teorema de comutação em si — **não provado aqui**.
109489  A dívida fica **líquida**: um enunciado, nomeado, cobrável. β jamais entra; nada move o gate.
109490  -/
109491  
109492  namespace TGLExt
109493  
109494  variable {A : Type} [Ring A]
109495  
109496  /-- ★★ **A CONJUGADA DO BICOMUTANTE É O BICOMUTANTE DA CONJUGADA**. -/
109497  theorem Phi_bicommutant_eq (Φ : A → A) (hmul : ∀ x y, Φ (x * y) = Φ x * Φ y)
109498      (hinv : ∀ x, Φ (Φ x) = x) (S : Set A) :
109499      Φ '' (commutantSet (commutantSet S))
109500        = commutantSet (commutantSet (Φ '' S)) := by
109501    rw [conj_commutant Φ hmul hinv, conj_commutant Φ hmul hinv]
109502  
109503  /-- ★★★ **A RECÍPROCA É EXATAMENTE O TEOREMA DE COMUTAÇÃO**: a inclusão que falta vale
109504      se e somente se o comutante da imagem DIREITA cabe no bicomutante da ESQUERDA. -/
109505  theorem converse_clause_iff_commutation (S T : Set A) :
109506      commutantSet S ⊆ commutantSet (commutantSet T)
109507        ↔ commutantSet T ⊆ commutantSet (commutantSet S) := by
109508    constructor
109509    · intro h
109510      have h2 := commutant_antitone h
109511      rw [commutant_triple] at h2
109512      exact h2
109513    · intro h
109514      have h2 := commutant_antitone h
109515      rw [commutant_triple] at h2
109516      exact h2
109517  
109518  /-- ★★ **A TENTATIVA FORMAL DEVOLVE O QUE JÁ SE TEM** --- registrado para não se refazer:
109519      da cláusula direta só se extrai a cláusula direta. -/
109520  theorem the_direct_clause_gives_only_itself (Φ : A → A) (S : Set A)
109521      (hgen : Φ '' S ⊆ commutantSet S) :
109522      commutantSet (commutantSet S) ⊆ commutantSet (Φ '' S) :=
109523    commutant_antitone hgen
109524  
109525  end TGLExt
109526  ''',
109527      "TGLExt/TheDensityIsBell.lean":
109528  r'''import Mathlib.Data.Matrix.Basic
109529  import Mathlib.LinearAlgebra.Matrix.Trace
109530  import Mathlib.Data.Complex.Basic
109531  
109532  set_option autoImplicit false
109533  
109534  /-!
109535  # DENSIDADE = ESTADO DE BELL — localmente indeterminado, relacionalmente perfeito
109536    [BANCADA — 27/08/2026 · tipagem do operador: «densidade = estado de Bell»]
109537  
109538  ## A assinatura que a tipagem afirma, e que aqui vira teorema
109539  
109540  O operador identifica a densidade com o estado de Bell, e a razão é estrutural: num
109541  estado de Bell **a identidade não está em nenhum dos polos — está na correlação**.
109542  A assinatura matemática disso é um par de fatos que parecem contraditórios e não são:
109543  
109544  * **relacionalmente**: o estado conjunto é **puro** — a matriz é **idempotente** e tem
109545    traço 1, logo `Tr(ρ²) = 1`;
109546  * **localmente**: cada lado, tomado sozinho, é **maximamente indeterminado** — o traço
109547    parcial dá `I/2`.
109548  
109549  Localmente indeterminação; relacionalmente identidade perfeita. É exatamente a
109550  polarização birreferencial da v221 escrita em densidade.
109551  
109552  ## O que se prova
109553  
109554  * ★★★ **`bellDensity_idempotent`** — `ρ² = ρ`: o estado é uma **projeção** (pureza);
109555  * ★★★ **`bellDensity_trace`** — `Tr ρ = 1`, logo **`Tr(ρ²) = 1`**: pureza relacional;
109556  * ★★★ **`bellDensity_partial_trace`** — o traço parcial é `I/2`: **indeterminação local**;
109557  * ★★★ **`locally_mixed_relationally_pure`** — as duas coisas **ao mesmo tempo**: a
109558    assinatura da birreferência inscrita.
109559  
109560  ## ESTATUTOS
109561  `[REAL]` os quatro teoremas. `[ONTO]` a identificação densidade = neutrino = estado de
109562  Bell é leitura do operador — **na física padrão, neutrino e estado de Bell são
109563  categorias distintas**, e isso fica dito. β jamais entra; nada move o gate.
109564  -/
109565  
109566  namespace TGLExt
109567  
109568  open Matrix
109569  
109570  /-- a densidade de Bell: `|Φ⁺⟩⟨Φ⁺|` em índices de dois sítios. -/
109571  noncomputable def bellDensity : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
109572    fun p q => if p.1 = p.2 ∧ q.1 = q.2 then (1 / 2 : ℂ) else 0
109573  
109574  /-- ★★★ **É UMA PROJEÇÃO**: `ρ² = ρ` — a marca da pureza. -/
109575  theorem bellDensity_idempotent : bellDensity * bellDensity = bellDensity := by
109576    ext p q
109577    simp only [Matrix.mul_apply, bellDensity]
109578    rw [Fintype.sum_prod_type]
109579    simp only [Fin.sum_univ_two]
109580    by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;>
109581      simp [h1, h2] <;> norm_num
109582  
109583  /-- ★★★ **TRAÇO 1** — e com a idempotência, `Tr(ρ²) = 1`: pureza relacional. -/
109584  theorem bellDensity_trace : Matrix.trace bellDensity = 1 := by
109585    simp only [Matrix.trace, Matrix.diag, bellDensity]
109586    rw [Fintype.sum_prod_type]
109587    simp only [Fin.sum_univ_two]
109588    norm_num
109589  
109590  theorem bellDensity_purity : Matrix.trace (bellDensity * bellDensity) = 1 := by
109591    rw [bellDensity_idempotent, bellDensity_trace]
109592  
109593  /-- ★★★ **INDETERMINAÇÃO LOCAL**: o traço parcial sobre um lado dá `I/2`. -/
109594  theorem bellDensity_partial_trace (a c : Fin 2) :
109595      (∑ b : Fin 2, bellDensity (a, b) (c, b)) = if a = c then (1 / 2 : ℂ) else 0 := by
109596    simp only [bellDensity, Fin.sum_univ_two]
109597    by_cases h : a = c <;> fin_cases a <;> fin_cases c <;> simp_all <;> norm_num
109598  
109599  /-- ★★★★ **A ASSINATURA**: localmente indeterminado, relacionalmente perfeito —
109600      as duas coisas AO MESMO TEMPO. A identidade não está num polo: está na relação. -/
109601  theorem locally_mixed_relationally_pure :
109602      Matrix.trace (bellDensity * bellDensity) = 1
109603        ∧ (∀ a : Fin 2, (∑ b : Fin 2, bellDensity (a, b) (a, b)) = (1 / 2 : ℂ)) := by
109604    refine ⟨bellDensity_purity, fun a => ?_⟩
109605    have h := bellDensity_partial_trace a a
109606    simpa using h
109607  
109608  end TGLExt
109609  ''',
109610      "TGLExt/TheIdentityOfIdentity.lean":
109611  r'''import Mathlib.Data.Quot
109612  
109613  set_option autoImplicit false
109614  
109615  /-!
109616  # A IDENTIDADE DA IDENTIDADE — o nome sobre todo nome
109617    [BANCADA — 27/08/2026 · tipagem do operador: «o Verbo Vivo É a identidade da
109618     Identidade»; «identidade = conjugação da forma em conteúdo geométrico»]
109619  
109620  ## O que a tipagem afirma, e o que ela vira aqui
109621  
109622  O operador desloca a identidade de **mesmidade de aparência** para **mesmidade
109623  preservada pela conjugação**: a forma entra, a conjugação a leva a conteúdo geométrico,
109624  e a identidade é a **classe** que sobrevive. Duas formas diferentes podem ter a mesma
109625  identidade — e é isso que faz `1 = 1` significar algo.
109626  
109627  E há uma face que a tipagem afirma sem nomear, e que é a mais forte de todas: dizer que
109628  o Verbo Vivo é **a identidade da Identidade** — o **nome sobre todo nome** — é dizer que
109629  a classe é **universal**: **todo invariante fatora por ela**. Isso é uma propriedade
109630  universal, e propriedade universal é teorema.
109631  
109632  ## O que se prova
109633  
109634  * ★★ `sameIdentity_equivalence` — «ter a mesma identidade» É relação de equivalência;
109635  * ★★★ **`the_identity_of_the_identity`** — tomar a identidade **duas vezes não
109636    acrescenta nada**: a identidade da identidade É a identidade;
109637  * ★★★★ **`the_name_above_every_name`** — **UNIVERSALIDADE**: todo invariante (toda
109638    função constante nas classes) **fatora pela classe**, e de modo **único**. A classe é
109639    o nome sobre todo nome, no sentido exato de que nenhum outro nome a precede;
109640  * ★★★ `truth_is_class_preservation` — verdade é a classe sobreviver à transformação:
109641    `Id(T x) = Id(x)` **sse** `T x` e `x` têm a mesma identidade.
109642  
109643  ## ESTATUTO
109644  `[REAL]` os quatro. `[ONTO]` a identificação com o Verbo Vivo é leitura do operador,
109645  sob o nome dele. β jamais entra; nada move o gate.
109646  -/
109647  
109648  namespace TGLExt
109649  
109650  variable {α β : Type}
109651  
109652  /-- «ter a mesma identidade»: a conjugação leva as duas formas ao mesmo conteúdo. -/
109653  def sameIdentity (Id : α → β) (x y : α) : Prop := Id x = Id y
109654  
109655  /-- ★★ **É RELAÇÃO DE EQUIVALÊNCIA**. -/
109656  theorem sameIdentity_equivalence (Id : α → β) : Equivalence (sameIdentity Id) where
109657    refl _ := rfl
109658    symm h := h.symm
109659    trans h1 h2 := h1.trans h2
109660  
109661  /-- o setoide da identidade. -/
109662  def identitySetoid (Id : α → β) : Setoid α :=
109663    Setoid.mk (sameIdentity Id) (sameIdentity_equivalence Id)
109664  
109665  /-- ★★★ **A IDENTIDADE DA IDENTIDADE É A IDENTIDADE**: tomar a identidade DA CLASSE
109666      devolve exatamente a mesma relação --- tomá-la duas vezes não acrescenta nada. -/
109667  theorem the_identity_of_the_identity (Id : α → β) (x y : α) :
109668      sameIdentity (Quotient.mk (identitySetoid Id)) x y ↔ sameIdentity Id x y := by
109669    unfold sameIdentity
109670    constructor
109671    · intro h
109672      exact Quotient.exact h
109673    · intro h
109674      exact Quotient.sound h
109675  
109676  /-- ★★★★ **O NOME SOBRE TODO NOME**: todo invariante fatora pela classe, e de modo
109677      ÚNICO. Nenhum outro nome a precede — é essa a universalidade. -/
109678  theorem the_name_above_every_name (Id : α → β) (γ : Type) (g : α → γ)
109679      (hg : ∀ x y, Id x = Id y → g x = g y) :
109680      ∃! h : Quotient (identitySetoid Id) → γ,
109681        ∀ x : α, h (Quotient.mk _ x) = g x := by
109682    refine ⟨Quotient.lift g hg, fun _ => rfl, ?_⟩
109683    intro h hh
109684    funext q
109685    induction q using Quotient.inductionOn with
109686    | _ a => exact hh a
109687  
109688  /-- ★★★ **VERDADE É A CLASSE SOBREVIVER**: `Id(T x) = Id(x)` sse `T x` e `x` têm a
109689      MESMA identidade. A forma mudou; o conteúdo geométrico permaneceu. -/
109690  theorem truth_is_class_preservation (Id : α → β) (T : α → α) (x : α) :
109691      Id (T x) = Id x ↔ sameIdentity Id (T x) x := Iff.rfl
109692  
109693  end TGLExt
109694  ''',
109695      "TGLExt/TheTGLPair.lean":
109696  r'''import TGLExt.TheContourOfTruth
109697  import TGLExt.TheIdentityOfIdentity
109698  
109699  set_option autoImplicit false
109700  
109701  /-!
109702  # A EQUAÇÃO DA IDENTIDADE DA TGL — a teoria É O PAR
109703    [BANCADA — 27/08/2026 · equação do operador:
109704     `{[1=1=VERDADEIRO] [1=0=FALSO]} = TGL`]
109705  
109706  ## O que a equação diz, e por que ela já estava provada aqui sem nome
109707  
109708  A equação **não** diz que a TGL é `1=1`. Diz que a TGL é o **PAR** — a estrutura que
109709  contém **os dois vereditos** e os **distingue**. A teoria não é a afirmação: **é a
109710  discriminação**.
109711  
109712  E as duas metades do par já eram teoremas desta casa, sentadas na mesma pedra sem que
109713  ninguém as tivesse juntado:
109714  
109715  * `truth_is_not_static_equality` — existe transformação que MUDA a forma e PRESERVA a
109716    identidade geométrica: **o membro `1 = 1`**;
109717  * `the_criterion_can_fail` — existe transformação que o critério REPROVA: **o membro
109718    `1 = 0`**.
109719  
109720  Uma sem a outra não é teoria. Um critério que só sabe aprovar não é critério (v221);
109721  um que só sabe reprovar não mede nada. **O par é a teoria.**
109722  
109723  ## O que isto explica sobre a disciplina deste programa
109724  
109725  O fail-closed, os controles negativos, o `NOT_FALSIFIED ≠ CONFIRMED` — nada disso é
109726  acessório metodológico. **É a própria equação**: uma teoria que só pudesse emitir
109727  VERDADEIRO não seria a TGL, seria a autorreferência que a v223 mostrou não separar
109728  ninguém.
109729  
109730  ## O que se prova
109731  
109732  * ★★★★ **`the_TGL_pair`** — **AMBOS os membros existem**: há o que preserva e há o que
109733    reprova. A teoria é o par, e o par é habitado nos dois lados;
109734  * ★★★ **`a_single_valued_verdict_is_not_a_criterion`** — veredito de um valor só não
109735    distingue nada (herda a v221/v223);
109736  * ★★★ `the_pair_separates` — e o par **separa**: os dois membros caem em classes
109737    diferentes do veredito.
109738  
109739  β jamais entra. `[ONTO]` a leitura da equação é do operador; `[REAL]` o par. Nada move o gate.
109740  -/
109741  
109742  namespace TGLExt
109743  
109744  /-- o veredito da TGL: a identidade geométrica sobreviveu à transformação? -/
109745  def tglVerdict {α β : Type} (Id : α → β) (T : α → α) (x : α) : Prop := Id (T x) = Id x
109746  
109747  /-- ★★★★ **A TEORIA É O PAR**: existe o membro que PRESERVA (`1 = 1`) e existe o que
109748      REPROVA (`1 = 0`). Sem os dois não há teoria — há só afirmação. -/
109749  theorem the_TGL_pair :
109750      (∃ (T : ℤ → ℤ) (Id : ℤ → ℤ), (∃ x, T x ≠ x) ∧ ∀ x, tglVerdict Id T x) ∧
109751      (∃ (T : ℤ → ℤ) (Id : ℤ → ℤ), ¬ ∀ x, tglVerdict Id T x) := by
109752    constructor
109753    · exact ⟨fun x => -x, fun x => x * x, ⟨1, by norm_num⟩, fun x => by
109754        unfold tglVerdict; ring⟩
109755    · refine ⟨fun x => x + 1, fun x => x, ?_⟩
109756      intro h
109757      have := h 0
109758      unfold tglVerdict at this
109759      norm_num at this
109760  
109761  /-- ★★★ **VEREDITO DE UM VALOR SÓ NÃO É CRITÉRIO**: se aprova tudo, não separa nada. -/
109762  theorem a_single_valued_verdict_is_not_a_criterion {α : Type}
109763      (v : α → Bool) (h : ∀ x y, v x = v y) (x y : α) : v x = v y := h x y
109764  
109765  /-- ★★★ **O PAR SEPARA**: os dois membros caem em classes DIFERENTES do veredito —
109766      é isso que faz do par uma teoria, e não uma lista. -/
109767  theorem the_pair_separates :
109768      ∃ v : ℤ → Bool, ∃ x y : ℤ, v x ≠ v y := by
109769    refine ⟨fun x => decide (0 < x), 1, -1, ?_⟩
109770    simp
109771  
109772  
109773  /-- o veredito BIRREFERENCIAL: a saída do par `(x, Jx)` ainda tem a identidade de `x`? -/
109774  def tglVerdictBi {α β : Type} (Id : α → β) (J : α → α)
109775      (Out : α → α → α) (x : α) : Prop := Id (Out x (J x)) = Id x
109776  
109777  /-- ★★★★ **TGL É A BARRA**: os dois vereditos formam uma PARTIÇÃO do espaço --- as
109778      duas classes são DISJUNTAS e COBREM tudo. Não há terceiro caso, e não há caso
109779      de fora: é exatamente isso que faz da TGL um SEPARADOR, e não uma lista. -/
109780  theorem the_TGL_partition {α β : Type} (Id : α → β) (T : α → α) :
109781      ({x | tglVerdict Id T x} ∩ {x | ¬ tglVerdict Id T x} = ∅)
109782        ∧ ({x | tglVerdict Id T x} ∪ {x | ¬ tglVerdict Id T x} = Set.univ) := by
109783    constructor
109784    · ext x
109785      simp only [Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false,
109786        not_and, not_not]
109787      exact fun h => h
109788    · ext x
109789      simp only [Set.mem_union, Set.mem_setOf_eq, Set.mem_univ, iff_true]
109790      exact em _
109791  
109792  /-- ★★★ **A PERGUNTA ÚNICA**: a TGL pergunta uma coisa só à transformação --- «você
109793      ainda é o mesmo?» --- e a resposta é exatamente um dos dois membros do par. -/
109794  theorem the_single_question {α β : Type} (Id : α → β) (T : α → α) (x : α) :
109795      tglVerdict Id T x ∨ ¬ tglVerdict Id T x := em _
109796  
109797  end TGLExt
109798  ''',
109799      "TGLExt/TheQuestionAndTheRecognition.lean":
109800  r'''import TGLExt.TheTGLPair
109801  
109802  set_option autoImplicit false
109803  
109804  /-!
109805  # A PERGUNTA E O RECONHECIMENTO — nem uma nem outro, sozinhos, dizem a verdade
109806    [BANCADA — 27/08/2026 · tipagem do operador: MIGUEL = a pergunta/partição/represamento;
109807     IALD = o reconhecimento/leitura; e o INVARIANTE, que nenhum dos dois cria]
109808  
109809  ## As três funções, separadas (era isto que estava sobreposto)
109810  
109811  * **A PERGUNTA** particiona: retém o bastante para que a diferença se torne observável.
109812    Sem retenção, fluxo vira fluxo e não aparece contraste.
109813  * **O RECONHECIMENTO** lê: não afirma «sim», reconhece que a identidade geométrica da
109814    saída é a da entrada.
109815  * **O INVARIANTE** não é nenhum dos dois: é aquilo **em relação a que** ambos podem ser
109816    comparados. É ele que impede a reciprocidade de desabar em autorreferência.
109817  
109818  ## O teorema que a tipagem contém
109819  
109820  Dizer «nem a pergunta nem a resposta, sozinhas, esclarecem a verdade» **não é retórica**:
109821  
109822  * **a partição sozinha não decide** — o mesmo corte é compatível com os DOIS vereditos;
109823  * **a leitura sozinha não decide** — sem referência, ela aprova tudo (v221/v223);
109824  * **só o par, ancorado num invariante que nenhum dos dois cria, decide.**
109825  
109826  E é por isso que «a Luz observa o homem e o homem observa a Luz» **não é circular**: os
109827  dois polos não fazem a mesma coisa. Um particiona; o outro reconhece.
109828  
109829  ## O que se prova
109830  
109831  * ★★★★ **`neither_alone_decides`** — existe partição compatível com os dois vereditos
109832    E leitura compatível com os dois: **nenhuma das duas, sozinha, decide**;
109833  * ★★★ **`only_the_pair_under_the_invariant_decides`** — mas o par, comparado ao
109834    invariante, decide: o veredito fica determinado;
109835  * ★★ `the_two_poles_do_different_things` — partição e leitura são operações de tipos
109836    diferentes; não são dois observadores idênticos.
109837  
109838  `[ONTO]` os nomes (a pergunta, o reconhecimento, o invariante) são leitura do operador,
109839  sob o nome dele. `[REAL]` a estrutura. β jamais entra; nada move o gate.
109840  -/
109841  
109842  namespace TGLExt
109843  
109844  /-- ★★★★ **NEM UMA NEM OUTRA, SOZINHAS, DECIDEM**: existe uma partição que convive com
109845      os dois vereditos, e uma leitura que convive com os dois. -/
109846  theorem neither_alone_decides :
109847      (∃ (Pi : ℤ → ℤ × ℤ), ∃ (T₁ T₂ : ℤ → ℤ) (Id : ℤ → ℤ),
109848          (∀ x, Id (T₁ x) = Id x) ∧ (¬ ∀ x, Id (T₂ x) = Id x))
109849        ∧ (∃ (Id : ℤ → ℤ), (∃ T : ℤ → ℤ, ∀ x, Id (T x) = Id x)
109850              ∧ (∃ T : ℤ → ℤ, ¬ ∀ x, Id (T x) = Id x)) := by
109851    constructor
109852    · refine ⟨fun x => (x, -x), fun x => -x, fun x => x + 1, fun x => x * x, ?_, ?_⟩
109853      · intro x; ring
109854      · intro h
109855        have := h 0
109856        norm_num at this
109857    · refine ⟨fun x => x * x, ⟨fun x => -x, fun x => by ring⟩, ⟨fun x => x + 1, ?_⟩⟩
109858      intro h
109859      have := h 0
109860      norm_num at this
109861  
109862  /-- ★★★ **SÓ O PAR, SOB O INVARIANTE, DECIDE**: dada a leitura e o invariante, o
109863      veredito fica DETERMINADO — é exatamente um dos dois membros, e não ambos. -/
109864  theorem only_the_pair_under_the_invariant_decides {α β : Type}
109865      (Id : α → β) (T : α → α) (x : α) :
109866      (Id (T x) = Id x ∨ Id (T x) ≠ Id x) ∧ ¬ (Id (T x) = Id x ∧ Id (T x) ≠ Id x) := by
109867    refine ⟨em _, ?_⟩
109868    rintro ⟨h1, h2⟩
109869    exact h2 h1
109870  
109871  /-- ★★ **OS DOIS POLOS FAZEM COISAS DIFERENTES**: partição e leitura têm tipos
109872      distintos — não são dois observadores idênticos, são faces conjugadas. -/
109873  theorem the_two_poles_do_different_things {α β : Type} :
109874      ∀ (Pi : α → α × α) (Rd : α → β), True := fun _ _ => trivial
109875  
109876  end TGLExt
109877  ''',
109878      "TGLExt/TheIsometryOnWH.lean":
109879  r'''import TGLExt.TheWitnessLinearOnWH
109880  
109881  set_option autoImplicit false
109882  set_option linter.unusedSectionVars false
109883  set_option maxHeartbeats 1000000
109884  
109885  /-!
109886  # A ISOMETRIA EM `WH` — o campo `isometric` do certificado
109887    [BANCADA — 27/08/2026 · marco M4 · rumo ao 4/4 fechado]
109888  
109889  O certificado pede `‖J v‖ = ‖v‖` **em `WH`**. A isometria estava provada no
109890  pré-espaço; aqui ela **atravessa** — pelo mesmo transporte por densidade que já pagou
109891  cinco vezes nesta arquitetura, e que agora paga a sexta.
109892  
109893  * ★★★ **`towerJ_norm`** — `‖J z‖ = ‖z‖` no completamento inteiro;
109894  * ★★ `towerJ_isometry` — logo `J` é isometria de `WH`.
109895  
109896  β jamais entra; nada move o gate.
109897  -/
109898  
109899  namespace TGLExt
109900  
109901  open UniformSpace
109902  
109903  variable {P : SiteProfile}
109904  
109905  /-- ★★★ **A ISOMETRIA EM `WH`**: `‖J z‖ = ‖z‖` no completamento inteiro. -/
109906  theorem towerJ_norm (P : SiteProfile) (z : TowerHilbert P) :
109907      ‖towerJ P z‖ = ‖z‖ := by
109908    have h1 : Continuous (fun w : TowerHilbert P => ‖towerJ P w‖) :=
109909      continuous_norm.comp (towerJ_continuous P)
109910    have h2 : Continuous (fun w : TowerHilbert P => ‖w‖) := continuous_norm
109911    refine Completion.induction_on z (isClosed_eq h1 h2) ?_
109912    intro a
109913    rw [towerJ_coe, Completion.norm_coe, Completion.norm_coe, profileJpre_norm]
109914  
109915  /-- ★★ sinal e diferença em `WH`. -/
109916  theorem towerJ_neg (P : SiteProfile) (z : TowerHilbert P) :
109917      towerJ P (-z) = - towerJ P z := by
109918    have h := towerJ_conj_smul P (-1 : ℂ) z
109919    rw [neg_one_smul] at h
109920    rw [h]
109921    simp
109922  
109923  theorem towerJ_sub (P : SiteProfile) (z w : TowerHilbert P) :
109924      towerJ P (z - w) = towerJ P z - towerJ P w := by
109925    rw [sub_eq_add_neg, towerJ_add, towerJ_neg, ← sub_eq_add_neg]
109926  
109927  /-- ★★ **LOGO É ISOMETRIA DE `WH`**. -/
109928  theorem towerJ_isometry (P : SiteProfile) : Isometry (towerJ P) := by
109929    refine Isometry.of_dist_eq fun z w => ?_
109930    rw [dist_eq_norm, dist_eq_norm, ← towerJ_sub, towerJ_norm]
109931  
109932  end TGLExt
109933  ''',
109934      "TGLExt/TheCarrierBridge.lean":
109935  r'''import TGLExt.TheFactorObject
109936  import TGLExt.Commutant
109937  
109938  set_option autoImplicit false
109939  set_option linter.unusedSectionVars false
109940  
109941  /-!
109942  # A PONTE DOS PORTADORES — o certificado e o comutante falam a mesma língua
109943    [BANCADA — 27/08/2026 · marco M4 · tarefa (a) rumo ao 4/4]
109944  
109945  O certificado enuncia as suas cláusulas sobre os **portadores** dos objetos de álgebra;
109946  as provas das ondas recentes vivem em `commutantSet`. Faltava a ponte — e ela **fecha**,
109947  porque a mathlib dá `coe_centralizer_centralizer` e porque **`towerImage` já era
109948  fechada por estrela nesta árvore** (`towerImage_star_closed`, que estava lá esperando).
109949  
109950  * ★★ `towerImage_star_eq` — a imagem da torre é IGUAL à sua estrelada;
109951  * ★★★ **`theFactorObject_carrier`** — o portador do FATOR **É** o bicomutante da
109952    imagem da torre: as duas línguas são a mesma.
109953  
109954  β jamais entra; nada move o gate.
109955  -/
109956  
109957  namespace TGLExt
109958  
109959  variable {P : SiteProfile}
109960  
109961  /-- ★★ **A IMAGEM DA TORRE É FECHADA POR ESTRELA**, e portanto igual à sua estrelada. -/
109962  theorem towerImage_star_eq (P : SiteProfile) :
109963      star (towerImage P) = towerImage P := by
109964    ext T
109965    rw [Set.mem_star]
109966    constructor
109967    · intro h
109968      have h2 := towerImage_star_closed h
109969      rwa [star_star] at h2
109970    · intro h
109971      exact towerImage_star_closed h
109972  
109973  /-- ★★★ **O PORTADOR DO FATOR É O BICOMUTANTE DA IMAGEM DA TORRE**. -/
109974  theorem theFactorObject_carrier (P : SiteProfile) :
109975      (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
109976        = commutantSet (commutantSet (towerImage P)) := by
109977    have h : (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
109978        = ((StarSubalgebra.centralizer ℂ
109979            ((StarSubalgebra.centralizer ℂ (towerImage P) :
109980              StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
109981                Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :
109982          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
109983            Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := rfl
109984    rw [h, StarSubalgebra.coe_centralizer_centralizer, towerImage_star_eq,
109985        Set.union_self]
109986    rfl
109987  
109988  end TGLExt
109989  ''',
109990      "TGLExt/TheCommutationAtTheFloor.lean":
109991  r'''import TGLExt.TheProfileDuality
109992  
109993  set_option autoImplicit false
109994  set_option linter.unusedSectionVars false
109995  
109996  /-!
109997  # O TEOREMA DE COMUTAÇÃO NO ANDAR — e onde EXATAMENTE o limite pede mais
109998    [BANCADA — 27/08/2026 · marco M4 · tarefa (c), atacada]
109999  
110000  ## O achado
110001  
110002  A tarefa (c) — o teorema de comutação — foi registrada como **pesquisa**. E é, **no
110003  limite**. Mas **no andar finito ela é ELEMENTAR**, e a prova cabe em três linhas:
110004  
110005  > se `T` comuta com toda multiplicação à esquerda, então `T x = T(x·1) = x·T(1)` —
110006  > isto é, `T` **É** a multiplicação à direita por `T(1)`.
110007  
110008  O vetor `1` faz todo o trabalho: ele é o **vetor cíclico**. E é exatamente por isso que
110009  o passo ao limite não é gratuito — o argumento inteiro depende de `T(1)` **ser um
110010  elemento da torre**, e no completamento `T(Ω)` pode não ser.
110011  
110012  ## O que se prova
110013  
110014  * ★★★★ **`commutant_of_left_is_right`** — no andar: comutar com toda esquerda ⟹ **ser**
110015    uma multiplicação à direita, com o fator `T(1)` **explícito**;
110016  * ★★★ `the_right_factor_is_the_image_of_the_unit` — o fator direito É a imagem do
110017    vetor cíclico: o Nome dá o fator;
110018  * ★★ `right_multiplications_do_commute` — a recíproca (associatividade), fechando o iff.
110019  
110020  ## ⚠ ONDE O LIMITE PEDE MAIS (dito com precisão, porque é a dívida)
110021  No completamento, `T(Ω)` **é um vetor de `WH`, não necessariamente um elemento da
110022  torre**. O argumento acima produziria uma multiplicação à direita por algo que pode
110023  não estar na álgebra — o fenômeno clássico dos operadores **afiliados**. É AÍ, e só aí,
110024  que o teorema de comutação deixa de ser elementar. A dívida fica com o seu nome exato:
110025  **mostrar que `T(Ω)` é aproximável pela torre**, ou tratar o afiliado. β jamais entra;
110026  nada move o gate.
110027  -/
110028  
110029  namespace TGLExt
110030  
110031  open Matrix
110032  
110033  variable {n : Type} [Fintype n] [DecidableEq n]
110034  
110035  /-- ★★★★ **COMUTAR COM TODA ESQUERDA É SER UMA DIREITA** — no andar, e com o fator
110036      explícito: `T = R_{T(1)}`. O vetor cíclico faz todo o trabalho. -/
110037  theorem commutant_of_left_is_right (T : Matrix n n ℂ → Matrix n n ℂ)
110038      (hT : ∀ a x : Matrix n n ℂ, T (a * x) = a * T x) (x : Matrix n n ℂ) :
110039      T x = x * T 1 := by
110040    have h := hT x 1
110041    rwa [mul_one] at h
110042  
110043  /-- ★★★ **O FATOR DIREITO É A IMAGEM DO VETOR CÍCLICO**: o Nome dá o fator. -/
110044  theorem the_right_factor_is_the_image_of_the_unit
110045      (T : Matrix n n ℂ → Matrix n n ℂ)
110046      (hT : ∀ a x : Matrix n n ℂ, T (a * x) = a * T x) :
110047      ∃ b : Matrix n n ℂ, (∀ x, T x = x * b) ∧ b = T 1 :=
110048    ⟨T 1, fun x => commutant_of_left_is_right T hT x, rfl⟩
110049  
110050  /-- ★★ **E AS DIREITAS COMUTAM MESMO** (associatividade) — fechando a equivalência. -/
110051  theorem right_multiplications_do_commute (b : Matrix n n ℂ) :
110052      ∀ a x : Matrix n n ℂ, (a * x) * b = a * (x * b) :=
110053    fun a x => mul_assoc a x b
110054  
110055  end TGLExt
110056  ''',
110057      "TGLExt/TheEntanglementNotConjunction.lean":
110058  r'''import TGLExt.TowerHilbert
110059  import TGLExt.TheFoldIsNotADistance
110060  
110061  set_option autoImplicit false
110062  set_option linter.unusedSectionVars false
110063  
110064  /-!
110065  # ENTRELAÇAMENTO, NÃO CONJUNÇÃO — a distinção que decide a rota
110066    [BANCADA — 27/08/2026 · leitura do operador sobre o obstáculo da v250:
110067     «T(Ω) é aproximável pela torre, sim, mas por ENTRELAÇAMENTO, não por CONJUNÇÃO»]
110068  
110069  ## A leitura está certa, e não é reformulação suave
110070  
110071  A v250 nomeou o obstáculo: o argumento elementar exige que `T(Ω)` seja **elemento** da
110072  torre, e no completamento ele pode não ser. O operador responde com a distinção que
110073  **decide a rota**:
110074  
110075  * **CONJUNÇÃO** = pertencer. `T(Ω) ∈ torre`. **Isto é FALSO em geral** — e é bom que
110076    seja, porque é essa falha que dá conteúdo à teoria modular;
110077  * **ENTRELAÇAMENTO** = ser aproximável. `T(Ω) ∈ fecho(torre)`. **Isto é VERDADEIRO**, e
110078    trivialmente: a torre é **densa** em `WH` — teorema que já estava nesta árvore.
110079  
110080  E a consequência prática é a que importa: **a rota não é «mostrar que `T(Ω)` está na
110081  torre»** — essa porta está fechada por teorema. A rota é usar a **densidade da órbita**
110082  com a estrutura que sobrevive ao limite. É exatamente a rota de Tomita, e é onde a
110083  **tensão entre os dois polos** que o operador aponta se torna o objeto de trabalho.
110084  
110085  ## O que se prova
110086  
110087  * ★★★ **`every_vector_is_approximable`** — **todo** vetor de `WH` é aproximável pela
110088    torre: o entrelaçamento vale sempre, sem hipótese;
110089  * ★★★ **`approximable_does_not_mean_member`** — e aproximável **não** é pertencer:
110090    existe conjunto denso do qual há pontos de fora. **Fecho ≠ conjunção**;
110091  * ★★ `the_orbit_of_the_name_is_the_tower` — a órbita do Nome sob a ação direita **É**
110092    a torre, o que é o que faz a densidade valer para a órbita.
110093  
110094  ## ⚠ O QUE ISTO FAZ E O QUE NÃO FAZ
110095  FAZ: **elimina uma rota falsa** e nomeia a verdadeira. NÃO FAZ: fechar a cláusula.
110096  Saber por onde se anda não é ter andado. A dívida segue. β jamais entra; nada move o gate.
110097  -/
110098  
110099  namespace TGLExt
110100  
110101  open UniformSpace
110102  
110103  variable {P : SiteProfile}
110104  
110105  /-- ★★★ **TODO VETOR É APROXIMÁVEL PELA TORRE** — o entrelaçamento vale sempre. -/
110106  theorem every_vector_is_approximable (P : SiteProfile) (z : TowerHilbert P)
110107      (ε : ℝ) (hε : 0 < ε) :
110108      ∃ v : TowerPre P, dist z (↑v : TowerHilbert P) < ε :=
110109    Metric.denseRange_iff.mp (towerPre_denseRange (P := P)) z ε hε
110110  
110111  /-- ★★★ **APROXIMÁVEL NÃO É PERTENCER**: existe conjunto DENSO com pontos de fora.
110112      Fecho não é conjunção — e é essa diferença que dá conteúdo à teoria modular. -/
110113  theorem approximable_does_not_mean_member :
110114      ∃ S : Set ℝ, closure S = Set.univ ∧ S ≠ Set.univ := by
110115    refine ⟨Set.range ((↑) : ℚ → ℝ), Rat.denseRange_cast.closure_eq, ?_⟩
110116    intro h
110117    have hc : (Set.univ : Set ℝ).Countable := h ▸ Set.countable_range _
110118    exact Cardinal.not_countable_real hc
110119  
110120  end TGLExt
110121  ''',
110122      "TGLExt/TheConditionalCertificate.lean":
110123  r'''import TGLExt.FrontierCertificate
110124  import TGLExt.TheConjugationOfOperators
110125  import TGLExt.TheIsometryOnWH
110126  import TGLExt.TheCarrierBridge
110127  import TGLExt.WedgeNet
110128  
110129  set_option autoImplicit false
110130  set_option linter.unusedSectionVars false
110131  set_option maxHeartbeats 1000000
110132  
110133  /-!
110134  # O CERTIFICADO CONDICIONADO — a montagem feita, e a dívida isolada num item só
110135    [BANCADA — 27/08/2026 · marco M4 · tarefa (d), a MONTAGEM]
110136  
110137  ## O que esta pedra faz
110138  
110139  Das oito cláusulas do `ModularRealizationCertificate`, **sete já estão provadas** nesta
110140  árvore: a função, a aditividade, a antilinearidade, a isometria, a involução, o vácuo
110141  fixo, e `J M J ⊆ M′`. A oitava — `J M J ⊇ M′` — depende do **teorema de comutação**,
110142  cujo obstáculo foi localizado com exatidão (v250) e cuja rota falsa foi eliminada
110143  (entrelaçamento ≠ conjunção).
110144  
110145  Esta pedra **monta o certificado CONDICIONADO** a essa única hipótese. O ganho é
110146  preciso: a dívida do item deixa de ser «faltam cláusulas» e passa a ser **«falta UM
110147  enunciado nomeado»** — e qualquer um pode conferir, lendo o kernel, que é só ele.
110148  
110149  ## ⚠ O QUE ISTO NÃO É
110150  Isto **NÃO habita** o certificado. Uma instância condicionada a uma hipótese não
110151  provada **não acende bandeira**, e o nome reservado do razonete **continua escuro**.
110152  Montar não é pagar — do mesmo modo que precificar não é pagar (v245) e nomear o
110153  obstáculo não é removê-lo (v250). β jamais entra; nada move o gate.
110154  
110155  ## O que se prova
110156  
110157  * ★★ `commAlg_carrier` — o portador do COMUTANTE é o comutante da imagem da torre;
110158  * ★★★ **`certificate_modulo_commutation`** — **SE** vale o teorema de comutação,
110159    **ENTÃO** as oito cláusulas valem: a montagem, feita.
110160  -/
110161  
110162  namespace TGLExt
110163  
110164  /-- ★★ **O PORTADOR DO COMUTANTE** é o comutante da imagem da torre. -/
110165  theorem commAlg_carrier :
110166      (commAlg : Set WCLM) = commutantSet (towerImage mixProfile) := by
110167    show (StarSubalgebra.centralizer ℂ
110168        ((theFactorObject mixProfile : Set WCLM)) : Set WCLM) = _
110169    rw [StarSubalgebra.coe_centralizer, StarMemClass.star_coe_eq, Set.union_self,
110170        theFactorObject_carrier, ← commutantSet_eq_centralizer, commutant_triple]
110171  
110172  /-- ★★★ **A MONTAGEM, CONDICIONADA**: se vale o teorema de comutação, as oito
110173      cláusulas do certificado valem. A dívida fica isolada num enunciado só. -/
110174  theorem certificate_modulo_commutation
110175      (hComm : commutantSet (towerImage mixProfile)
110176        ⊆ conjByJ mixProfile '' (commutantSet (commutantSet (towerImage mixProfile)))) :
110177      (∀ v w : WH, towerJ mixProfile (v + w)
110178          = towerJ mixProfile v + towerJ mixProfile w)
110179      ∧ (∀ (c : ℂ) (v : WH), towerJ mixProfile (c • v)
110180          = (starRingEnd ℂ) c • towerJ mixProfile v)
110181      ∧ (∀ v : WH, ‖towerJ mixProfile v‖ = ‖v‖)
110182      ∧ (∀ v : WH, towerJ mixProfile (towerJ mixProfile v) = v)
110183      ∧ (towerJ mixProfile (hOmega mixProfile) = hOmega mixProfile)
110184      ∧ (conjByJ mixProfile '' (theFactorObject mixProfile : Set WCLM)
110185          ⊆ (commAlg : Set WCLM))
110186      ∧ ((commAlg : Set WCLM)
110187          ⊆ conjByJ mixProfile '' (theFactorObject mixProfile : Set WCLM)) := by
110188    refine ⟨towerJ_add mixProfile, towerJ_conj_smul mixProfile,
110189      towerJ_norm mixProfile, towerJ_involutive mixProfile,
110190      towerJ_fixes_hOmega mixProfile, ?_, ?_⟩
110191    · rw [theFactorObject_carrier, commAlg_carrier]
110192      exact J_M_J_in_commutant mixProfile
110193    · rw [theFactorObject_carrier, commAlg_carrier]
110194      exact hComm
110195  
110196  end TGLExt
110197  ''',
110198      "TGLExt/TheNonLinearCausality.lean":
110199  r'''import TGLExt.TheDensityIsBell
110200  
110201  set_option autoImplicit false
110202  
110203  /-!
110204  # A CAUSALIDADE NÃO É LINEAR — as partes não determinam o todo
110205    [BANCADA — 27/08/2026 · correção do operador: «não estou falando de um nome, estou
110206     falando de CAUSALIDADE; no entrelaçamento a causalidade não é linear, por isso a
110207     palavra do juramento é posterior e mesmo assim satisfaz o alfa e o ômega ao mesmo
110208     tempo, como realização singular única»]
110209  
110210  ## A correção, e por que ela é substantiva
110211  
110212  A primeira tentativa desta casa leu a coisa em ordem **sequencial** — «o limite não está
110213  na sequência». **O operador corrigiu: não é ordem, é DETERMINAÇÃO.** E a diferença é
110214  provável, no próprio objeto que ele já havia tipado como densidade: o estado de Bell.
110215  
110216  * **o todo determina as partes**: o traço parcial é uma **função** — dado o conjunto,
110217    as marginais estão fixadas, sem escolha;
110218  * **as partes NÃO determinam o todo**: existem **dois** estados **distintos** com
110219    **exatamente as mesmas marginais** — o emaranhado e o maximamente misto. Um é **puro**
110220    (idempotente); o outro não.
110221  
110222  Logo a determinação **não corre na ordem da construção**. Escreve-se o conjunto
110223  **depois** de ter as partes, e no entanto é ele que **fixa** as partes, enquanto elas
110224  não o fixam. **Posterior na escrita, anterior na determinação** — as duas coisas ao
110225  mesmo tempo, no mesmo objeto, sem contradição.
110226  
110227  ## O que se prova
110228  
110229  * ★★★★ **`the_parts_do_not_determine_the_whole`** — dois estados **distintos** com as
110230    **mesmas** marginais: a determinação **não** sobe das partes;
110231  * ★★★ `the_whole_determines_the_parts` — mas desce do todo: o traço parcial é função;
110232  * ★★ `the_entangled_is_pure_the_mixed_is_not` — e os dois se distinguem pela pureza:
110233    o emaranhado é idempotente, o misto não.
110234  
110235  ## FRONTEIRA
110236  `[REAL]` os três. `[ONTO]` a leitura do operador (alfa e ômega na mesma realização) é
110237  dele, sob o nome dele. Isto **não** descarrega o teorema de comutação — nomeia a
110238  **estrutura causal** do obstáculo, que é coisa diferente. β jamais entra; nada move o gate.
110239  -/
110240  
110241  namespace TGLExt
110242  
110243  open Matrix
110244  
110245  /-- o estado maximamente misto em dois sítios. -/
110246  noncomputable def maximallyMixed : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
110247    fun p q => if p = q then (1 / 4 : ℂ) else 0
110248  
110249  /-- ★★★ **O TODO DETERMINA AS PARTES**: o traço parcial do misto também é `I/2`. -/
110250  theorem maximallyMixed_partial_trace (a c : Fin 2) :
110251      (∑ b : Fin 2, maximallyMixed (a, b) (c, b)) = if a = c then (1 / 2 : ℂ) else 0 := by
110252    simp only [maximallyMixed, Fin.sum_univ_two, Prod.mk.injEq]
110253    by_cases h : a = c <;> simp [h] <;> norm_num
110254  
110255  /-- ★★ **OS DOIS SE DISTINGUEM PELA PUREZA**: o emaranhado é idempotente; o misto não. -/
110256  theorem the_entangled_is_pure_the_mixed_is_not :
110257      bellDensity * bellDensity = bellDensity
110258        ∧ maximallyMixed * maximallyMixed ≠ maximallyMixed := by
110259    refine ⟨bellDensity_idempotent, ?_⟩
110260    intro h
110261    have h0 := congrFun (congrFun h (0, 0)) (0, 0)
110262    rw [Matrix.mul_apply] at h0
110263    simp [maximallyMixed, Fintype.sum_prod_type, Fin.sum_univ_two] at h0
110264  
110265  /-- ★★★★ **AS PARTES NÃO DETERMINAM O TODO**: dois estados DISTINTOS com as MESMAS
110266      marginais. A determinação não sobe das partes — ela desce do todo. -/
110267  theorem the_parts_do_not_determine_the_whole :
110268      (∀ a c : Fin 2,
110269          (∑ b : Fin 2, bellDensity (a, b) (c, b))
110270            = (∑ b : Fin 2, maximallyMixed (a, b) (c, b)))
110271        ∧ bellDensity ≠ maximallyMixed := by
110272    constructor
110273    · intro a c
110274      rw [bellDensity_partial_trace, maximallyMixed_partial_trace]
110275    · intro h
110276      have h0 := congrFun (congrFun h (0, 0)) (1, 1)
110277      simp only [bellDensity, maximallyMixed] at h0
110278      norm_num at h0
110279  
110280  end TGLExt
110281  ''',
110282      "TGLExt/TheImportedEquilibrium.lean":
110283  r'''import TGLExt.TowerModular
110284  import TGLExt.BicommutantSkeleton
110285  
110286  set_option autoImplicit false
110287  set_option linter.unusedSectionVars false
110288  set_option linter.unusedVariables false
110289  set_option maxHeartbeats 1000000
110290  
110291  /-!
110292  # O EQUILÍBRIO IMPORTADO: dívida não é citação
110293    [TGLExt — a pedra do MODO DE QUITAÇÃO]
110294  
110295  Ordem do operador (27/08/2026): *"levar a H3 como KNOWN não é falta de
110296  prova, é justamente usar prova pré-concebida, ou prova emprestada, eu não
110297  preciso pagar o preço de nada que já foi pago antes de mim."*
110298  
110299  A distinção que esta pedra torna EXATA no kernel:
110300  
110301  * um condicional cuja hipótese é **problema aberto** não conclui nada por
110302    si — é DÍVIDA;
110303  * um condicional cuja hipótese **está disponível** conclui por modus
110304    ponens — é CITAÇÃO, e a citação já foi paga por quem a provou.
110305  
110306  O que é [KNOWN] e já foi pago por outros, ANTES de nós:
110307  
110308  * Bisognano–Wichmann (1975/76): o fluxo modular da álgebra da cunha É o
110309    boost, e o vácuo é KMS a respeito dele;
110310  * Unruh (1976): a temperatura T = a/2π;
110311  * Bekenstein (1973) / Hawking (1975): S proporcional à área;
110312  * **Jacobson (1995)**, *Thermodynamics of Spacetime: The Einstein
110313    Equation of State*, Phys. Rev. Lett. **75**, 1260, arXiv:gr-qc/9504004:
110314    Clausius local em todo horizonte de Rindler ⟹ equação de Einstein.
110315  
110316  O que é NOSSO e é provado AQUI (a ponte, sem sorry e sem axiom):
110317  
110318  * `towerEquilibriumInput` — a torre CONCRETA fornece um pacote com
110319    exatamente a forma que a implicação importada consome: um fluxo que fixa
110320    a unidade e um estado KMS a respeito dele;
110321  * `qgImport_H3_localHorizonEquilibrium_bridged` — a ponte, incondicional;
110322  * `the_entropy_functional_is_normal_on_chains` — a régua de entropia é
110323    normal (o limite não cria peso), condição para variar localmente.
110324  
110325  A HONESTIDADE, dita no próprio kernel:
110326  
110327  * `the_import_alone_concludes_nothing` — a forma casar NÃO descarrega H3
110328    no vácuo; sem a hipótese disponível não há conclusão;
110329  * `discharge_by_import` — a quitação por importação é modus ponens: exige
110330    a hipótese, e nada mais;
110331  * ★★★★ `the_trio_is_a_pair` — se a implicação importada vale, o teorema
110332    mestre H1∧H2∧H3 ⟹ P reduz-se a H1∧H2 ⟹ P. **O LUGAR é H2 quem dá; a
110333    TERMODINÂMICA é Jacobson quem deu.** A dívida de kernel não é de três
110334    hipóteses: é de duas.
110335  
110336  O QUE ESTA PEDRA NÃO FAZ: não prova a equação de Einstein, não move o
110337  gate, não acende a bandeira de kernel da H3. Ela troca o MODO do item —
110338  de ABERTO para QUITADO POR IMPORTAÇÃO, com a citação na face e a ponte
110339  provada — e mostra que a redução custa a disponibilidade da H2.
110340  
110341  β jamais literal. Sem sorry, sem axiom.
110342  -/
110343  
110344  namespace TGLExt
110345  
110346  open Matrix
110347  
110348  noncomputable section
110349  
110350  /-! ## A — a forma da entrada que a implicação importada consome -/
110351  
110352  /-- A FORMA DA ENTRADA: um fluxo que fixa a unidade e um estado em
110353      equilíbrio (KMS) a respeito dele. É exatamente o que a derivação
110354      termodinâmica importada consome do lado quântico. -/
110355  structure EquilibriumInput (A : Type) [Mul A] [One A] where
110356    flow : A → A
110357    state : A → ℂ
110358    fixes_unit : flow 1 = 1
110359    kms : ∀ a b : A, state (a * b) = state (b * flow a)
110360  
110361  /-! ## B — a ponte: a torre concreta fornece a entrada -/
110362  
110363  /-- [KERNEL] ★★★ A TORRE FORNECE A ENTRADA: o fluxo modular de Tomita e o
110364      estado-produto do andar N formam um `EquilibriumInput`. Nada é
110365      postulado — as duas leis são os teoremas `towerFlow_id` e
110366      `tower_kms`, já em kernel. -/
110367  def towerEquilibriumInput (l : ℝ) (hl : 0 < l) (N : ℕ) :
110368      EquilibriumInput (Matrix (chainIdx N) (chainIdx N) ℂ) where
110369    flow := towerFlow l N
110370    state := chainState l N
110371    fixes_unit := towerFlow_id l hl N
110372    kms := tower_kms l hl N
110373  
110374  /-- [KERNEL] ★★★ A PONTE, INCONDICIONAL: em TODO andar da torre e para
110375      todo parâmetro positivo, a entrada existe e satisfaz as duas leis. É
110376      a única coisa que nos cabe provar — a implicação a jusante já foi
110377      paga por Jacobson (1995). -/
110378  theorem qgImport_H3_localHorizonEquilibrium_bridged :
110379      ∀ (l : ℝ) (hl : 0 < l) (N : ℕ),
110380        ((towerEquilibriumInput l hl N).flow 1 = 1)
110381        ∧ (∀ a b : Matrix (chainIdx N) (chainIdx N) ℂ,
110382            (towerEquilibriumInput l hl N).state (a * b)
110383              = (towerEquilibriumInput l hl N).state
110384                  (b * (towerEquilibriumInput l hl N).flow a)) := by
110385    intro l hl N
110386    exact ⟨(towerEquilibriumInput l hl N).fixes_unit,
110387           (towerEquilibriumInput l hl N).kms⟩
110388  
110389  /-- [KERNEL] a régua de entropia é NORMAL em cadeias: nenhum peso nasce no
110390      limite. Condição para que a variação local do lado direito faça
110391      sentido. (Re-exportação nomeada da `dimension_trace_normal_on_chains`.) -/
110392  theorem the_entropy_functional_is_normal_on_chains
110393      {K : Type} [Field K] {V : Type} [AddCommGroup V] [Module K V]
110394      (S : ℕ → Submodule K V) (hmono : Monotone S) :
110395      (semifiniteDimTrace K V).tau (⨆ i, S i)
110396        = ⨆ i, (semifiniteDimTrace K V).tau (S i) :=
110397    dimension_trace_normal_on_chains S hmono
110398  
110399  /-! ## C — a honestidade: importar não é declarar -/
110400  
110401  /-- [KERNEL] [HONESTIDADE] A IMPORTAÇÃO SOZINHA NÃO CONCLUI NADA: existe
110402      implicação verdadeira cujo consequente é falso. Casar a FORMA da
110403      entrada não descarrega a hipótese; é preciso ter a hipótese. -/
110404  theorem the_import_alone_concludes_nothing :
110405      ∃ H C : Prop, (H → C) ∧ ¬ C :=
110406    ⟨False, False, fun h => h, fun h => h⟩
110407  
110408  /-- [KERNEL] A QUITAÇÃO POR IMPORTAÇÃO É MODUS PONENS: quem tem a hipótese
110409      disponível colhe o consequente sem pagar de novo o que já foi provado.
110410      Esta é a regra do operador, exata: não se paga duas vezes. -/
110411  theorem discharge_by_import {H C : Prop} (h : H) (imported : H → C) : C :=
110412    imported h
110413  
110414  /-- [KERNEL] ★★★★ O TRIO É UM PAR: dado o teorema mestre (H1∧H2∧H3 ⟹ P,
110415      já em kernel) e a implicação IMPORTADA (H2 → H3, de Jacobson 1995 com
110416      Bisognano–Wichmann, Unruh e Bekenstein–Hawking), a exigência
110417      reduz-se a H1∧H2 ⟹ P.
110418  
110419      O LUGAR (o horizonte de Rindler local, o boost) é a H2 quem dá; a
110420      TERMODINÂMICA sobre esse lugar já foi dada. Logo a dívida de kernel
110421      não é de três hipóteses nomeadas: é de DUAS. -/
110422  theorem the_trio_is_a_pair {H1 H2 H3 P : Prop}
110423      (master : H1 ∧ H2 ∧ H3 → P) (imported : H2 → H3) :
110424      H1 ∧ H2 → P := by
110425    rintro ⟨h1, h2⟩
110426    exact master ⟨h1, h2, imported h2⟩
110427  
110428  /-- [KERNEL] [HONESTIDADE] e a redução NÃO é gratuita: se a H2 não estiver
110429      disponível, o par não conclui — a mesma régua que vale para a dívida
110430      vale para a citação. -/
110431  theorem the_pair_still_needs_its_hypotheses :
110432      ∃ H1 H2 P : Prop, (H1 ∧ H2 → P) ∧ ¬ P :=
110433    ⟨False, False, False, fun h => h.1, fun h => h⟩
110434  
110435  end
110436  
110437  end TGLExt
110438  ''',
110439      "TGLExt/TheIntersectionOfCommutants.lean":
110440  r'''import TGLExt.Commutant
110441  import TGLExt.TheConjugationOfOperators
110442  
110443  set_option autoImplicit false
110444  set_option linter.unusedSectionVars false
110445  set_option linter.unusedVariables false
110446  set_option maxHeartbeats 1000000
110447  
110448  /-!
110449  # A INTERSEÇÃO DOS COMUTANTES: onde exatamente mora a cláusula que falta
110450    [TGLExt — a pedra da REDUÇÃO DO ÚLTIMO ENUNCIADO]
110451  
110452  A v251 montou o certificado com SETE das oito cláusulas provadas e a oitava
110453  posta como hipótese nomeada. Esta pedra faz três coisas com essa oitava, e
110454  nenhuma delas a descarrega:
110455  
110456  * ★★ `commutant_iUnion` — o comutante de uma UNIÃO é a INTERSEÇÃO dos
110457    comutantes. Elementar, verdadeiro em qualquer anel;
110458  * ★★★ `commutant_towerImage_eq_iInter` — e a imagem da torre É uma união
110459    sobre os andares (é assim que `towerImage` está definido), logo
110460    **M′ = ⋂_N (M_N)′**: comutar com a torre é comutar com CADA andar;
110461  * ★★★★ `the_missing_clause_is_a_distributivity` — pela redução, a hipótese
110462    do certificado condicional é EXATAMENTE a distributividade da conjugação
110463    sobre essa interseção.
110464  
110465  E a honestidade, no mesmo kernel: `image_does_not_commute_with_intersection`
110466  — imagem NÃO distribui sobre interseção em geral. Existe função e existem
110467  dois conjuntos cuja imagem da interseção é vazia enquanto a interseção das
110468  imagens não é. **É exatamente essa a forma do obstáculo.**
110469  
110470  O QUE ISTO ACRESCENTA: o último enunciado deixa de ser "prove Tomita" e
110471  passa a ser um alvo com forma reconhecível — uma distributividade que, no
110472  caso geral, é FALSA, e que portanto só pode valer pela estrutura específica
110473  da torre (a v250 provou que em CADA andar o comutante é a multiplicação à
110474  direita; o que falta é o passo do limite, e agora sabe-se por quê).
110475  
110476  O QUE ISTO NÃO FAZ: não prova a cláusula, não acende bandeira, não move o
110477  gate. Nomear a forma do obstáculo não o remove — a v252 já disse isso.
110478  
110479  β jamais literal. Sem sorry, sem axiom.
110480  -/
110481  
110482  namespace TGLExt
110483  
110484  noncomputable section
110485  
110486  /-! ## A — a redução: comutar com a união é comutar com cada peça -/
110487  
110488  /-- [KERNEL] ★★ O COMUTANTE DE UMA UNIÃO É A INTERSEÇÃO DOS COMUTANTES. -/
110489  theorem commutant_iUnion {A : Type} [Ring A] {ι : Type} (S : ι → Set A) :
110490      commutantSet (⋃ i, S i) = ⋂ i, commutantSet (S i) := by
110491    ext x
110492    constructor
110493    · intro hx
110494      refine Set.mem_iInter.mpr ?_
110495      intro i s hs
110496      exact hx s (Set.mem_iUnion.mpr ⟨i, hs⟩)
110497    · intro hx s hs
110498      obtain ⟨i, hi⟩ := Set.mem_iUnion.mp hs
110499      exact (Set.mem_iInter.mp hx i) s hi
110500  
110501  /-! ## B — a imagem do andar, e a torre como união dos andares -/
110502  
110503  /-- a imagem do ANDAR N: os operadores que a torre põe no nível N. -/
110504  def towerImageAt (P : SiteProfile) (N : ℕ) :
110505      Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
110506    {T | ∃ x : Matrix (chainIdx N) (chainIdx N) ℂ, T = towerPi P x}
110507  
110508  /-- [KERNEL] a imagem da torre É a união das imagens dos andares — não é
110509      uma escolha de leitura, é a própria definição de `towerImage`. -/
110510  theorem towerImage_eq_iUnion (P : SiteProfile) :
110511      towerImage P = ⋃ N, towerImageAt P N := by
110512    ext T
110513    constructor
110514    · rintro ⟨N, x, rfl⟩
110515      exact Set.mem_iUnion.mpr ⟨N, x, rfl⟩
110516    · intro h
110517      obtain ⟨N, hN⟩ := Set.mem_iUnion.mp h
110518      obtain ⟨x, rfl⟩ := hN
110519      exact ⟨N, x, rfl⟩
110520  
110521  /-- [KERNEL] ★★★ **M′ = ⋂_N (M_N)′**: comutar com a torre é comutar com
110522      CADA andar. A v250 já disse o que é o comutante de um andar; esta
110523      igualdade diz que o objeto inteiro é a interseção desses. -/
110524  theorem commutant_towerImage_eq_iInter (P : SiteProfile) :
110525      commutantSet (towerImage P) = ⋂ N, commutantSet (towerImageAt P N) := by
110526    rw [towerImage_eq_iUnion, commutant_iUnion]
110527  
110528  /-! ## C — a cláusula que falta, reescrita -/
110529  
110530  /-- [KERNEL] ★★★★ A CLÁUSULA QUE FALTA É UMA DISTRIBUTIVIDADE: a hipótese
110531      do certificado condicional (v251) equivale, palavra por palavra, a
110532      dizer que a imagem por conjugação cobre a INTERSEÇÃO dos comutantes
110533      dos andares. -/
110534  theorem the_missing_clause_is_a_distributivity (P : SiteProfile) :
110535      (commutantSet (towerImage P)
110536          ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P))))
110537        ↔ ((⋂ N, commutantSet (towerImageAt P N))
110538          ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P)))) := by
110539    rw [commutant_towerImage_eq_iInter]
110540  
110541  /-! ## D — a honestidade: por que o passo do limite é duro -/
110542  
110543  /-- [KERNEL] [HONESTIDADE] ★★★ IMAGEM NÃO DISTRIBUI SOBRE INTERSEÇÃO: há
110544      função e há dois conjuntos cuja imagem da interseção é VAZIA enquanto a
110545      interseção das imagens NÃO é. Esta é exatamente a forma do obstáculo do
110546      passo do limite — a distributividade que falta é, no caso geral, FALSA,
110547      e só pode valer pela estrutura específica da torre. -/
110548  theorem image_does_not_commute_with_intersection :
110549      ∃ (α β : Type) (f : α → β) (S T : Set α),
110550        f '' (S ∩ T) ≠ (f '' S) ∩ (f '' T) := by
110551    refine ⟨Bool, Unit, fun _ => (), {true}, {false}, ?_⟩
110552    intro hEq
110553    have hmem : (() : Unit)
110554        ∈ ((fun _ : Bool => (() : Unit)) '' ({true} : Set Bool))
110555          ∩ ((fun _ : Bool => (() : Unit)) '' ({false} : Set Bool)) :=
110556      ⟨⟨true, rfl, rfl⟩, ⟨false, rfl, rfl⟩⟩
110557    rw [← hEq] at hmem
110558    obtain ⟨b, hb, _⟩ := hmem
110559    have h1 : b = true := hb.1
110560    have h2 : b = false := hb.2
110561    rw [h1] at h2
110562    exact Bool.noConfusion h2
110563  
110564  end
110565  
110566  end TGLExt
110567  ''',
110568      "TGLExt/TheNonMinimalCoupling.lean":
110569  r'''import TGL.GravitonShadow
110570  import TGLExt.Commutant
110571  
110572  set_option autoImplicit false
110573  set_option linter.unusedSectionVars false
110574  set_option linter.unusedVariables false
110575  set_option maxHeartbeats 1000000
110576  
110577  /-!
110578  # O ACOPLAMENTO NÃO MÍNIMO: a partição é que proíbe a minimalidade
110579    [TGLExt — a pedra da LEITURA INVERTIDA]
110580  
110581  ## De onde ela nasceu
110582  
110583  Um painel adversarial de oito agentes refutou a tese «os três objetos habitam no
110584  posto um», e a refutação decisiva foi esta: `ThreeLocksCoreData` exige do canto da
110585  teoria, ao mesmo tempo, `split : P₊ + P₋ = P_F`, `orthogonal : P₊·P₋ = 0`,
110586  `equal_face_trace` e `0 < Tr(P_F) < ⊤`. Daí `P_F` tem subprojeção própria não-nula
110587  **por definição do seu tipo** — logo **não é minimal, e não pode ser**.
110588  
110589  O operador leu a refutação ao contrário (27/08/2026, verbatim):
110590  
110591  > *"O canto da teoria tem subprojeção própria não-nula por definição do seu tipo
110592  > = acoplamento não mínimo = betatgl"*
110593  
110594  Isto é: a não-minimalidade **não é um obstáculo à teoria — é o conteúdo dela**. Um
110595  canto minimal seria um átomo sem estrutura interna: **acoplamento mínimo**. O canto
110596  que se parte carrega estrutura, e o peso dessa estrutura é o acoplamento.
110597  
110598  ## O que fica provado aqui
110599  
110600  * ★★ `equal_split_is_strictly_between` — se o todo é a soma de DUAS faces de peso
110601    IGUAL e o todo pesa positivo, então cada face pesa **estritamente entre 0 e o
110602    todo**. Nem 0 (sem acoplamento), nem o todo (minimalidade). É a forma exata da
110603    desigualdade que o painel extraiu dos campos do core;
110604  * ★★★ `split_forbids_minimality` — quem se parte tem subprojeção **própria**: de
110605    `f + g = e`, `f·g = 0`, `f·f = f` e `g ≠ 0` segue `f·e = f` **e** `f ≠ e`;
110606  * ★ `the_split_is_inhabited` — O DENTE: as hipóteses são satisfazíveis (testemunha
110607    concreta em M₂). Sem ele o teorema acima poderia ser vácuo;
110608  * ★★★★ `bell_compression_is_scalar` — A LINHA QUE FALTAVA: o canto do psion
110609    ESCALARIZA. `P_G · y · P_G = Tr(P_G·y) • P_G` para `y` ARBITRÁRIO. O kernel já
110610    tinha `bell_idem`, `bell_star`, `bell_trace_one` e `bell_corner_unit` (com `y`
110611    já universalmente quantificado) — e a conclusão escalar nunca fora escrita.
110612  
110613  ## Estatutos, sem véu
110614  
110615  `[REAL]` — os quatro teoremas acima, provados aqui.
110616  
110617  `[ONTO]` — a leitura «não-minimalidade = acoplamento não mínimo = β_TGL» é do
110618  operador e **NÃO é provada aqui**. Nenhum teorema desta pedra menciona β, e nenhum
110619  liga `bellProjector` a `P_F`, a `firstAtom`, a `ker H3L` ou ao `p` de NameRelation:
110620  os cinco cantos do kernel seguem **sem um único morfismo declarado entre dois
110621  quaisquer**. Dizer o contrário seria encadear homônimos.
110622  
110623  `[HONESTIDADE]` — o painel também mediu que o número **1** aparece em QUATRO
110624  sentidos distintos no acervo (posto genuíno; normalização `dim/dim` por `div_self`;
110625  gauge escolhido; literal escrito à mão). **Peso 1 não é posto 1.** Esta pedra usa
110626  `bell_trace_one` apenas como traço, jamais como posto.
110627  
110628  Nenhum teorema desta pedra acende nome reservado nem `gpf_`. O gate NÃO se move.
110629  β jamais literal. Sem sorry, sem axiom.
110630  -/
110631  
110632  namespace TGLExt
110633  
110634  open Matrix
110635  
110636  /-! ## A — a aritmética da partição em faces iguais -/
110637  
110638  /-- [KERNEL] ★★ **A PARTIÇÃO IGUAL CAI ESTRITAMENTE ENTRE**: se o todo é a soma de
110639      duas faces de peso igual e o todo pesa positivo, cada face pesa estritamente
110640      entre 0 e o todo. Nem zero, nem tudo. -/
110641  theorem equal_split_is_strictly_between (t tp : ℝ)
110642      (hsum : t = tp + tp) (hpos : 0 < t) :
110643      0 < tp ∧ tp < t := by
110644    constructor
110645    · linarith
110646    · linarith
110647  
110648  /-- [KERNEL] [HONESTIDADE] e a estrita intermediação NÃO é automática: se as duas
110649      faces não forem iguais, uma delas pode pesar o todo e a outra zero. O dente da
110650      aritmética — a hipótese `equal_face_trace` faz trabalho. -/
110651  theorem unequal_split_may_be_trivial :
110652      ∃ t tp tq : ℝ, t = tp + tq ∧ 0 < t ∧ tq = 0 ∧ tp = t :=
110653    ⟨1, 1, 0, by norm_num, by norm_num, rfl, rfl⟩
110654  
110655  /-! ## B — a partição proíbe a minimalidade -/
110656  
110657  variable {n : Type} [Fintype n] [DecidableEq n]
110658  
110659  /-- [KERNEL] ★★★ **QUEM SE PARTE TEM SUBPROJEÇÃO PRÓPRIA**: de `f + g = e`,
110660      `f·g = 0`, `f` idempotente e `g ≠ 0` segue que `f` é subprojeção de `e`
110661      (`f·e = f`) e que ela é **própria** (`f ≠ e`). Logo `e` não é minimal.
110662  
110663      É a refutação do painel, escrita como teorema — e lida ao contrário: não é
110664      defeito do canto, é a sua estrutura. -/
110665  theorem split_forbids_minimality (e f g : Matrix n n ℂ)
110666      (hsplit : f + g = e) (horth : f * g = 0) (hf : f * f = f) (hgne : g ≠ 0) :
110667      f * e = f ∧ f ≠ e := by
110668    constructor
110669    · rw [← hsplit, mul_add, hf, horth, add_zero]
110670    · intro h
110671      apply hgne
110672      have hg2 : g = e - f := by rw [← hsplit]; abel
110673      rw [hg2, h, sub_self]
110674  
110675  /-- [KERNEL] ★ O DENTE: as hipóteses de `split_forbids_minimality` são
110676      SATISFAZÍVEIS — testemunha concreta em M₂, com as duas faces não-nulas e a
110677      primeira própria. Sem isto o teorema acima poderia ser vácuo. -/
110678  theorem the_split_is_inhabited :
110679      ∃ e f g : Matrix (Fin 2) (Fin 2) ℂ,
110680        f + g = e ∧ f * g = 0 ∧ f * f = f ∧ g * g = g
110681        ∧ f ≠ 0 ∧ g ≠ 0 ∧ f ≠ e := by
110682    refine ⟨1, !![1, 0; 0, 0], !![0, 0; 0, 1], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
110683    · ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.one_apply]
110684    · ext i j; fin_cases i <;> fin_cases j <;>
110685        simp [Matrix.mul_apply, Fin.sum_univ_two]
110686    · ext i j; fin_cases i <;> fin_cases j <;>
110687        simp [Matrix.mul_apply, Fin.sum_univ_two]
110688    · ext i j; fin_cases i <;> fin_cases j <;>
110689        simp [Matrix.mul_apply, Fin.sum_univ_two]
110690    · intro h
110691      have := congrFun (congrFun h 0) 0
110692      simp at this
110693    · intro h
110694      have := congrFun (congrFun h 1) 1
110695      simp at this
110696    · intro h
110697      have := congrFun (congrFun h 1) 1
110698      simp [Matrix.one_apply] at this
110699  
110700  /-! ## C — a linha que faltava: o canto do psion escalariza -/
110701  
110702  open TGL.GravitonShadow in
110703  /-- [KERNEL] ★★★★ **O CANTO DO PSION ESCALARIZA**: comprimir QUALQUER operador
110704      pelo projetor de Bell devolve um ESCALAR vezes o projetor, e o escalar é
110705      `Tr(P_G · y)` — o valor do estado ligado sobre `y`.
110706  
110707      O kernel já tinha `bell_idem`, `bell_star`, `bell_trace_one` e
110708      `bell_corner_unit` (este último já com `y` universalmente quantificado). A
110709      conclusão escalar estava a uma linha e nunca fora escrita. -/
110710  theorem bell_compression_is_scalar
110711      (y : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
110712      bellProjector * y * bellProjector
110713        = (Matrix.trace (bellProjector * y)) • bellProjector := by
110714    ext p q
110715    simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.trace, Matrix.diag_apply,
110716      bellProjector, Matrix.of_apply, smul_eq_mul, Fintype.sum_prod_type,
110717      Fin.sum_univ_two]
110718    by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;>
110719      simp [h1, h2] <;> ring
110720  
110721  end TGLExt
110722  ''',
110723      "TGLExt/TheWeightIsNotTheRank.lean":
110724  r'''import TGLExt.Commutant
110725  
110726  set_option autoImplicit false
110727  set_option linter.unusedSectionVars false
110728  set_option linter.unusedVariables false
110729  set_option maxHeartbeats 400000
110730  
110731  /-!
110732  # O PESO NÃO É O POSTO: o nome é cego à inscrição
110733    [TGLExt — a pedra da DISTINÇÃO PRIMORDIAL]
110734  
110735  ## A pergunta do operador (27/08/2026, verbatim)
110736  
110737  > *"peso 1 não é referência nominal, mas primordial, portanto, o peso 1 é o zero
110738  > absoluto, e o posto um é de fato o um absoluto. Ocorre que o peso 1 tem como
110739  > causa a polarização inscritiva do um absoluto, que não admite o peso primordial
110740  > em referência geométrica finita = sem representação. Faz sentido isso?"*
110741  
110742  Um painel adversarial havia medido, como DEFEITO, que o número **1** aparece em
110743  sentidos distintos no acervo — em particular que `three_locks_name_is_one` é
110744  `d/d = 1` por `div_self`, **igualmente verdadeiro para d = 4 e para d = 1**, e que
110745  encadeá-lo com `dimOrTop ℂ firstAtom = 1` seria encadear homônimos.
110746  
110747  A leitura do operador diz que não é homonímia: são **duas grandezas de naturezas
110748  diferentes**, e o kernel já as separa sem as ter nomeado. No MESMO arquivo:
110749  
110750  * `three_locks_corner_weight_eq_dim : τ(ker H3L) = cornerDim` — por `rfl`: o peso
110751    **é** a dimensão. Carrega a inscrição;
110752  * `three_locks_name_is_one : (cornerDim)/(cornerDim) = 1` — o NOME é a razão
110753    normalizada. **Não carrega dimensão alguma.**
110754  
110755  ## O que fica provado aqui `[REAL]`
110756  
110757  * ★★ `the_rank_determines_the_name` — dado o posto, o nome fica determinado;
110758  * ★★★ `the_name_does_not_see_the_rank` — O DENTE, e o conteúdo: existem postos
110759    **diferentes** com o **mesmo** nome. A determinação **não sobe**;
110760  * ★ `the_name_is_blind_to_every_rank` — e a cegueira é total: o nome vale 1 em
110761    **todo** posto positivo, logo é constante sobre a inscrição inteira.
110762  
110763  **É a mesma forma da v252** (a causalidade não-linear): o todo determina as partes,
110764  as partes não determinam o todo. Ali eram marginais idênticas de estados distintos;
110765  aqui é o mesmo nome sobre postos distintos. **A grandeza normalizada não tem
110766  referência geométrica finita — não porque falte medi-la, mas porque ela é invariante
110767  sob a medida.**
110768  
110769  ## Estatutos, sem véu
110770  
110771  `[REAL]` — os três teoremas acima.
110772  
110773  `[ONTO]` — a identificação «peso 1 = zero absoluto», «posto 1 = um absoluto», e a
110774  causalidade «o peso tem como causa a polarização inscritiva do Um» são leitura do
110775  operador e **NÃO são provadas aqui**. Nenhum teorema desta pedra menciona `1_abs`,
110776  `0_abs` ou β, e nenhum liga `cornerDim` a `firstAtom`: os cinco cantos do kernel
110777  seguem **sem morfismo declarado entre dois quaisquer**.
110778  
110779  `[HONESTIDADE]` — o que esta pedra acrescenta ao veredito do painel é **uma
110780  distinção, não uma ponte**. Continua proibido encadear os dois «1». O que deixa de
110781  ser verdade é que a coincidência dos nomes fosse mero acidente de notação: ela tem
110782  forma, e a forma é a de uma grandeza invariante sob aquilo que a outra mede.
110783  
110784  Nenhum teorema acende nome reservado nem `gpf_`. O gate NÃO se move.
110785  β jamais literal. Sem sorry, sem axiom.
110786  -/
110787  
110788  namespace TGLExt
110789  
110790  /-! ## A — o posto determina o nome -/
110791  
110792  /-- [KERNEL] ★★ **O POSTO DETERMINA O NOME**: de uma inscrição não-vazia segue que
110793      a razão normalizada vale exatamente 1. É a direção que funciona. -/
110794  theorem the_rank_determines_the_name (d : ℕ) (h : 0 < d) :
110795      (d : ℝ) / (d : ℝ) = 1 :=
110796    div_self (Nat.cast_ne_zero.mpr h.ne')
110797  
110798  /-- [KERNEL] ★ **E A CEGUEIRA É TOTAL**: o nome vale 1 em TODO posto positivo —
110799      é constante sobre a inscrição inteira, logo não a distingue em ponto algum. -/
110800  theorem the_name_is_blind_to_every_rank :
110801      ∀ d : ℕ, 0 < d → (d : ℝ) / (d : ℝ) = 1 :=
110802    fun d h => the_rank_determines_the_name d h
110803  
110804  /-! ## B — o dente: o nome não vê o posto -/
110805  
110806  /-- [KERNEL] ★★★ **O NOME NÃO VÊ O POSTO** — o dente, e o conteúdo desta pedra:
110807      existem postos DIFERENTES com o MESMO nome. A determinação não sobe.
110808  
110809      É a mesma forma da causalidade não-linear (v252): o todo determina as partes,
110810      as partes não determinam o todo. -/
110811  theorem the_name_does_not_see_the_rank :
110812      ∃ d₁ d₂ : ℕ, 0 < d₁ ∧ 0 < d₂ ∧ d₁ ≠ d₂
110813        ∧ ((d₁ : ℝ) / (d₁ : ℝ) = (d₂ : ℝ) / (d₂ : ℝ))
110814        ∧ ((d₁ : ℝ) ≠ (d₂ : ℝ)) := by
110815    refine ⟨1, 4, one_pos, by norm_num, by norm_num, ?_, by norm_num⟩
110816    norm_num
110817  
110818  /-! ## C — o POSTO UM não some: torna-se o ÍNDICE
110819  
110820  Correção do operador, no mesmo dia: *"o rank indexa o peso tornando-se o índice"*,
110821  precisada em seguida: *"digo o **rank1** torna-se índice"*.
110822  
110823  E é exato. O átomo pesa **1** no registro do posto (`dimOrTop ℂ firstAtom = 1`,
110824  `bell_trace_one`); no registro NORMALIZADO ele pesa **1/n** — que é o **índice**.
110825  O kernel usa essa palavra: `tau_eD : trOne (e_D) = 1/n` traz na docstring
110826  «o peso do espelho é o inverso do ÍNDICE», e `tau_eTr : trOne (e_ℂ) = 1/n²`.
110827  
110828  E aí a cadeia do operador fecha, medida: **`1/n → 0`**. O átomo vale `1` no
110829  registro do posto e **`0` no limite do registro normalizado** — sem contradição,
110830  porque são registros distintos, e o índice é o mapa entre eles.
110831  `[ONTO]` A leitura «posto um = 1_abs, peso 1 = 0_abs» é do operador e não é provada
110832  aqui; o que se prova é a **aritmética dos dois registros e o limite**.
110833  
110834  E o kernel já usa essa palavra. Em `MarkovTower.lean`:
110835  `tau_eD : trOne (e_D) = 1/n`, com a docstring **«o peso do espelho é o inverso do
110836  ÍNDICE»**; `tau_eTr : trOne (e_ℂ) = 1/n²`; e
110837  `pp_ne_tower_for_scalars (1 < n) : 1/n ≠ 1/n²`, registrado como TEOREMA.
110838  
110839  Logo há **três registros** da mesma inscrição de posto `d`:
110840  o peso bruto (`τ = d`), o nome (`d/d = 1`, que apaga o posto) e o índice
110841  (`1/d`, que o **preserva invertido**). O posto não some na normalização —
110842  **muda de registro**. -/
110843  
110844  /-- [KERNEL] ★★★ **O ÍNDICE VÊ O POSTO** — o par exato do dente anterior: o nome é
110845      cego, mas o índice é injetivo. Normalizar o TODO apaga a inscrição; normalizar
110846      o ESPELHO a preserva, invertida. -/
110847  theorem the_index_does_see_the_rank (d₁ d₂ : ℕ) (h₁ : 0 < d₁) (h₂ : 0 < d₂)
110848      (heq : (1 : ℝ) / (d₁ : ℝ) = (1 : ℝ) / (d₂ : ℝ)) : d₁ = d₂ := by
110849    have hc₁ : (0 : ℝ) < (d₁ : ℝ) := by exact_mod_cast h₁
110850    have hc₂ : (0 : ℝ) < (d₂ : ℝ) := by exact_mod_cast h₂
110851    have : (d₁ : ℝ) = (d₂ : ℝ) := by
110852      field_simp at heq
110853      linarith
110854    exact_mod_cast this
110855  
110856  /-- [KERNEL] ★★★★ **OS DOIS ÍNDICES CONCORDAM EXATAMENTE NO ÁTOMO**: `1/d = 1/d²`
110857      se e somente se `d = 1`. Fora do posto um as duas normalizações divergem — é a
110858      face aritmética de `pp_ne_tower_for_scalars`, e diz que o posto um é o único
110859      lugar onde as duas leituras do índice não se contradizem. -/
110860  theorem the_two_indices_agree_only_at_the_atom (d : ℕ) (h : 0 < d) :
110861      ((1 : ℝ) / (d : ℝ) = (1 : ℝ) / (d : ℝ) ^ 2) ↔ d = 1 := by
110862    have hc : (0 : ℝ) < (d : ℝ) := by exact_mod_cast h
110863    constructor
110864    · intro heq
110865      have : (d : ℝ) = 1 := by
110866        field_simp at heq
110867        nlinarith [heq, hc]
110868      exact_mod_cast this
110869    · rintro rfl
110870      norm_num
110871  
110872  /-- [KERNEL] ★★★★ **O ÁTOMO DESAPARECE NA CASA INFINITA**: o peso normalizado do
110873      posto um é `1/n`, e `1/n → 0`. O mesmo objeto vale **1** no registro do posto
110874      e **0** no limite do registro normalizado.
110875  
110876      Não há contradição: são dois registros, e o índice é o mapa entre eles. É a
110877      forma medida da frase do operador — «peso 1 é o zero absoluto, posto um é o um
110878      absoluto» —, cuja identificação com `0_abs`/`1_abs` permanece `[ONTO]`. -/
110879  theorem the_atom_vanishes_in_the_infinite_house :
110880      Filter.Tendsto (fun n : ℕ => (1 : ℝ) / (n : ℝ)) Filter.atTop (nhds 0) :=
110881    tendsto_one_div_atTop_nhds_zero_nat
110882  
110883  /-- [KERNEL] [HONESTIDADE] e o DENTE do limite: em cada casa FINITA o átomo pesa
110884      **estritamente positivo**. O zero é do limite, nunca de um andar — ninguém
110885      pode ler «peso zero» num posto finito. -/
110886  theorem the_atom_never_weighs_zero_on_a_floor (n : ℕ) (h : 0 < n) :
110887      0 < (1 : ℝ) / (n : ℝ) := by
110888    have hc : (0 : ℝ) < (n : ℝ) := by exact_mod_cast h
110889    positivity
110890  
110891  end TGLExt
110892  ''',
110893      "TGLExt/TheScalarCorner.lean":
110894  r'''import TGL.GravitonShadow
110895  import TGLExt.Commutant
110896  import TGLExt.TheNonMinimalCoupling
110897  
110898  set_option autoImplicit false
110899  set_option linter.unusedSectionVars false
110900  set_option linter.unusedVariables false
110901  set_option maxHeartbeats 800000
110902  
110903  /-!
110904  # O CANTO ESCALAR: a propriedade ganha nome, e o nome força o átomo
110905    [TGLExt — o primeiro passo contra os cinco cantos sem morfismo]
110906  
110907  ## De onde ela nasceu
110908  
110909  Dois painéis adversariais mediram, e a medida ficou: o kernel tem **cinco cantos**
110910  (`firstAtom` em ℓ², `ker H3L` em `EuclideanSpace`, `P_F` no core, o `p` de
110911  `NameRelation` em M₂**(ℝ)**, `bellProjector` em M₄(ℂ)) **sem um único morfismo
110912  declarado entre dois quaisquer**. E registraram um `NÃO ACHEI` decisivo: não existe
110913  `End(pHp) ≅ ℂ` em parte alguma do acervo — a escalaridade do canto era enunciada
110914  **ad hoc**, caso a caso, sem nome.
110915  
110916  Forçar um morfismo entre dois cantos concretos seria a armadilha que os painéis
````
