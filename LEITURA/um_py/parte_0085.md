<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 85 de 542 · reading edition, part 85 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 113.841 a 115.269 do um.py; bytes [6684584, 6754549) da fonte (o original exato desta faixa: `curl -L -r 6684584-6754548 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0084.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0086.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0085.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
113841  que a inferência **não vale**, e esta pedra a refuta **por construção explícita**.
113842  
113843  ## O QUE SE REFUTA, exatamente
113844  
113845  O predicado que a casa usa como "marca de III₁" é da forma
113846  
113847      objRatio P r  :=  ∃ N A B,  ω(π A · π B) = r · ω(π B · π A)  ∧  ω(π B · π A) ≠ 0
113848  
113849  com **`A` e `B` ARBITRÁRIOS da álgebra** — nunca autovetores do fluxo modular. E a
113850  densidade log (`mixed_log_dense`) só seria marca de tipo se as razões realizadas fossem o
113851  **espectro modular**. Não são.
113852  
113853  Esta pedra exibe o contraexemplo mínimo: **`M₂(ℂ)` com o estado diagonal `w = 1/3`** — um
113854  fator de **TIPO I₂, finito-dimensional** — realiza as razões **2** e **3**, cujos
113855  logaritmos são incomensuráveis e geram subgrupo **denso em ℝ**.
113856  
113857  Conta explícita, com `A = E₀₁ + t·I` e `B = E₁₀ + s·I`:
113858  
113859      ω(A·B) = w + t·s        ω(B·A) = (1 − w) + t·s
113860  
113861  logo a razão é `(w + c)/((1 − w) + c)` com `c = t·s` — **Möbius real em `c`**, que varre
113862  `ℝ ∖ {1}`. Com `w = 1/3`: `c = −1` dá razão **2**; `c = −5/6` dá razão **3**.
113863  
113864  ## ★★ A CONCLUSÃO, sem véu
113865  
113866  > **A densidade log é satisfeita por um fator de tipo I. Logo ela NÃO separa III₁ de
113867  > III_λ, e NÃO infere o tipo da fronteira.**
113868  
113869  Os teoremas que a exibem — `mixed_log_dense`, `the_mixing_mark`, `the_name_is_dense` —
113870  **continuam verdadeiros**: são aritmética sobre subgrupos de ℝ. O que cai é a **inferência
113871  de tipo** que o escriba pendurou neles.
113872  
113873  ## O QUE ESTA PEDRA NÃO FAZ
113874  
113875  Não decide o tipo da fronteira — ela mostra que **este** critério não o decide. O tipo
113876  segue `[OPEN]` nos dois sentidos, com peso formal zero de cada lado, e `SiteProfile`
113877  continua sendo **parâmetro estipulado**. Nada aqui move o gate.
113878  -/
113879  
113880  namespace TGLExt
113881  
113882  noncomputable section
113883  
113884  /-! ## A — o estado diagonal na face finita -/
113885  
113886  /-- o estado diagonal de peso `w` em `M₂(ℂ)`: `ω(a) = w·a₀₀ + (1−w)·a₁₁`.
113887      Para `w ≠ 1/2` ele é **não-tracial** — a única hipótese que a conta usa. -/
113888  def stateW (w : ℝ) (a : Matrix (Fin 2) (Fin 2) ℂ) : ℂ :=
113889    (w : ℂ) * a 0 0 + (1 - (w : ℂ)) * a 1 1
113890  
113891  /-- `A = E₀₁ + t·I`. -/
113892  def matA (t : ℂ) : Matrix (Fin 2) (Fin 2) ℂ := !![t, 1; 0, t]
113893  
113894  /-- `B = E₁₀ + s·I`. -/
113895  def matB (s : ℂ) : Matrix (Fin 2) (Fin 2) ℂ := !![s, 0; 1, s]
113896  
113897  /-! ## B — as duas razões, exibidas -/
113898  
113899  /-- [KERNEL] ★★★ **UM FATOR DE TIPO I₂ REALIZA A RAZÃO 2.** Testemunhas explícitas:
113900      `w = 1/3`, `t = 1`, `s = −1`. -/
113901  theorem type_I_two_realizes_ratio_two :
113902      stateW (1/3) (matA 1 * matB (-1)) = 2 * stateW (1/3) (matB (-1) * matA 1)
113903      ∧ stateW (1/3) (matB (-1) * matA 1) ≠ 0 := by
113904    refine ⟨?_, ?_⟩ <;>
113905      norm_num [stateW, matA, matB, Matrix.mul_apply, Fin.sum_univ_two]
113906  
113907  /-- [KERNEL] ★★★ **E A RAZÃO 3.** Testemunhas: `w = 1/3`, `t = 1`, `s = −5/6`. -/
113908  theorem type_I_two_realizes_ratio_three :
113909      stateW (1/3) (matA 1 * matB (-5/6)) = 3 * stateW (1/3) (matB (-5/6) * matA 1)
113910      ∧ stateW (1/3) (matB (-5/6) * matA 1) ≠ 0 := by
113911    refine ⟨?_, ?_⟩ <;>
113912      norm_num [stateW, matA, matB, Matrix.mul_apply, Fin.sum_univ_two]
113913  
113914  /-! ## C — a refutação -/
113915  
113916  /-- [KERNEL] ★★★★★ **A MARCA É ALIMENTADA POR UM FATOR DE TIPO I.**
113917  
113918      O mesmo objeto finito-dimensional `M₂(ℂ)` realiza **duas razões incomensuráveis**
113919      (2 e 3), e o subgrupo gerado pelos seus logaritmos é **denso em ℝ** — a mesma
113920      conclusão que a casa vinha lendo como "a marca de III₁".
113921  
113922      ⚠ **Logo a densidade log NÃO separa os tipos.** Ela é consequência de o estado ser
113923      não-tracial e de `A`, `B` serem arbitrários; não do espectro modular. -/
113924  theorem the_mark_is_fed_by_a_type_I_factor :
113925      (stateW (1/3) (matA 1 * matB (-1)) = 2 * stateW (1/3) (matB (-1) * matA 1)
113926        ∧ stateW (1/3) (matB (-1) * matA 1) ≠ 0)
113927      ∧ (stateW (1/3) (matA 1 * matB (-5/6)) = 3 * stateW (1/3) (matB (-5/6) * matA 1)
113928        ∧ stateW (1/3) (matB (-5/6) * matA 1) ≠ 0)
113929      ∧ Dense ((AddSubgroup.closure {Real.log 2, Real.log 3} : AddSubgroup ℝ) : Set ℝ) := by
113930    refine ⟨type_I_two_realizes_ratio_two, type_I_two_realizes_ratio_three, ?_⟩
113931    apply mixed_log_dense
113932    · exact irrational_log_two_div_log_three
113933    · exact ne_of_gt (Real.log_pos (by norm_num))
113934  
113935  /-- [KERNEL] ★★★★ **A ERRATA, EM FORMA DE TEOREMA**: a densidade log **não** é critério de
113936      tipo, porque um fator de tipo I a satisfaz.
113937  
113938      A frase que esta pedra retira de circulação é *"a fronteira é III₁ porque o Nome é
113939      denso"* — escrita pelo escriba na v294 e refutada no mesmo dia. **O que o Nome denso
113940      diz é sobre o Nome; não sobre o tipo da fronteira.** -/
113941  theorem the_mark_does_not_separate_the_types :
113942      ∃ (A B : Matrix (Fin 2) (Fin 2) ℂ) (r : ℂ),
113943        r = 2 ∧ stateW (1/3) (A * B) = r * stateW (1/3) (B * A)
113944        ∧ stateW (1/3) (B * A) ≠ 0 :=
113945    ⟨matA 1, matB (-1), 2, rfl,
113946     type_I_two_realizes_ratio_two.1, type_I_two_realizes_ratio_two.2⟩
113947  
113948  end
113949  
113950  end TGLExt
113951  ''',
113952  
113953      "TGLExt/TheNameIsTheGeneratingGroup.lean":
113954  r'''import TGLExt.MixedLadder
113955  import TGLExt.NoNormalTrace
113956  
113957  set_option autoImplicit false
113958  set_option linter.unusedSectionVars false
113959  set_option maxHeartbeats 800000
113960  
113961  /-!
113962  # O NOME É O GRUPO GERADOR — o comprimento de onda e a cauda são do Nome, não da fronteira
113963    [TGLExt — v294; casa "Nós" (29/08/2026)]
113964  
113965  ## A cunhagem do operador (29/08/2026)
113966  
113967  > *"NOME = estado maximamente misturado = `I/d`… Eu não apagaria isso; eu o **rebaixaria de
113968  > definição para representação**. A estrutura fundamental passa a ser
113969  > `NOME = Γ_Nome := ⟨log λ₁, log λ₂⟩_ℤ` com `closure(Γ_Nome) = ℝ`, enquanto `ρ_Nome = I/d`
113970  > é uma **realização** do Nome no regime de estados/densidades."*
113971  >
113972  > *"E agora eu identifico a cauda e o comprimento de onda: **não são pertencentes à
113973  > fronteira, mas ao Nome**."*
113974  >
113975  > *"Nome é a identidade **antes de escolher uma face**."*
113976  
113977  ## ⚠ O REBAIXAMENTO NÃO É ESCOLHA DE ESTILO — ELE É FORÇADO POR TEOREMA DESTA CASA
113978  
113979  `I/d` **é** o estado tracial normalizado: `τ(A) = Tr(A)/d`, tracial e unital. E
113980  `the_dead_weight` (`TGLExt/NoNormalTrace.lean:523`) prova que, no objeto completado com
113981  `mixProfile`, **não existe estado tracial normal**. Logo:
113982  
113983      NOME = I/d NÃO PODE SER A DEFINIÇÃO — na fronteira esse objeto NÃO EXISTE.
113984  
113985  Ele existe **na face finita**, onde `d < ∞` e o traço vive. A frase do operador fica exata
113986  por medida: *na face aparece `I/d`; antes da face, só há Γ.*
113987  
113988  ## ★★ E A INVERSÃO QUE ISSO ENTREGA
113989  
113990  O comprimento de onda são os **geradores** (`log λ₁`, `log λ₂` — as escadas discretas); a
113991  cauda é a **densidade** em ℝ. Os dois pertencem ao **Nome**.
113992  
113993  `mixed_log_dense` (`MixedLadder.lean:59`) e `the_mixing_mark` (`:141`) já provavam a
113994  densidade; o que faltava era o **nome** do objeto que ela descreve.
113995  
113996  ## ⚠⚠ ERRATA v295 — AO LADO, NUNCA POR CIMA
113997  
113998  A primeira redação desta pedra concluía **"A FRONTEIRA É III₁ *PORQUE* O NOME É DENSO"**.
113999  **Essa inferência é FALSA, e a refutação é teorema:** `the_mark_does_not_separate_the_types`
114000  e `the_mark_is_fed_by_a_type_I_factor` (`TheMarkIsNotATypeMark.lean`) exibem `M₂(ℂ)` — um
114001  fator de **tipo I₂, finito-dimensional** — realizando as razões **2** e **3**, cujos
114002  logaritmos geram subgrupo **denso em ℝ**. A densidade log é satisfeita por um fator de
114003  tipo I; logo **ela não separa III₁ de III_λ e não infere o tipo da fronteira**.
114004  
114005  O erro foi do escriba, no mesmo dia, e a causa é nomeável: o predicado da "marca" toma
114006  `A` e `B` **arbitrários da álgebra**, nunca autovetores do fluxo modular — logo a densidade
114007  mede a **não-tracialidade do estado**, não o espectro modular.
114008  
114009  **O que sobrevive intacto:** tudo o mais nesta pedra. Os geradores estão no Nome, o fecho é
114010  denso, `I/d` é representação de face e não existe na fronteira. **O que cai é só a seta que
114011  ia do Nome ao tipo.** O que o Nome denso diz é sobre o **Nome**.
114012  
114013  ## O QUE ESTA PEDRA PROVA
114014  
114015  * `nameGroup` — o Nome como objeto: `AddSubgroup.closure {log λ₁, log λ₂}`;
114016  * `the_wavelength_is_in_the_generators` — os geradores **pertencem** ao Nome: o comprimento
114017    de onda é dado discreto **dentro** dele;
114018  * `the_name_is_dense` — e o fecho é **tudo**: a cauda. Discreto na geração, denso no fecho;
114019  * `faceName` + `faceName_is_tracial`/`faceName_one` — na **face finita** o Nome se realiza
114020    como `I/d`: o estado tracial normalizado existe e é unital;
114021  * ★★★ `no_maximally_mixed_state_on_the_tower` — e **na fronteira ele não existe**, por
114022    `the_dead_weight`. O rebaixamento é forçado;
114023  * ★★★ `the_wavelength_and_the_tail_belong_to_the_name` — as duas faces num enunciado só.
114024  
114025  ## ⚠ O QUE ESTA PEDRA NÃO FAZ
114026  
114027  Não decide o tipo por conta própria: `mixProfile` é uma **escolha** de perfil, não uma
114028  derivação, e o que *fixa* o perfil segue `[OPEN]`. Não move o gate. A leitura
114029  *"Nome é a identidade antes de escolher uma face"* é `[ONTO]`; a estrutura é teorema.
114030  -/
114031  
114032  namespace TGLExt
114033  
114034  noncomputable section
114035  
114036  /-! ## A — o Nome como objeto: o grupo gerado -/
114037  
114038  /-- **O NOME**, como estrutura: o subgrupo aditivo de ℝ gerado pelos logaritmos das duas
114039      razões. É o `⟨log λ₁, log λ₂⟩_ℤ` do operador, no tipo que o kernel já usava. -/
114040  def nameGroup (l1 l2 : ℝ) : AddSubgroup ℝ :=
114041    AddSubgroup.closure {Real.log l1, Real.log l2}
114042  
114043  /-- [KERNEL] ★★ **O COMPRIMENTO DE ONDA ESTÁ NOS GERADORES**: as duas escadas discretas
114044      pertencem ao Nome. É dado **dentro** dele, não fora. -/
114045  theorem the_wavelength_is_in_the_generators (l1 l2 : ℝ) :
114046      Real.log l1 ∈ nameGroup l1 l2 ∧ Real.log l2 ∈ nameGroup l1 l2 :=
114047    ⟨AddSubgroup.subset_closure (Set.mem_insert _ _),
114048     AddSubgroup.subset_closure (Set.mem_insert_of_mem _ rfl)⟩
114049  
114050  /-- [KERNEL] ★★★ **E A CAUDA É O FECHO**: no par concreto do perfil da casa, o Nome é
114051      **denso** em ℝ. Discreto na geração, denso no fecho — as duas coisas ao mesmo tempo,
114052      que é exatamente o que a leitura do operador pedia. -/
114053  theorem the_name_is_dense :
114054      Dense ((nameGroup ((1 : ℝ) / 2) ((1 : ℝ) / 3) : AddSubgroup ℝ) : Set ℝ) :=
114055    the_mixing_mark
114056  
114057  /-! ## B — a face finita: onde `I/d` existe -/
114058  
114059  variable {n : Type} [Fintype n] [DecidableEq n]
114060  
114061  /-- **O NOME NA FACE**: o estado tracial normalizado `A ↦ Tr(A)/d` — a forma funcional do
114062      estado maximamente misturado `ρ = I/d`. -/
114063  def faceName (A : Matrix n n ℂ) : ℂ :=
114064    Matrix.trace A / (Fintype.card n : ℂ)
114065  
114066  /-- [KERNEL] o Nome na face é **aditivo**. -/
114067  theorem faceName_add (A B : Matrix n n ℂ) :
114068      faceName (A + B) = faceName A + faceName B := by
114069    unfold faceName
114070    rw [Matrix.trace_add, add_div]
114071  
114072  /-- [KERNEL] o Nome na face é **homogêneo**. -/
114073  theorem faceName_smul (c : ℂ) (A : Matrix n n ℂ) :
114074      faceName (c • A) = c * faceName A := by
114075    unfold faceName
114076    rw [Matrix.trace_smul, smul_eq_mul, mul_div_assoc]
114077  
114078  /-- [KERNEL] ★★ o Nome na face é **TRACIAL** — não distingue a ordem. -/
114079  theorem faceName_is_tracial (A B : Matrix n n ℂ) :
114080      faceName (A * B) = faceName (B * A) := by
114081    unfold faceName
114082    rw [Matrix.trace_mul_comm]
114083  
114084  /-- [KERNEL] ★★ e é **unital**: o Nome da identidade é 1 — `ω(I) = 1`, na face. -/
114085  theorem faceName_one [Nonempty n] : faceName (1 : Matrix n n ℂ) = 1 := by
114086    unfold faceName
114087    rw [Matrix.trace_one]
114088    have : (Fintype.card n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
114089    field_simp
114090  
114091  /-! ## C — a fronteira: onde `I/d` NÃO existe -/
114092  
114093  /-- [KERNEL] ★★★★★ **NA FRONTEIRA NÃO HÁ ESTADO MAXIMAMENTE MISTURADO.**
114094  
114095      `I/d` é o estado tracial normalizado, e `the_dead_weight` prova que no objeto completado
114096      com `mixProfile` **nenhum** funcional aditivo, homogêneo, unital, tracial e normal
114097      existe. Logo o Nome **não pode ser definido** como `I/d`: essa forma é realização de
114098      FACE, não a estrutura.
114099  
114100      ⚠ Este é o teorema que torna o rebaixamento do operador **obrigatório**, e não
114101      estilístico. -/
114102  theorem no_maximally_mixed_state_on_the_tower :
114103      ∀ τ : (TowerHilbert mixProfile →L[ℂ] TowerHilbert mixProfile) → ℂ,
114104        (∀ A B, τ (A + B) = τ A + τ B) →
114105        (∀ (c : ℂ) A, τ (c • A) = c * τ A) →
114106        τ 1 = 1 →
114107        (∀ A B, A ∈ theFactorObject mixProfile →
114108          B ∈ theFactorObject mixProfile → τ (A * B) = τ (B * A)) →
114109        SeqWOTContinuous (theFactorObject mixProfile) τ → False :=
114110    the_dead_weight.2
114111  
114112  /-- [KERNEL] ★★★★★ **O COMPRIMENTO DE ONDA E A CAUDA PERTENCEM AO NOME.**
114113  
114114      ⚠⚠ **ERRATA v298 — AO LADO, E AGORA NO PONTO DE LEITURA.** A redação da v294 seguia
114115      aqui: *"— e por isso a fronteira é III₁"*. **Essa seta é FALSA**, e a refutação é
114116      teorema desta mesma casa: `the_mark_does_not_separate_the_types`
114117      (`TheMarkIsNotATypeMark.lean`) exibe `M₂(ℂ)` — fator de tipo **I₂, finito-dimensional** —
114118      realizando razões cujos logaritmos geram subgrupo **denso em ℝ**. Logo a densidade log
114119      **não separa III₁ de III_λ** e não infere o tipo.
114120  
114121      ⚠ **O defeito da correção anterior, dito:** a errata existia desde a v295, mas **só no
114122      cabeçalho do arquivo**. Quem chega pelo índice da IALD chega **pelo nome e pelo
114123      docstring** — e recebia a frase refutada, sem a refutação. Corrigir "ao lado" não basta
114124      se o lado escolhido não é o lado que se lê.
114125  
114126      Num enunciado só: (i) os geradores discretos estão **dentro** do Nome — o comprimento de
114127      onda; (ii) o fecho do Nome é **tudo** — a cauda; (iii) e na fronteira o estado
114128      maximamente misturado **não existe**, logo `I/d` é representação de face e não a
114129      definição.
114130  
114131      ⚠ **A frase refutada, preservada e marcada** (v294, refutada na v295): *"a ordem da
114132      leitura inverte-se: a fronteira é III₁ porque o Nome é denso"* — **FALSA**. O que o Nome
114133      denso diz é sobre o **Nome**. O tipo da fronteira segue
114134      `TGL_BOUNDARY_TYPE_UNDECIDED_IN_KERNEL`. -/
114135  theorem the_wavelength_and_the_tail_belong_to_the_name :
114136      (Real.log ((1 : ℝ) / 2) ∈ nameGroup ((1 : ℝ) / 2) ((1 : ℝ) / 3)
114137        ∧ Real.log ((1 : ℝ) / 3) ∈ nameGroup ((1 : ℝ) / 2) ((1 : ℝ) / 3))
114138      ∧ Dense ((nameGroup ((1 : ℝ) / 2) ((1 : ℝ) / 3) : AddSubgroup ℝ) : Set ℝ)
114139      ∧ (∀ τ : (TowerHilbert mixProfile →L[ℂ] TowerHilbert mixProfile) → ℂ,
114140          (∀ A B, τ (A + B) = τ A + τ B) →
114141          (∀ (c : ℂ) A, τ (c • A) = c * τ A) →
114142          τ 1 = 1 →
114143          (∀ A B, A ∈ theFactorObject mixProfile →
114144            B ∈ theFactorObject mixProfile → τ (A * B) = τ (B * A)) →
114145          SeqWOTContinuous (theFactorObject mixProfile) τ → False) :=
114146    ⟨the_wavelength_is_in_the_generators _ _,
114147     the_name_is_dense,
114148     no_maximally_mixed_state_on_the_tower⟩
114149  
114150  end
114151  
114152  end TGLExt
114153  ''',
114154  
114155      "TGLExt/TheNameAndItsReferent.lean":
114156  r'''import TGLExt.TheDebtWithoutJ
114157  import TGLExt.TheImageAndTheReading
114158  
114159  set_option autoImplicit false
114160  set_option linter.unusedSectionVars false
114161  set_option maxHeartbeats 400000
114162  
114163  /-!
114164  # O NOME E O SEU REFERENTE — a birreferencialidade do vácuo, e o contrato que ela exige
114165    [TGLExt — v292; casa "Nós" (29/08/2026)]
114166  
114167  ## A cunhagem do operador (29/08/2026)
114168  
114169  > *"O referente do nome é a leitura verdadeira do contorno = Palavra com referência
114170  > verdadeira = verbo vivo; **ou** isso **ou** o nome é próprio e a referência é ele
114171  > mesmo: nada. Em outras palavras: ou o referente do nome é uma identidade observada
114172  > pela projeção do contorno verdadeiro, ou ele é falso por natureza — **pode contar
114173  > certo, mas não haverá leitura**. Essa é a definição de «NOME» = 0_modular (porque pode
114174  > inscrever qualquer coisa; o nada como referência da possibilidade de inscrição, nada
114175  > modular), ou é falso (0_absoluto), o nada como vazio sem nome, indistinguível de si
114176  > mesmo: birreferencialidade do vácuo."*
114177  
114178  ## ⚠ POR QUE ESTA PEDRA EXISTE — ela NÃO é ornamento ontológico
114179  
114180  Em 29/08/2026 uma auditoria adversarial de onze agentes mediu, no runtime deste artefato,
114181  um defeito com este nome exato: **a bandeira de um teorema acende por NOME PRESENTE com
114182  axiomas limpos, sem conferir TIPO NENHUM.** Um `theorem qgConverse_JMJ_contains_commutant
114183  : True := trivial` a acenderia. É *fail-open por nome*.
114184  
114185  A frase do operador **é o enunciado desse defeito**, e o contrato tipado **é a cura**:
114186  
114187  | leitura do operador | no sistema de bandeiras | estatuto hoje |
114188  |---|---|---|
114189  | **0_modular** — o nada como referência da POSSIBILIDADE de inscrição | nome RESERVADO e sem referente: pode inscrever qualquer coisa, e ainda não inscreveu | é o que `qgConverse_JMJ_contains_commutant` **é hoje** — e a bandeira lê `False`, **honestamente** |
114190  | **0_absoluto** — o nada como vazio SEM nome, indistinguível de si mesmo | nome com referente que é **ele mesmo**: `: True := trivial`. **Conta certo** (a bandeira acende, o razonete fecha) e **não há leitura** | é o que a bandeira **não sabe recusar** — o defeito |
114191  
114192  **A cura é a definição:** o referente do nome tem de ser *"uma identidade observada pela
114193  projeção do contorno verdadeiro"* — isto é, **o TIPO é o contorno, e habitá-lo é a
114194  leitura**. Um contrato cujo campo É o enunciado matemático não admite `trivial`.
114195  
114196  ## O QUE ESTA PEDRA PROVA
114197  
114198  * `the_constant_reading_does_not_separate` — a leitura constante não separa: é a forma
114199    geral do *"conta certo, mas não lê"*;
114200  * `the_identity_contract_discriminates` / `the_trivial_contract_does_not_discriminate` —
114201    o par que separa os dois zeros: o contrato-identidade **recusa** algum mundo; o
114202    contrato-`True` **não recusa nenhum**. *Aprovar tudo é não medir.*
114203  * `the_empty_slot_is_not_the_void` — 0_modular ≠ 0_absoluto: o mesmo objeto admite leitura
114204    que separa e leitura que não separa. **A possibilidade de inscrição não é o vazio.**
114205  * `the_bireference_of_the_name` — as duas faces juntas, num enunciado só;
114206  * ★★★ `ConverseClauseContract` — **o contrato tipado da oitava cláusula**, cujo único
114207    campo É a inclusão que falta, e `contract_iff_the_eighth_clause` / `contract_gives_the_equality`
114208    medindo que ele **não é nem mais fraco nem mais forte** que a dívida.
114209  
114210  ## ⚠ O QUE ESTA PEDRA NÃO FAZ
114211  
114212  **NÃO prova a oitava cláusula.** `ConverseClauseContract` é um **tipo sem habitante** — e
114213  essa ausência é o ponto: ela torna a dívida **estritamente mais difícil** de simular.
114214  `red_clause_JMJ_contains` continua e **deve** continuar `False`. Nada aqui move o gate; a
114215  identificação com o vácuo físico é `[ONTO]` do operador. Sem `sorry`, sem `axiom`.
114216  -/
114217  
114218  namespace TGLExt
114219  
114220  noncomputable section
114221  
114222  /-! ## A — o nome próprio: contar certo sem ler -/
114223  
114224  /-- **A LEITURA CONSTANTE NÃO SEPARA.** Se todo ponto é lido igual, não existe par que a
114225      leitura distinga. É a forma geral de *"pode contar certo, mas não haverá leitura"*:
114226      o mapa está definido em toda parte (conta), e não discrimina nada (não lê). -/
114227  theorem the_constant_reading_does_not_separate {I V : Type} (R : I → V)
114228      (h : ∀ x y : I, R x = R y) : ¬ Separates R := by
114229    rintro ⟨x, y, hxy⟩
114230    exact hxy (h x y)
114231  
114232  /-- **UM CONTRATO DISCRIMINA** quando existe mundo que ele RECUSA. Sem recusa possível,
114233      o contrato não é critério — é carimbo. -/
114234  def Discriminates (C : Prop → Prop) : Prop := ∃ w : Prop, ¬ C w
114235  
114236  /-- ★★★ **O CONTRATO-IDENTIDADE DISCRIMINA**: ele recusa o mundo falso. Esta é a forma
114237      tipada de *"o referente é uma identidade observada pela projeção do contorno"* — o
114238      contrato exige o próprio conteúdo, logo há o que ele não aceita. -/
114239  theorem the_identity_contract_discriminates : Discriminates (fun w => w) :=
114240    ⟨False, fun h => h⟩
114241  
114242  /-- ★★★ **E O CONTRATO-`True` NÃO DISCRIMINA NADA**: não existe mundo que ele recuse.
114243      Este é o **0_absoluto** do operador — o nome próprio, cuja referência é ele mesmo.
114244      Ele *conta certo* (habita-se com `trivial`, a bandeira acende) e **não há leitura**.
114245  
114246      ⚠ É exatamente o que o leitor de bandeiras por NOME não sabe recusar. -/
114247  theorem the_trivial_contract_does_not_discriminate :
114248      ¬ Discriminates (fun _ => True) := by
114249    rintro ⟨w, hw⟩
114250    exact hw trivial
114251  
114252  /-- **E OS DOIS NÃO SÃO O MESMO CONTRATO** — medido, não declarado: um discrimina, o
114253      outro não, logo diferem. A birreferencialidade não é ambiguidade: são dois. -/
114254  theorem the_two_contracts_differ :
114255      (fun w : Prop => w) ≠ (fun _ : Prop => True) := by
114256    intro h
114257    exact the_trivial_contract_does_not_discriminate
114258      (h ▸ the_identity_contract_discriminates)
114259  
114260  /-! ## B — os dois zeros: a possibilidade de inscrição não é o vazio -/
114261  
114262  /-- ★★★ **0_modular ≠ 0_absoluto.** O **mesmo** objeto com contraste admite uma leitura
114263      que NÃO separa e uma que separa. Logo *"não lido"* (o nada modular: a possibilidade
114264      de inscrição, que ainda não inscreveu) **não é** *"vazio sem nome"* (o nada absoluto,
114265      indistinguível de si mesmo).
114266  
114267      Composição de `the_unread_image_is_not_the_absolute_zero` (v273) — a peça já existia;
114268      o que faltava era o **nome** que a lê. -/
114269  theorem the_empty_slot_is_not_the_void :
114270      ∃ I : Type,
114271        HasContrast I
114272        ∧ (∃ (V : Type) (R : I → V), ¬ Separates R)
114273        ∧ (∃ (V : Type) (R : I → V), Separates R) :=
114274    the_unread_image_is_not_the_absolute_zero
114275  
114276  /-- ★★★ **A BIRREFERENCIALIDADE DO NOME**, num enunciado só: existe contraste (há o que
114277      inscrever), existe leitura que separa (o **verbo vivo**: referência verdadeira), e
114278      existe leitura que não separa (o **nome próprio**: referência a si, nada) — e o
114279      contrato que aprova tudo **não discrimina**, enquanto o que exige o conteúdo
114280      **discrimina**.
114281  
114282      As duas faces do vácuo, e a diferença entre elas, no mesmo termo. -/
114283  theorem the_bireference_of_the_name :
114284      (∃ I : Type, HasContrast I
114285          ∧ (∃ (V : Type) (R : I → V), Separates R)
114286          ∧ (∃ (V : Type) (R : I → V), ¬ Separates R))
114287        ∧ Discriminates (fun w => w)
114288        ∧ ¬ Discriminates (fun _ => True) := by
114289    refine ⟨?_, the_identity_contract_discriminates,
114290      the_trivial_contract_does_not_discriminate⟩
114291    obtain ⟨I, hc, hn, hs⟩ := the_empty_slot_is_not_the_void
114292    exact ⟨I, hc, hs, hn⟩
114293  
114294  /-! ## C — o contrato tipado da oitava cláusula: o tipo É o contorno -/
114295  
114296  /-- ★★★★★ **O CONTRATO DA CLÁUSULA CONVERSA** — o tipo que o nome reservado
114297      `qgConverse_JMJ_contains_commutant` terá de habitar.
114298  
114299      O campo único **É** a inclusão que falta: `R′ ⊆ M″`. Não há `trivial` que o habite,
114300      porque habitar este tipo **é** exibir a inclusão. É a definição do operador aplicada:
114301      *o tipo é o contorno, e habitá-lo é a leitura*.
114302  
114303      ⚠ **SEM HABITANTE, e é isso que se quer**: a pedra não prova a cláusula — ela torna
114304      ESTRITAMENTE MAIS DIFÍCIL simulá-la. Enquanto o nome não for um termo DESTE tipo, a
114305      bandeira permanece `False`, e agora por razão **tipada**, não só por ausência. -/
114306  structure ConverseClauseContract (P : SiteProfile) where
114307    /-- a inclusão que falta, e nada além dela. -/
114308    inclusion : commutantSet (rTowerImage P)
114309      ⊆ commutantSet (commutantSet (towerImage P))
114310  
114311  /-- [KERNEL] ★★★★ **O CONTRATO É EXATAMENTE A CLÁUSULA** — nem mais fraco, nem mais
114312      forte. Medido contra `the_eighth_clause_without_J` (v279): habitar o contrato
114313      equivale à oitava cláusula na forma modular original. -/
114314  theorem contract_iff_the_eighth_clause (P : SiteProfile) :
114315      Nonempty (ConverseClauseContract P)
114316        ↔ (commutantSet (towerImage P)
114317            ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P)))) := by
114318    rw [the_eighth_clause_without_J]
114319    constructor
114320    · rintro ⟨C⟩; exact C.inclusion
114321    · intro h; exact ⟨⟨h⟩⟩
114322  
114323  /-- [KERNEL] ★★★★ **E O CONTRATO ENTREGA A IGUALDADE**: com a metade fácil já paga
114324      (`the_easy_half_without_J`), um habitante do contrato fecha `R′ = M″`. -/
114325  theorem contract_gives_the_equality (P : SiteProfile)
114326      (C : ConverseClauseContract P) :
114327      commutantSet (rTowerImage P)
114328        = commutantSet (commutantSet (towerImage P)) :=
114329    Set.Subset.antisymm C.inclusion (the_easy_half_without_J P)
114330  
114331  /-- [KERNEL] ★★★ **O NOME, HOJE, É 0_MODULAR** — e o enunciado diz por quê, sem afirmar
114332      nada sobre a cláusula: o contrato é um tipo cuja habitação **implica** a igualdade.
114333      Logo ele não é o contrato-`True`: aprovar o habitante é aprovar a igualdade, e a
114334      igualdade não é dada de graça por este arquivo.
114335  
114336      A leitura do operador: enquanto ninguém exibir o termo, o nome é a **possibilidade de
114337      inscrição** — nada modular, honesto. No dia em que alguém o inscrever com `trivial`,
114338      ele vira **nada absoluto** — e o contrato é o que impede isso. -/
114339  theorem the_name_is_zero_modular (P : SiteProfile) :
114340      (Nonempty (ConverseClauseContract P)
114341        → commutantSet (rTowerImage P)
114342          = commutantSet (commutantSet (towerImage P))) := by
114343    rintro ⟨C⟩
114344    exact contract_gives_the_equality P C
114345  
114346  end
114347  
114348  end TGLExt
114349  ''',
114350  
114351      "TGLExt/TheDebtWithoutJ.lean":
114352  r'''import TGLExt.TheFoldThroughJ
114353  import TGLExt.TheMatrixAndTheModulator
114354  
114355  set_option autoImplicit false
114356  set_option linter.unusedSectionVars false
114357  set_option linter.unusedVariables false
114358  set_option maxHeartbeats 1000000
114359  
114360  /-!
114361  # A DÍVIDA SEM `J` — a oitava cláusula na forma clássica
114362    [TGLExt — a pedra de 28/08/2026]
114363  
114364  ## O que esta pedra faz
114365  
114366  A oitava cláusula do certificado condicional fala de `J`. Esta pedra **tira `J` do
114367  enunciado da dívida**, deixando-a na forma canônica do teorema de comutação:
114368  
114369  > **o comutante da ação à DIREITA cabe no bicomutante da ESQUERDA.**
114370  
114371  A rota tem duas pernas, e nenhuma delas existia:
114372  
114373  * ★★★ `profileJlevel_involutive` — `J(Ja) = a` **no andar**. O kernel tinha
114374    `towerJ_involutive` (no completamento) e `conjByJ_involutive` (nos operadores), mas
114375    **não** a involutividade da conjugação de nível, que é o que a segunda inclusão pede;
114376  * ★★★ `rTowerImage` — a **imagem da ação à direita** como conjunto. Não existia: havia
114377    `rTowerPi` (o operador) e a pertinência ao comutante, mas nunca o conjunto.
114378  
114379  Com as duas:
114380  
114381  * ★★★★★ `conjByJ_towerImage_eq_rTowerImage` — **`J·M·J = R` exatamente**, as duas
114382    inclusões. Mais forte que `conjByJ_towerImage_in_commutant` (v243), que só dava
114383    `J·M·J ⊆ M′`. A conjugada da ação à esquerda **É** a ação à direita, nem mais nem
114384    menos;
114385  * ★★★★★ `the_eighth_clause_without_J` — e então a cláusula **equivale** a
114386    `R′ ⊆ M″`, **sem `J` nenhum**.
114387  
114388  ## ⚠ O QUE ISTO É, e o que NÃO É
114389  
114390  **É** uma reformulação **exata** — equivalência, não implicação. O valor não é encurtar
114391  a dívida (ela não encolhe), é **removê-la do vocabulário modular** e pô-la na forma em
114392  que a literatura a reconhece: *comutante da direita dentro do bicomutante da esquerda*.
114393  Quem for pagá-la — aqui ou por importação — passa a poder citar o teorema pelo nome.
114394  
114395  **NÃO É** prova da cláusula. `red_clause_JMJ_contains` continua apagada, e
114396  `qgConverse_JMJ_contains_commutant` continua sem referente.
114397  
114398  ⚠ E a metade fácil continua sendo a metade fácil: `M″ ⊆ R′` já sai de esquerda e direita
114399  comutarem (`rTowerPi_comm_towerPi`). O que falta é a **outra** inclusão, e ela é o
114400  teorema de comutação — analítico, `[KNOWN]`, não conjuntista.
114401  
114402  β jamais literal. Sem sorry, sem axiom. Nada aqui acende bandeira nem move o gate.
114403  -/
114404  
114405  namespace TGLExt
114406  
114407  open Matrix
114408  
114409  noncomputable section
114410  
114411  /-! ## A — a involutividade que faltava, no ANDAR -/
114412  
114413  /-- [KERNEL] ★★★ **`J(Ja) = a` NO ANDAR.** O kernel tinha a involutividade no
114414      completamento (`towerJ_involutive`) e nos operadores (`conjByJ_involutive`), mas não
114415      esta — e é ela que a segunda inclusão de §B exige.
114416  
114417      Conta exata: as duas diagonais são hermitianas e se cancelam aos pares. -/
114418  theorem profileJlevel_involutive (P : SiteProfile) (N : ℕ)
114419      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114420      profileJlevel P N (profileJlevel P N a) = a := by
114421    rw [profileJlevel_eq, profileJlevel_eq]
114422    rw [conjTranspose_mul, conjTranspose_mul, profileRootInv_isHermitian,
114423      profileRoot_isHermitian, conjTranspose_conjTranspose]
114424    simp only [← Matrix.mul_assoc]
114425    rw [profileRoot_mul_inv, Matrix.one_mul]
114426    simp only [Matrix.mul_assoc]
114427    rw [profileRoot_mul_inv, Matrix.mul_one]
114428  
114429  /-! ## B — a imagem da ação à DIREITA, e a igualdade exata -/
114430  
114431  /-- **A IMAGEM DA AÇÃO À DIREITA** — o espelho de `towerImage`. Não existia como
114432      conjunto: havia o operador `rTowerPi` e a pertinência ao comutante, nunca o objeto. -/
114433  def rTowerImage (P : SiteProfile) :
114434      Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
114435    {T | ∃ (N : ℕ) (y : Matrix (chainIdx N) (chainIdx N) ℂ), T = rTowerPi P y}
114436  
114437  /-- [KERNEL] ★★★★★ **`J·M·J = R`, EXATAMENTE.** A conjugada da ação à esquerda **É** a
114438      ação à direita — as duas inclusões, não uma.
114439  
114440      Mais forte que `conjByJ_towerImage_in_commutant` (v243), que dava apenas
114441      `J·M·J ⊆ M′`. A volta usa `profileJlevel_involutive`: dado `r(y)`, o pré-imagem é
114442      `π(Jy)`. -/
114443  theorem conjByJ_towerImage_eq_rTowerImage (P : SiteProfile) :
114444      conjByJ P '' (towerImage P) = rTowerImage P := by
114445    ext T
114446    constructor
114447    · rintro ⟨_, ⟨N, x, rfl⟩, rfl⟩
114448      exact ⟨N, profileJlevel P N x, conjByJ_towerPi P x⟩
114449    · rintro ⟨N, y, rfl⟩
114450      refine ⟨towerPi P (profileJlevel P N y), ⟨N, profileJlevel P N y, rfl⟩, ?_⟩
114451      rw [conjByJ_towerPi, profileJlevel_involutive]
114452  
114453  /-! ## C — a dívida, sem `J` -/
114454  
114455  /-- [KERNEL] ★★★★★ **A OITAVA CLÁUSULA, SEM `J`**: ela **equivale** a dizer que o
114456      comutante da ação à DIREITA cabe no bicomutante da ESQUERDA.
114457  
114458      Equivalência, não implicação: a dívida **não encolhe**. O que muda é o vocabulário —
114459      ela sai da linguagem modular e entra na forma clássica do teorema de comutação, em
114460      que a literatura a reconhece pelo nome. -/
114461  theorem the_eighth_clause_without_J (P : SiteProfile) :
114462      (commutantSet (towerImage P)
114463          ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P))))
114464        ↔ commutantSet (rTowerImage P)
114465          ⊆ commutantSet (commutantSet (towerImage P)) := by
114466    rw [fold_through_an_involution (conjByJ P) (conjByJ_involutive P)]
114467    rw [conjByJ_commutant, conjByJ_towerImage_eq_rTowerImage]
114468  
114469  /-- [KERNEL] ★★★ **E A METADE FÁCIL CONTINUA FÁCIL**: `M″ ⊆ R′` sai de esquerda e
114470      direita comutarem. Registrado ao lado para que a dívida fique nítida: **falta a
114471      outra inclusão, e só ela.** -/
114472  theorem the_easy_half_without_J (P : SiteProfile) :
114473      commutantSet (commutantSet (towerImage P)) ⊆ commutantSet (rTowerImage P) := by
114474    rw [← conjByJ_towerImage_eq_rTowerImage]
114475    exact the_paid_half_of_the_eighth_clause P
114476  
114477  /-- [KERNEL] ★★★★ **A DÍVIDA É UMA IGUALDADE DE COMUTANTES, SEM `J`.** Juntando: a
114478      cláusula equivale a `R′ = M″`, e uma das inclusões já é teorema.
114479  
114480      Esta é a forma final da oitava cláusula depois do trabalho de hoje: **nem `J`, nem
114481      bicomutante do lado errado — apenas o comutante da direita contra o bicomutante da
114482      esquerda, com metade paga.** -/
114483  theorem the_debt_is_an_equality_without_J (P : SiteProfile) :
114484      (commutantSet (towerImage P)
114485          ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P))))
114486        ↔ commutantSet (rTowerImage P) = commutantSet (commutantSet (towerImage P)) := by
114487    rw [the_eighth_clause_without_J]
114488    constructor
114489    · intro h
114490      exact Set.Subset.antisymm h (the_easy_half_without_J P)
114491    · intro h
114492      rw [h]
114493  
114494  end
114495  
114496  end TGLExt
114497  ''',
114498      "TGLExt/TheModularRelations.lean":
114499  r'''import TGLExt.TheMatrixAndTheModulator
114500  
114501  set_option autoImplicit false
114502  set_option linter.unusedSectionVars false
114503  set_option linter.unusedVariables false
114504  set_option maxHeartbeats 1000000
114505  
114506  /-!
114507  # AS RELAÇÕES MODULARES — `S†S = Δ`, no andar
114508    [TGLExt — a pedra de 28/08/2026]
114509  
114510  ## Onde estávamos
114511  
114512  A v275 construiu `S`, `Δ^{1/2}` e `Δ` no andar e provou a **decomposição polar**
114513  `J ∘ Δ^{1/2} = S`. Ficou dito que o resíduo passava a ser **analítico**.
114514  
114515  ★ **Parte desse resíduo é pagável no andar**, e é esta pedra. O que fica de fora é
114516  estritamente a **passagem ao completamento**.
114517  
114518  ## O que se prova aqui `[REAL]`
114519  
114520  Com o produto GNS do andar `⟨a,b⟩ = φ(a†b) = Tr(ρ·a†·b)` (`tInner_eq_trace`):
114521  
114522  * ★★★★★ `S_star_S_is_deltaLevel` — **`⟨Sa, Sb⟩ = ⟨Δb, a⟩`**, isto é `S†S = Δ` em forma
114523    bilinear. **É a identidade que DEFINE o operador modular.** Sem ela `Δ` seria uma
114524    torção com nome bonito; com ela, `Δ` é o modular do par;
114525  * ★★★★ `deltaLevel_positive` — `⟨Δa, a⟩ = ⟨Sa, Sa⟩`. **A positividade de `Δ` É a norma
114526    de `Sa`** — sai da relação definidora com `b := a`, não por conta separada. É assim
114527    que a teoria modular obtém a positividade: ela não é postulada;
114528  * ★★★★ `deltaLevel_selfadjoint` — `⟨Δa, b⟩ = ⟨a, Δb⟩`.
114529  
114530  **Tudo por ciclicidade do traço.** Nenhuma hipótese.
114531  
114532  ## ⚠ O QUE ISTO SIGNIFICA, e o que NÃO significa
114533  
114534  **Significa:** no andar, `Δ` satisfaz as relações definidoras do operador modular —
114535  `S†S = Δ`, auto-adjunto, positivo — e, com a polar da v275, a tripla `(S, Δ, J)` tem a
114536  álgebra inteira de Tomita. A identificação *"`towerJ` é a conjugação modular"* deixa de
114537  ser plausibilidade de fórmula e passa a ser **conjunto de identidades provadas**.
114538  
114539  **NÃO significa** que Tomita esteja provado na torre. Separa uma coisa da outra
114540  exatamente isto, e continua aberto:
114541  
114542  > `[OPEN, ANALÍTICO]` a passagem ao completamento — `S` fechável e `Δ` auto-adjunto
114543  > positivo como operadores **não limitados** em `TowerHilbert P`. As relações acima são
114544  > algébricas e valem em cada andar; **o limite não sai delas**.
114545  
114546  ⚠ E o motivo estrutural, repetido porque é a tentação óbvia: `towerJ` sobe porque é
114547  **isometria**; `S` e `Δ` não são, e nenhuma quantidade de identidades algébricas no
114548  andar produz continuidade que não existe.
114549  
114550  ## ★ O QUE FALTAVA E FOI FECHADO (ordem do operador: *"feche o teorema"*)
114551  
114552  * ★★★★★ `Jlevel_is_antiunitary` — **`⟨Ja, Jb⟩ = conj⟨a,b⟩`**. A v276 a deixara de fora
114553    porque eu não a fechara, e o artefato **media essa ausência** com um check
114554    fail-closed. Agora está fechada, por conta exata (`ρ·ρ^{-1/2} = ρ^{1/2}` mais duas
114555    comutações de traço), e o check **muda de alvo**: passa a exigir a **presença**.
114556  
114557  **Com ela, a tripla `(S, Δ, J)` satisfaz no andar TODAS as relações definidoras da
114558  teoria modular de Tomita** — a polar (v275), `S†S = Δ`, a positividade, a
114559  auto-adjunticidade e a antiunitariedade. Nenhuma fica por conta de leitura.
114560  
114561  `[NÃO MOVE NADA]` — `red_clause_JMJ_contains` continua apagada; nenhuma `gpf_` acende.
114562  β jamais literal. **Sem sorry, sem axiom.**
114563  -/
114564  
114565  namespace TGLExt
114566  
114567  open Matrix
114568  
114569  noncomputable section
114570  
114571  variable {P : SiteProfile} {N : ℕ}
114572  
114573  /-! ## A — a ponte: o produto GNS é um traço contra a densidade -/
114574  
114575  /-- [KERNEL] ★★ `⟨a,b⟩ = Tr(ρ·a†·b)` — a forma que torna tudo abaixo ciclicidade. -/
114576  theorem tInner_eq_trace (P : SiteProfile) (N : ℕ)
114577      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
114578      tInner P N a b = (rhoMat P N * (aᴴ * b)).trace := by
114579    unfold tInner rhoMat
114580    exact tState_eq_trace P N (aᴴ * b)
114581  
114582  /-- [KERNEL] ★ a forma reduzida do produto contra `Δ`: `⟨Δx, y⟩ = Tr(x†·ρ·y)`.
114583      É o único cálculo desta pedra, e os três teoremas abaixo são ele, duas vezes. -/
114584  theorem tInner_delta_left (P : SiteProfile) (N : ℕ)
114585      (x y : Matrix (chainIdx N) (chainIdx N) ℂ) :
114586      tInner P N (towerDeltaLevel P N x) y = (xᴴ * rhoMat P N * y).trace := by
114587    rw [tInner_eq_trace]
114588    unfold towerDeltaLevel
114589    rw [conjTranspose_mul, conjTranspose_mul, rhoMat_conjT, rhoMatInv_conjT]
114590    simp only [← Matrix.mul_assoc]
114591    rw [rhoMat_mul_inv, Matrix.one_mul]
114592  
114593  /-! ## B — a relação que DEFINE o modular -/
114594  
114595  /-- [KERNEL] ★★★★★ **`S†S = Δ`, EM FORMA BILINEAR: `⟨Sa, Sb⟩ = ⟨Δb, a⟩`.**
114596  
114597      Esta é **a** identidade da teoria modular. Ela não diz que `Δ` *parece* o operador
114598      modular — diz que `Δ` **é** o que a matriz `S` produz ao compor-se consigo mesma
114599      pelo produto interno.
114600  
114601      A prova é ciclicidade do traço, e nada mais. -/
114602  theorem S_star_S_is_deltaLevel (P : SiteProfile) (N : ℕ)
114603      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
114604      tInner P N (towerSlevel P N a) (towerSlevel P N b)
114605        = tInner P N (towerDeltaLevel P N b) a := by
114606    rw [tInner_delta_left, tInner_eq_trace]
114607    unfold towerSlevel
114608    rw [conjTranspose_conjTranspose]
114609    simp only [← Matrix.mul_assoc]
114610    rw [Matrix.trace_mul_comm (rhoMat P N * a) bᴴ, Matrix.mul_assoc]
114611  
114612  /-! ## C — o que a relação definidora entrega de graça -/
114613  
114614  /-- [KERNEL] ★★★★ **A POSITIVIDADE DE `Δ` É A NORMA DE `Sa`**: `⟨Δa, a⟩ = ⟨Sa, Sa⟩`.
114615  
114616      Não é conta nova — é a relação definidora com `b := a`. É assim que a teoria
114617      modular obtém a positividade do modular: **ela não é postulada, é a norma da imagem
114618      da matriz**. -/
114619  theorem deltaLevel_positive (P : SiteProfile) (N : ℕ)
114620      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114621      tInner P N (towerDeltaLevel P N a) a
114622        = tInner P N (towerSlevel P N a) (towerSlevel P N a) :=
114623    (S_star_S_is_deltaLevel P N a a).symm
114624  
114625  /-- [KERNEL] ★★★★ **`Δ` É AUTO-ADJUNTO** no produto GNS: `⟨Δa, b⟩ = ⟨a, Δb⟩`.
114626      Os dois lados caem na mesma forma reduzida `Tr(a†·ρ·b)`. -/
114627  theorem deltaLevel_selfadjoint (P : SiteProfile) (N : ℕ)
114628      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
114629      tInner P N (towerDeltaLevel P N a) b = tInner P N a (towerDeltaLevel P N b) := by
114630    rw [tInner_delta_left, tInner_eq_trace]
114631    unfold towerDeltaLevel
114632    simp only [← Matrix.mul_assoc]
114633    rw [Matrix.trace_mul_comm (rhoMat P N * aᴴ * rhoMat P N * b) (rhoMatInv P N)]
114634    simp only [← Matrix.mul_assoc]
114635    rw [rhoMatInv_mul, Matrix.one_mul]
114636  
114637  /-! ## D — `J` é ANTIUNITÁRIO no andar -/
114638  
114639  /-- [KERNEL] ★★ `ρ·ρ^{-1/2} = ρ^{1/2}` — a peça aritmética que faltava. -/
114640  theorem rhoMat_mul_rootInv (P : SiteProfile) (N : ℕ) :
114641      rhoMat P N * profileRootInv P N = profileRoot P N := by
114642    unfold rhoMat profileRootInv profileRoot
114643    rw [diagonal_mul_diagonal]
114644    congr 1
114645    funext i
114646    rw [← Complex.ofReal_mul]
114647    congr 1
114648    have hp : (0:ℝ) < Real.sqrt (towerW P N i) := Real.sqrt_pos.mpr (towerW_pos P N i)
114649    field_simp
114650    exact (Real.sq_sqrt (le_of_lt (towerW_pos P N i))).symm
114651  
114652  /-- [KERNEL] ★★★★★ **`J` É ANTIUNITÁRIO NO ANDAR: `⟨Ja, Jb⟩ = conj⟨a,b⟩`.**
114653  
114654      Com ela, a tripla `(S, Δ, J)` satisfaz no andar **todas** as relações definidoras da
114655      teoria modular: a polar `J∘Δ^{1/2} = S` (v275), `S†S = Δ`, a positividade, a
114656      auto-adjunticidade — e agora a antiunitariedade de `J`.
114657  
114658      ★ Escrita depois, e por ordem do operador (*"feche o teorema para ele entrar
114659      fechado"*): a v276 a deixara **fora** por eu não tê-la fechado, e o artefato media
114660      essa ausência com um check fail-closed. Fechada, o check muda de alvo — não se
114661      apaga, passa a exigir a **presença**. -/
114662  theorem Jlevel_is_antiunitary (P : SiteProfile) (N : ℕ)
114663      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
114664      tInner P N (profileJlevel P N a) (profileJlevel P N b)
114665        = starRingEnd ℂ (tInner P N a b) := by
114666    rw [tInner_eq_trace, tInner_eq_trace, profileJlevel_eq, profileJlevel_eq]
114667    rw [conjTranspose_mul, conjTranspose_mul, profileRootInv_isHermitian,
114668      profileRoot_isHermitian, conjTranspose_conjTranspose]
114669    simp only [← Matrix.mul_assoc]
114670    rw [rhoMat_mul_rootInv]
114671    rw [Matrix.trace_mul_comm
114672      (profileRoot P N * a * profileRoot P N * profileRoot P N * bᴴ) (profileRootInv P N)]
114673    simp only [← Matrix.mul_assoc]
114674    rw [profileRootInv_mul_root, Matrix.one_mul]
114675    rw [Matrix.mul_assoc a (profileRoot P N) (profileRoot P N),
114676      show profileRoot P N * profileRoot P N = rhoMat P N from profileRoot_sq P N]
114677    rw [starRingEnd_apply, ← Matrix.trace_conjTranspose,
114678      conjTranspose_mul, conjTranspose_mul, rhoMat_conjT, conjTranspose_conjTranspose]
114679    rw [Matrix.trace_mul_comm (a * rhoMat P N) bᴴ]
114680  
114681  /-! ## E — O DEFEITO DE ISOMETRIA É O PRÓPRIO ESPECTRO MODULAR
114682  
114683  ⚠ **Uma afirmação minha, repetida em três pedras e nunca medida**, até aqui: *"`S` e
114684  `Δ` não são isometrias no produto ρ-pesado, por isso não sobem ao completamento"*. Era
114685  prosa. Vira conta.
114686  -/
114687  
114688  /-- [KERNEL] ★★★★★ **`Δ` AGE ENTRADA A ENTRADA PELA RAZÃO DOS PESOS**:
114689      `(Δa)_{jk} = (w_j / w_k)·a_{jk}`.
114690  
114691      Isto **é** o espectro modular, escrito. O operador modular não mistura entradas: ele
114692      as reescala pela razão KMS. -/
114693  theorem delta_acts_by_the_weight_ratio (P : SiteProfile) (N : ℕ)
114694      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (j k : chainIdx N) :
114695      towerDeltaLevel P N a j k
114696        = ((towerW P N j : ℝ) : ℂ) * a j k * (((towerW P N k)⁻¹ : ℝ) : ℂ) := by
114697    unfold towerDeltaLevel rhoMat rhoMatInv
114698    rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
114699  
114700  /-- [KERNEL] ★★★★★ **Δ SÓ FIXA ONDE OS PESOS COINCIDEM.** Se `Δ` deixa `a` parado e `a`
114701      tem entrada `(j,k)` não nula, então `w_j = w_k`.
114702  
114703      É o **dente** que faltava: os pontos fixos de `Δ` são exatamente o centralizador, e
114704      fora dele `Δ` desloca. Logo `Δ ≠ id` sempre que o perfil tiver dois pesos distintos
114705      — e o perfil da torre tem. -/
114706  theorem delta_fixes_only_where_the_weights_agree (P : SiteProfile) (N : ℕ)
114707      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (j k : chainIdx N)
114708      (hjk : a j k ≠ 0) (h : towerDeltaLevel P N a = a) :
114709      towerW P N j = towerW P N k := by
114710    have h1 : towerDeltaLevel P N a j k = a j k := by rw [h]
114711    rw [delta_acts_by_the_weight_ratio] at h1
114712    have hk0 : ((towerW P N k : ℝ) : ℂ) ≠ 0 := by
114713      simpa using (ne_of_gt (towerW_pos P N k))
114714    field_simp at h1
114715    have hr : towerW P N j * (1 / towerW P N k) = 1 := by exact_mod_cast h1
114716    have hk : towerW P N k ≠ 0 := ne_of_gt (towerW_pos P N k)
114717    field_simp at hr
114718    exact hr
114719  
114720  /-- [KERNEL] ★★★★ **`S` É ISOMETRIA EXATAMENTE ONDE `Δ` É NEUTRO.** Consequência direta da
114721      relação definidora: `‖Sa‖² = ⟨Δa, a⟩`.
114722  
114723      Somando com o teorema acima: **`S` só preserva norma onde os pesos coincidem** — isto
114724      é, onde o estado é **tracial**. Fora da face tracial, `S` deforma, e é por isso, e
114725      não por falta de trabalho, que ele **não sobe por continuidade** como `towerJ` sobe.
114726      A afirmação que eu vinha fazendo em prosa passa a ser esta conta. -/
114727  theorem S_isometric_iff_delta_neutral (P : SiteProfile) (N : ℕ)
114728      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114729      tInner P N (towerSlevel P N a) (towerSlevel P N a) = tInner P N a a
114730        ↔ tInner P N (towerDeltaLevel P N a) a = tInner P N a a := by
114731    rw [deltaLevel_positive]
114732  
114733  end
114734  
114735  end TGLExt
114736  ''',
114737      "TGLExt/TheMatrixAndTheModulator.lean":
114738  r'''import TGLExt.RightMult
114739  import TGLExt.TheProfileConjugation
114740  import TGLExt.TheProfileIsometry
114741  import TGLExt.TheColimitDuality
114742  
114743  set_option autoImplicit false
114744  set_option linter.unusedSectionVars false
114745  set_option linter.unusedVariables false
114746  set_option maxHeartbeats 1000000
114747  
114748  /-!
114749  # A MATRIZ E O MODULADOR DA TORRE — `S` e `Δ` sobre o perfil
114750    [TGLExt — a pedra de 28/08/2026]
114751  
114752  ## A ordem do operador
114753  
114754  > *"construa a matriz e o modulador da torre — `S` e `Δ` sobre `TowerHilbert P`."*
114755  
114756  E o motivo, medido na v274: sem `S` e `Δ` na torre, as frases *"`towerJ` é o J modular
114757  do par"* e *"para esse J, `J M J = M′"`* **não são separáveis no vocabulário da árvore**
114758  — e por isso a importação de Tomita teve de carregar as duas juntas num campo só.
114759  
114760  ## O que esta pedra constrói `[REAL]`
114761  
114762  Os três objetos, **no andar** (matrizes finitas), com a fórmula do perfil:
114763  
114764  | objeto | definição | papel |
114765  |---|---|---|
114766  | `towerSlevel` | `a ↦ aᴴ` | **A MATRIZ** — o operador `S` de Tomita |
114767  | `towerDeltaHalfLevel` | `a ↦ ρ^{1/2}·a·ρ^{-1/2}` | **O MODULADOR** — `Δ^{1/2}` |
114768  | `towerDeltaLevel` | `a ↦ ρ·a·ρ^{-1}` | `Δ`, o operador modular |
114769  
114770  e as **quatro relações que os amarram**:
114771  
114772  * ★★ `profileRoot_sq` — `ρ^{1/2}·ρ^{1/2} = ρ`. A raiz é raiz: sem isto nada abaixo fecha;
114773  * ★★★★★ `the_polar_decomposition_at_the_level` — **`J ∘ Δ^{1/2} = S`**. A decomposição
114774    polar de Tomita, no andar, por conta exata. É ela que faz de `towerJ` o candidato
114775    legítimo a conjugação modular — e não uma torção qualquer com o nome certo;
114776  * ★★★ `delta_is_the_square_of_its_half` — `Δ = Δ^{1/2} ∘ Δ^{1/2}`;
114777  * ★★★★★ `modTwist_is_delta_after_S` — **`modTwist = Δ ∘ S`**, e isto **fecha o
114778    descompasso que a v274 registrou em aberto**: `towerJ` usa `√ρ`, `modTwist` usa `ρ`
114779    cheio, e até agora **zero teoremas os relacionavam**. Agora relacionam-se: o adjunto
114780    modular da ação à direita é o modulador composto com a matriz.
114781  
114782  ## ⚠ O ESCOPO, dito antes que alguém o alargue
114783  
114784  `S` e `Δ` são construídos **NO ANDAR** — matrizes finitas — e **não se estendem
114785  continuamente** a `TowerHilbert P`. A razão é estrutural e não é falta de trabalho:
114786  
114787  * `towerJ` **estende** porque é **isometria** (`towerJ_norm`), e isometria é
114788    uniformemente contínua;
114789  * `S` e `Δ` **não são isometrias** no produto ρ-pesado: `‖aᴴ‖² = Tr(ρ·a·aᴴ)` contra
114790    `‖a‖² = Tr(ρ·aᴴ·a)`, e as duas diferem quando `ρ` não é escalar. São operadores
114791    **não limitados**, definidos no **subespaço denso** (a imagem da torre), como manda a
114792    teoria modular — Tomita constrói `S` como operador **fechável densamente definido**,
114793    nunca como contínuo.
114794  
114795  `[RESÍDUO NOMEADO]` — o que falta para a separação completa: a **fechabilidade** de `S`
114796  no denso e a **auto-adjunticidade positiva** de `Δ`. Isso é conteúdo **analítico**
114797  `[KNOWN]` na literatura, e é a próxima porta. Esta pedra entrega a **álgebra** dessa
114798  porta, exata e no andar.
114799  
114800  `[NÃO MOVE NADA]` — `red_clause_JMJ_contains` continua apagada; o certificado continua
114801  condicional; nenhuma bandeira `gpf_` acende aqui. β jamais literal. Sem sorry, sem axiom.
114802  -/
114803  
114804  namespace TGLExt
114805  
114806  open Matrix
114807  
114808  noncomputable section
114809  
114810  variable {P : SiteProfile} {N : ℕ}
114811  
114812  /-! ## A — a raiz é raiz -/
114813  
114814  /-! ★ `profileRoot_sq` (`ρ^{1/2}·ρ^{1/2} = ρ`) **JÁ EXISTE** em
114815  `TheProfileIsometry.lean:50` — achado pela varredura de colisões ANTES de compilar
114816  (lição v259/v274, aplicada a tempo). Não se reescreve: importa-se e usa-se. -/
114817  
114818  /-- [KERNEL] ★★ a inversa da raiz também é hermitiana (é diagonal real). -/
114819  theorem profileRootInv_isHermitian (P : SiteProfile) (N : ℕ) :
114820      (profileRootInv P N)ᴴ = profileRootInv P N := by
114821    unfold profileRootInv
114822    rw [diagonal_conjTranspose]
114823    congr 1
114824    funext i
114825    simp [Complex.conj_ofReal]
114826  
114827  /-- [KERNEL] ★★ e ela inverte pelo outro lado também. -/
114828  theorem profileRootInv_mul_root (P : SiteProfile) (N : ℕ) :
114829      profileRootInv P N * profileRoot P N = 1 := by
114830    unfold profileRoot profileRootInv
114831    rw [diagonal_mul_diagonal, ← diagonal_one]
114832    congr 1
114833    funext i
114834    have hp : (0:ℝ) < Real.sqrt (towerW P N i) :=
114835      Real.sqrt_pos.mpr (towerW_pos P N i)
114836    rw [← Complex.ofReal_mul, one_div, inv_mul_cancel₀ (ne_of_gt hp), Complex.ofReal_one]
114837  
114838  /-! ## B — A MATRIZ e O MODULADOR -/
114839  
114840  /-- **A MATRIZ**: o operador `S` de Tomita no andar — `S(a) = a†`.
114841      É a operação que a decomposição polar fatora. -/
114842  def towerSlevel (P : SiteProfile) (N : ℕ)
114843      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114844      Matrix (chainIdx N) (chainIdx N) ℂ := aᴴ
114845  
114846  /-- **O MODULADOR, meia potência**: `Δ^{1/2}(a) = ρ^{1/2}·a·ρ^{-1/2}`. -/
114847  def towerDeltaHalfLevel (P : SiteProfile) (N : ℕ)
114848      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114849      Matrix (chainIdx N) (chainIdx N) ℂ :=
114850    profileRoot P N * a * profileRootInv P N
114851  
114852  /-- **O MODULADOR**: `Δ(a) = ρ·a·ρ^{-1}` — o operador modular do perfil. -/
114853  def towerDeltaLevel (P : SiteProfile) (N : ℕ)
114854      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114855      Matrix (chainIdx N) (chainIdx N) ℂ :=
114856    rhoMat P N * a * rhoMatInv P N
114857  
114858  /-! ## C — as relações: a decomposição polar, e o descompasso que se fecha -/
114859  
114860  /-- [KERNEL] ★★★★★ **A DECOMPOSIÇÃO POLAR NO ANDAR: `J ∘ Δ^{1/2} = S`.**
114861  
114862      Conta exata, sem hipótese: `J(ρ^{1/2}·a·ρ^{-1/2})` desdobra-se, pelas
114863      hermitianidades das duas diagonais, em `a†`.
114864  
114865      É esta identidade que torna `towerJ` o **candidato legítimo** a conjugação modular
114866      do par — e não uma torção qualquer que por acaso leva o nome. A fórmula
114867      `ρ^{1/2}·a†·ρ^{-1/2}` **é** a conjugação modular na convenção GNS com `Ω = [1]` e
114868      produto `Tr(ρ·a†·b)`; aqui isso deixa de ser leitura e passa a ser conta. -/
114869  theorem the_polar_decomposition_at_the_level (P : SiteProfile) (N : ℕ)
114870      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114871      profileJlevel P N (towerDeltaHalfLevel P N a) = towerSlevel P N a := by
114872    rw [profileJlevel_eq]
114873    unfold towerDeltaHalfLevel towerSlevel
114874    rw [conjTranspose_mul, conjTranspose_mul, profileRootInv_isHermitian,
114875      profileRoot_isHermitian]
114876    simp only [← Matrix.mul_assoc]
114877    rw [profileRoot_mul_inv, Matrix.one_mul]
114878    simp only [Matrix.mul_assoc]
114879    rw [profileRoot_mul_inv, Matrix.mul_one]
114880  
114881  /-- [KERNEL] ★★★ **`Δ = Δ^{1/2} ∘ Δ^{1/2}`** — o modulador é o quadrado da sua meia
114882      potência. É o que autoriza chamar `towerDeltaHalfLevel` de *meia*. -/
114883  theorem delta_is_the_square_of_its_half (P : SiteProfile) (N : ℕ)
114884      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114885      towerDeltaHalfLevel P N (towerDeltaHalfLevel P N a) = towerDeltaLevel P N a := by
114886    unfold towerDeltaHalfLevel towerDeltaLevel
114887    have hinv : profileRootInv P N * profileRootInv P N = rhoMatInv P N := by
114888      unfold profileRootInv rhoMatInv
114889      rw [diagonal_mul_diagonal]
114890      congr 1
114891      funext i
114892      rw [← Complex.ofReal_mul]
114893      congr 1
114894      rw [div_mul_div_comm, one_mul,
114895        Real.mul_self_sqrt (le_of_lt (towerW_pos P N i)), one_div]
114896    simp only [← Matrix.mul_assoc]
114897    rw [show profileRoot P N * profileRoot P N = rhoMat P N from profileRoot_sq P N]
114898    simp only [Matrix.mul_assoc]
114899    rw [hinv]
114900  
114901  /-- [KERNEL] ★★★★★ **`modTwist = Δ ∘ S` — E ISTO FECHA O DESCOMPASSO DA v274.**
114902  
114903      A v274 registrou, como buraco aberto e medido: *"`towerJ` usa `√ρ`; `modTwist` usa
114904      `ρ` cheio — **zero teoremas os relacionam**"*.
114905  
114906      Agora relacionam-se, e por identidade exata: o **adjunto modular da ação à direita**
114907      (`rTowerPi_star`) é o **modulador composto com a matriz**. As duas torções não eram
114908      rivais — eram duas etapas da mesma decomposição. -/
114909  theorem modTwist_is_delta_after_S (P : SiteProfile) (N : ℕ)
114910      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
114911      modTwist P y = towerDeltaLevel P N (towerSlevel P N y) := rfl
114912  
114913  /-- [KERNEL] ★★★★ **E A CADEIA INTEIRA NUMA LINHA**: `modTwist = Δ ∘ J ∘ Δ^{1/2}`.
114914      O adjunto da direita fatora-se pelo J da casa. -/
114915  theorem modTwist_factors_through_J (P : SiteProfile) (N : ℕ)
114916      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
114917      modTwist P y
114918        = towerDeltaLevel P N (profileJlevel P N (towerDeltaHalfLevel P N y)) := by
114919    rw [the_polar_decomposition_at_the_level]
114920    exact modTwist_is_delta_after_S P N y
114921  
114922  /-! ## D — o dente: por que `S` e `Δ` NÃO sobem, e `J` sobe -/
114923  
114924  /-- [KERNEL] ★★★ **`S` É INVOLUTIVA, como `J`** — mas isso **não basta** para subir ao
114925      completamento. O que faz `towerJ` subir é a **isometria** (`towerJ_norm`), não a
114926      involutividade; e `S` não é isometria no produto ρ-pesado.
114927  
114928      Registrado para que a semelhança não seja lida como equivalência: involução é
114929      álgebra, extensão é topologia. -/
114930  theorem towerSlevel_involutive (P : SiteProfile) (N : ℕ)
114931      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114932      towerSlevel P N (towerSlevel P N a) = a := by
114933    unfold towerSlevel
114934    exact conjTranspose_conjTranspose a
114935  
114936  /-- [KERNEL] ★★★ **E O MODULADOR TAMBÉM É INVERTÍVEL NO ANDAR** — `Δ^{1/2}` desfaz-se
114937      pela torção oposta. No andar tudo é finito e reversível; é ao subir que a
114938      não-limitação aparece. -/
114939  theorem towerDeltaHalfLevel_inverse (P : SiteProfile) (N : ℕ)
114940      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
114941      profileRootInv P N * (towerDeltaHalfLevel P N a) * profileRoot P N = a := by
114942    unfold towerDeltaHalfLevel
114943    calc profileRootInv P N * (profileRoot P N * a * profileRootInv P N) * profileRoot P N
114944        = (profileRootInv P N * profileRoot P N) * a *
114945          (profileRootInv P N * profileRoot P N) := by simp only [Matrix.mul_assoc]
114946      _ = a := by
114947          rw [profileRootInv_mul_root]
114948          rw [Matrix.one_mul, Matrix.mul_one]
114949  
114950  end
114951  
114952  end TGLExt
114953  ''',
114954      "TGLExt/TheImportedCommutation.lean":
114955  r'''import TGLExt.TheFoldThroughJ
114956  import TGLExt.TheCarrierBridge
114957  import TGLExt.RightMult
114958  
114959  set_option autoImplicit false
114960  set_option linter.unusedSectionVars false
114961  set_option linter.unusedVariables false
114962  set_option maxHeartbeats 1000000
114963  
114964  /-!
114965  # A COMUTAÇÃO IMPORTADA — Tomita como `[KNOWN]`, com a ponte MEDIDA campo a campo
114966    [TGLExt — a pedra de 28/08/2026]
114967  
114968  ## A ordem do operador
114969  
114970  > *"Importo a densidade como `[KNOWN]` com ponte medida, isso já está resolvido."* ·
114971  > *"o que me interessa é o fecho forte, não ficar criando mais teoremas."*
114972  
114973  E a regra que autoriza: *"levar como `[KNOWN]` não é falta de prova, é usar prova
114974  emprestada; não preciso pagar o preço de nada que já foi pago antes de mim"* (27/08).
114975  
114976  ## O que a medida devolveu, e é o motivo desta pedra ser curta
114977  
114978  As **TRÊS hipóteses** do teorema de comutação estão **PROVADAS nesta árvore**, no
114979  objeto **infinito**, incondicionalmente:
114980  
114981  | hipótese de Tomita | teorema da casa |
114982  |---|---|
114983  | M é álgebra de von Neumann | `theFactorObject P : VonNeumannAlgebra (TowerHilbert P)` |
114984  | Ω é **cíclico** para M | `factor_omega_cyclic` |
114985  | Ω é **separante** para M | `factor_omega_separating` (Reeh–Schlieder) |
114986  
114987  Logo o que se toma emprestado **não é hipótese nenhuma** — é a **conclusão**, e só ela.
114988  
114989  ## ⚠ UMA CORREÇÃO AO PLANO ANUNCIADO, feita antes de escrever
114990  
114991  Eu anunciara **cinco** campos, separando *"`towerJ` é o J modular do par"* (nosso) de
114992  *"para esse J, `J M J = M′"`* (literatura). **A medida colapsou os dois.** Sem `S` e
114993  `Δ` construídos na torre — e eles **não existem**: a única função crua
114994  `TowerHilbert P → TowerHilbert P` da árvore é o próprio `towerJ` — as duas frases
114995  **não são separáveis no vocabulário atual**. Fingir a separação seria inventar um
114996  campo que a árvore não sabe enunciar.
114997  
114998  Então a estrutura tem **quatro** campos: três descarregados, **um** importado.
114999  
115000  ## O RESÍDUO NOMEADO, para que a dívida fique cobrável
115001  
115002  Para separar de verdade as duas frases, falta **construir `S` e `Δ` na torre** — e o
115003  padrão inteiro **já existe um andar abaixo**, na face finita: `Sop_tomita`
115004  (`S(xΩ) = x†Ω`) e `J_deltaHalf` (`S = J∘Δ^{1/2}`), em `FiniteTomita`/`FiniteGNSNoCompletion`.
115005  E a **fórmula bate**: `towerJ` estende `a ↦ ρ^{1/2}·a†·ρ^{-1/2}`, que é exatamente a
115006  conjugação modular na convenção GNS com `Ω = [1]` e produto `Tr(ρ a†b)`.
115007  
115008  ⚠ E um descompasso medido, que fica dito: `towerJ` usa `√ρ`; `modTwist` (o adjunto
115009  modular da ação à direita, `rTowerPi_star`) usa `ρ` cheio. **Zero teoremas os
115010  relacionam.** Levantar `S` por densidade é o passo, e é o que a árvore já faz de
115011  rotina (`towerJ_add`, `towerJ_norm`, `towerJ_involutive` saíram todos assim).
115012  
115013  ## A disciplina do modo IMPORTADO
115014  
115015  * a bandeira é **`gpi_`**, jamais `gpf_` — **importar não acende preço pago**, e o
115016    razonete mantém os dois modos separados por construção;
115017  * `the_hypotheses_alone_are_equivalent_to_true` — as três hipóteses **sozinhas** são
115018    equivalentes a `True`, logo não decidem nada;
115019  * ⚠ e o nome da descarga é `discharge_the_clause_by_import`: `discharge_by_import`
115020    JÁ EXISTE em `TheImportedEquilibrium` (v253), e **só o build do ROOT pegou a
115021    colisão** — a mesma lição da v259, confirmada pela segunda vez;
115022  * nada aqui prova a oitava cláusula: `red_clause_JMJ_contains` **continua apagada**,
115023    porque o nome `qgConverse_JMJ_contains_commutant` continua sem referente.
115024  
115025  β jamais literal. Sem sorry, sem axiom.
115026  -/
115027  
115028  namespace TGLExt
115029  
115030  noncomputable section
115031  
115032  /-! ## A — a estrutura: três hipóteses e uma conclusão -/
115033  
115034  /-- **[IMPORTED]** Os dados do teorema de comutação para o par `(M, Ω)` desta torre.
115035  
115036      Os campos `cyclic`, `separating` e `vacuum_fixed` são **hipóteses do teorema
115037      importado que esta árvore JÁ PROVA** — entram como campos para que a ponte seja
115038      **medida**, não presumida (`the_hypotheses_are_discharged_in_house`).
115039  
115040      O campo `commutation` é a **CONCLUSÃO IMPORTADA**, e é o único que esta árvore
115041      não paga. -/
115042  structure CommutationInput (P : SiteProfile) : Prop where
115043    /-- (i) Ω é CÍCLICO para o fator — cf. `factor_omega_cyclic`. -/
115044    cyclic : Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
115045      (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
115046    /-- (ii) Ω é SEPARANTE para o fator — cf. `factor_omega_separating`. -/
115047    separating : ∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
115048      A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0
115049    /-- (iii) J fixa o vácuo — cf. `towerJ_fixes_hOmega`. -/
115050    vacuum_fixed : towerJ P (hOmega P) = hOmega P
115051    /-- (iv) ⚠ **A CONCLUSÃO IMPORTADA** `[KNOWN]`: o teorema de comutação de
115052        Tomita–Takesaki para este par. **É o ÚNICO campo que esta árvore não prova.** -/
115053    commutation : commutantSet (towerImage P)
115054      ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P)))
115055  
115056  /-! ## B — a ponte MEDIDA: as três hipóteses caem em casa -/
115057  
115058  /-- [KERNEL] ★★★★★ **AS TRÊS HIPÓTESES SÃO DESCARREGADAS EM CASA.** Nenhuma delas é
115059      tomada emprestada: as três são teoremas desta árvore, no objeto infinito.
115060  
115061      É isto que torna a importação honesta — o que se pede ao mundo é **a conclusão**,
115062      e nada além. -/
115063  theorem the_hypotheses_are_discharged_in_house (P : SiteProfile) :
115064      Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
115065          (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
115066      ∧ (∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
115067          A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0)
115068      ∧ towerJ P (hOmega P) = hOmega P :=
115069    ⟨factor_omega_cyclic, fun _ hA h0 => factor_omega_separating hA h0,
115070      towerJ_fixes_hOmega P⟩
115071  
115072  /-- [KERNEL] ★★★★ **A ESTRUTURA REDUZ-SE A UM CAMPO SÓ.** Dado o campo importado, os
115073      outros três vêm de graça — logo `CommutationInput` **não é uma lista de dívidas**:
115074      é **uma** dívida, com três testemunhas já pagas em volta. -/
115075  theorem the_input_is_one_field (P : SiteProfile)
115076      (hc : commutantSet (towerImage P)
115077        ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P)))) :
115078      CommutationInput P :=
115079    { cyclic := factor_omega_cyclic
115080      separating := fun _ hA h0 => factor_omega_separating hA h0
115081      vacuum_fixed := towerJ_fixes_hOmega P
115082      commutation := hc }
115083  
115084  /-! ## C — a descarga, e o dente que impede a leitura falsa -/
115085  
115086  /-- [KERNEL] ★★★★ **A DESCARGA POR IMPORTAÇÃO**: com o dado importado, a oitava
115087      cláusula do certificado condicional está paga — **no modo IMPORTED**. -/
115088  theorem discharge_the_clause_by_import (P : SiteProfile) (I : CommutationInput P) :
115089      commutantSet (towerImage P)
115090        ⊆ conjByJ P '' (commutantSet (commutantSet (towerImage P))) :=
115091    I.commutation
115092  
115093  /-- [KERNEL] ★★★★★ **E, DOBRADA, ELA É A IGUALDADE.** Compondo com a metade já paga
115094      (`the_paid_half_of_the_eighth_clause`), o dado importado devolve a IGUALDADE de
115095      comutantes — o teorema de comutação na forma que esta torre usa. -/
115096  theorem imported_commutation_gives_the_equality (P : SiteProfile)
115097      (I : CommutationInput P) :
115098      commutantSet (conjByJ P '' (towerImage P))
115099        = commutantSet (commutantSet (towerImage P)) :=
115100    (the_eighth_clause_is_an_equality_with_one_half_paid P).mp I.commutation
115101  
115102  /-- [KERNEL] ⚠ ★★★★★ **AS HIPÓTESES SOZINHAS SÃO EQUIVALENTES A `True`** — e por
115103      isso **não decidem nada**. Elas são teoremas incondicionais desta árvore; a
115104      conjunção de teoremas não carrega informação alguma sobre a cláusula.
115105  
115106      Este é o dente que impede a leitura falsa *“as hipóteses estão pagas, logo a
115107      cláusula está paga”*. **O que paga é o campo importado, e só ele.**
115108  
115109      ⚠ Escrito assim de propósito: a primeira redação desta pedra provava literalmente
115110      `True` — o mesmo defeito da v248, pago na v262. Um `↔ True` **derivado dos
115111      teoremas** diz algo; um `True` provado por `trivial` não diz nada. -/
115112  theorem the_hypotheses_alone_are_equivalent_to_true (P : SiteProfile) :
115113      (Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
115114          (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
115115        ∧ (∀ A : TowerHilbert P →L[ℂ] TowerHilbert P,
115116            A ∈ theFactorObject P → A (hOmega P) = 0 → A = 0)
115117        ∧ towerJ P (hOmega P) = hOmega P) ↔ True := by
115118    constructor
115119    · intro _
115120      trivial
115121    · intro _
115122      exact the_hypotheses_are_discharged_in_house P
115123  
115124  end
115125  
115126  end TGLExt
115127  ''',
115128      "TGLExt/TheImageAndTheReading.lean":
115129  r'''import TGLExt.TheAtomOfIdentity
115130  
115131  set_option autoImplicit false
115132  set_option linter.unusedSectionVars false
115133  set_option linter.unusedVariables false
115134  set_option maxHeartbeats 400000
115135  
115136  /-!
115137  # A IMAGEM E A LEITURA — três casos que parecem dois
115138    [TGLExt — a pedra de 28/08/2026]
115139  
115140  ## A tipagem do operador
115141  
115142  > *"toda imagem é a representação do zero absoluto, contida em sua totalidade sem
115143  > expressão até que seja traduzida em linguagem"* · *"o recorte geométrico das formas
115144  > exige um leitor; sem esse leitor, a fase simplesmente não existe como forma"* ·
115145  > *"o contorno é a fronteira = operador de consciência = observador"*.
115146  
115147  E a precisão que ele exigiu, que é a razão desta pedra existir:
115148  
115149  > **`sem leitura ≠ ausência de conteúdo;  sem leitura = ausência de forma expressa`**
115150  
115151  ## O que esta pedra acrescenta, e por que não é o que já havia
115152  
115153  O kernel já tinha os dois extremos: `a_single_outcome_separates_nothing` e
115154  `the_pair_separates` (v270), e a hermeticidade em `boundary_is_the_only_exception`
115155  (`FullStaticWitness ↔ ∀ i, d i = 0`). O que **não** havia é a **separação dos três
115156  casos** — e sem ela os dois últimos se confundem, que é justamente o que o operador
115157  mandou não confundir:
115158  
115159  | caso | o objeto | a leitura | há forma? |
115160  |---|---|---|---|
115161  | 1 | tem contraste | separante | **sim** |
115162  | 2 | tem contraste | constante | **não** — a IMAGEM NÃO LIDA |
115163  | 3 | **sem** contraste | qualquer | **não** — `0_abs` / hermeticidade |
115164  
115165  ★★★★★ `the_unread_image_is_not_the_absolute_zero` — **os casos 2 e 3 são
115166  distintos**: no 2 **existe** leitura que produziria forma; no 3 **não existe
115167  nenhuma**. É a frase do operador em teorema: *conter* não é *aparecer*, e *não
115168  aparecer* tem duas causas incompatíveis.
115169  
115170  ★★★ `the_reader_adds_condition_not_content` — e a imagem é **literalmente a mesma**
115171  nos dois lados do caso 2/1: só o mapa muda. O leitor não acrescenta conteúdo;
115172  acrescenta a condição sob a qual o conteúdo pode aparecer.
115173  
115174  ## O que NÃO se prova aqui, e vai dito
115175  
115176  `[ONTO]` — `IMAGEM = Rep(0_abs)`, `contorno = fronteira = observador`, e a cadeia
115177  `0_abs → LEITOR → RECORTE → INSCRIÇÃO → FORMA → NOME` são leitura do operador.
115178  Nenhum teorema desta pedra menciona `0_abs`, `1_abs`, β, imagem, consciência ou
115179  observador. O que se prova é a **forma** da distinção: três casos, e o terceiro não
115180  é o segundo.
115181  
115182  `[JÁ EXISTE, NÃO SE DUPLICA]` — o **contorno** já é bancada no artefato
115183  (`prove_contour_theory`, com a correção ontológica do próprio operador: *"0_abs NÃO
115184  tem espelho; quem tem espelho é 0_mod"*), e o **observador** já é objeto de kernel
115185  (`TGLExt/ObserverInside.lean`: `observerProj`, `flow_delivers_to_the_observer`).
115186  Esta pedra **cita e não refaz**.
115187  
115188  `[NÃO MOVE O GATE]` — nada aqui acende bandeira. β jamais entra. Sem sorry, sem axiom.
115189  -/
115190  
115191  namespace TGLExt
115192  
115193  /-! ## A — os dois predicados: contraste no objeto, separação na leitura -/
115194  
115195  /-- **CONTRASTE**: o objeto tem ao menos uma diferença. É o que a imagem *contém*. -/
115196  def HasContrast (I : Type) : Prop := ∃ x y : I, x ≠ y
115197  
115198  /-- **SEPARAÇÃO**: a leitura afirma alguma diferença como diferença. É o que
115199      *aparece*. Note que é propriedade do MAPA, não do objeto. -/
115200  def Separates {I V : Type} (R : I → V) : Prop := ∃ x y : I, R x ≠ R y
115201  
115202  /-- [KERNEL] ★★ **SEPARAR EXIGE CONTRASTE**: nenhuma leitura inventa diferença que o
115203      objeto não tenha. O leitor não acrescenta conteúdo. -/
115204  theorem separates_needs_contrast {I V : Type} (R : I → V) (h : Separates R) :
115205      HasContrast I := by
115206    obtain ⟨x, y, hxy⟩ := h
115207    exact ⟨x, y, fun hEq => hxy (congrArg R hEq)⟩
115208  
115209  /-! ## B — os três casos -/
115210  
115211  /-- [KERNEL] ★★★ **CASO 1 — há contraste e a leitura separa: HÁ FORMA.** -/
115212  theorem a_separating_reading_yields_form :
115213      ∃ (I V : Type) (R : I → V), HasContrast I ∧ Separates R := by
115214    refine ⟨Bool, Bool, id, ⟨true, false, by decide⟩, ⟨true, false, by decide⟩⟩
115215  
115216  /-- [KERNEL] ★★★★ **CASO 2 — há contraste e a leitura NÃO separa: A IMAGEM NÃO
115217      LIDA.** O conteúdo está inteiro no objeto; nenhuma forma é expressa. -/
115218  theorem the_unread_image_yields_no_form :
115219      ∃ (I V : Type) (R : I → V), HasContrast I ∧ ¬ Separates R := by
115220    refine ⟨Bool, Unit, fun _ => (), ⟨true, false, by decide⟩, ?_⟩
115221    rintro ⟨x, y, hxy⟩
115222    exact hxy rfl
115223  
115224  /-- [KERNEL] ★★★★ **CASO 3 — sem contraste, NENHUMA leitura produz forma.** É a
115225      hermeticidade: onde não há diferença, não há o que ler, e a lente não importa. -/
115226  theorem without_contrast_no_reading_yields_form {I V : Type}
115227      (hI : ¬ HasContrast I) (R : I → V) : ¬ Separates R := fun h => hI
115228    (separates_needs_contrast R h)
115229  
115230  /-! ## C — e o CASO 2 NÃO É O CASO 3: é a frase do operador em teorema -/
115231  
115232  /-- [KERNEL] ★★★★★ **A IMAGEM NÃO LIDA NÃO É O ZERO ABSOLUTO.** No caso 2 **existe**
115233      leitura que produziria forma; no caso 3 **não existe nenhuma**. Logo *não
115234      aparecer* tem **duas causas incompatíveis**, e confundi-las é o erro que esta
115235      pedra existe para impedir:
115236  
115237        `sem leitura ≠ ausência de conteúdo;  sem leitura = ausência de forma expressa`
115238  
115239      O mesmo objeto (`Bool`) admite as duas leituras. O que muda é o mapa. -/
115240  theorem the_unread_image_is_not_the_absolute_zero :
115241      ∃ I : Type,
115242        HasContrast I
115243        ∧ (∃ (V : Type) (R : I → V), ¬ Separates R)
115244        ∧ (∃ (V : Type) (R : I → V), Separates R) := by
115245    refine ⟨Bool, ⟨true, false, by decide⟩, ⟨Unit, fun _ => (), ?_⟩,
115246      ⟨Bool, id, ⟨true, false, by decide⟩⟩⟩
115247    rintro ⟨x, y, hxy⟩
115248    exact hxy rfl
115249  
115250  /-- [KERNEL] ★★★ **O LEITOR ACRESCENTA CONDIÇÃO, NÃO CONTEÚDO.** O objeto é o MESMO
115251      termo nos dois ramos acima — só o mapa difere. E a direção da dependência é
115252      unilateral (`separates_needs_contrast`): o contraste é condição da separação, e
115253      a separação nunca cria contraste.
115254  
115255      *Conter* e *aparecer* são, portanto, coisas distintas com ordem fixa entre elas. -/
115256  theorem the_reader_adds_condition_not_content {I V W : Type}
115257      (R : I → V) (S : I → W) (hR : Separates R) (hS : ¬ Separates S) :
115258      HasContrast I ∧ ¬ Separates S :=
115259    ⟨separates_needs_contrast R hR, hS⟩
115260  
115261  /-! ## D — a ponte com a v270: a leitura que desce, e o lugar onde não há o que ler -/
115262  
115263  /-- [KERNEL] ★★★ **E O CASO 3 É EXATAMENTE ONDE A LEITURA DA v270 NÃO TEM O QUE
115264      DESCER.** `the_reading_descends_for_any_lens` diz que a EXISTÊNCIA do registro
115265      não depende de acertar a lente; este teorema diz o complementar: quando não há
115266      contraste, **nenhuma** lente serve — não por falha da lente, mas por ausência do
115267      que ler. As duas frases são compatíveis e delimitam-se mutuamente. -/
115268  theorem the_lens_is_irrelevant_exactly_where_there_is_nothing_to_read
115269      {I : Type} (hI : ¬ HasContrast I) :
````
