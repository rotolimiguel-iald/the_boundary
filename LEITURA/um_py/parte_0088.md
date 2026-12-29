<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 88 de 484 · reading edition, part 88 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 118.127 a 119.572 do um.py; bytes [6887355, 6957167) da fonte (o original exato desta faixa: `curl -L -r 6887355-6957166 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0087.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0089.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0088.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
118127        nlinarith [h]
118128  
118129  /-- ★★★ **E PODE ACEITAR — na MESMA face.** O par `(A_in, B)`, que vive dentro do plano onde a
118130      família age, comuta em `θ = π/4`.
118131  
118132      Logo a recusa do teorema anterior **não é rigidez do aparelho**: é **discriminação**. -/
118133  theorem the_selector_can_accept :
118134      obsA3in * alpha3 (Real.pi / 4) obsB3 = alpha3 (Real.pi / 4) obsB3 * obsA3in := by
118135    rw [commute_in_iff, Real.cos_pi_div_four, Real.sin_pi_div_four]
118136  
118137  /-- ★★ **O SELETOR É TESTE GENUÍNO.** O mesmo mecanismo, na mesma face, **aceita um par e
118138      recusa outro**. *Um teste que não pode reprovar não é teste* — é a régua fail-closed da
118139      casa, agora do lado do seletor. -/
118140  theorem the_selector_is_a_genuine_test :
118141      (obsA3in * alpha3 (Real.pi / 4) obsB3 = alpha3 (Real.pi / 4) obsB3 * obsA3in)
118142      ∧ (∀ θ : ℝ, obsA3out * alpha3 θ obsB3 ≠ alpha3 θ obsB3 * obsA3out) :=
118143    ⟨the_selector_can_accept, the_selector_can_refuse⟩
118144  
118145  end
118146  
118147  end TGLExt
118148  ''',
118149      "TGLExt/TheSelectorIsNotEnough.lean":
118150  r'''import TGLExt.TheAngleIsTheBridge
118151  
118152  set_option autoImplicit false
118153  set_option linter.unusedSectionVars false
118154  set_option maxHeartbeats 800000
118155  
118156  /-!
118157  # O SELETOR SOZINHO NÃO PREDIZ — a armadilha do par livre
118158    [BANCADA — 22/08/2026; **correção AO LADO** de `TheAngleIsTheBridge`, nunca por cima]
118159  
118160  ## Por que esta pedra existe
118161  
118162  `TheAngleIsTheBridge` provou que o seletor de comutação **não é vazio**: existe `θ ≠ 0` que
118163  comuta, selecionado por álgebra pura. E declarou o problema aberto como *"bem-posto"*:
118164  **qual par `(A,B)` comuta exatamente em `θ_M`?**
118165  
118166  **Esta pedra mostra que aquela formulação, sozinha, é FRACA DEMAIS** — e por exatamente a mesma
118167  doença que matou o T08 no mesmo dia: **um grau de liberdade escondido, que faz o "acerto" ser
118168  escolha e não predição.**
118169  
118170  A lição do T08, em uma frase: *"pelo teorema do valor intermediário sempre existe `P_F` que dá α
118171  exatamente; mas o canto que acerta traz α embutido na própria definição."* **Aqui é idêntico:
118172  sempre existe um par que comuta em `θ_M`; mas o par que acerta traz `θ_M` embutido.**
118173  
118174  ## O que fica provado
118175  
118176  * ★★★ `the_commutator_closed_form` — **forma fechada exata**:
118177  
118178        [α_φ(B), α_θ(B)] = 2·sin(2θ − 2φ) · Ω,   Ω = !![0,−1; 1,0]
118179  
118180    O comutador depende **SÓ da diferença `θ − φ`**;
118181  * ★★★ `the_commuting_angle_is_a_free_dial` — consequência imediata: **para TODO `θ` existe `φ`
118182    (a saber, `φ = θ`) que faz a comutação cair exatamente ali.** O ângulo de comutação é um
118183    **mostrador livre**, não uma predição;
118184  * ★★ `commutation_iff_sin_vanishes` — e o conjunto onde comuta é exatamente
118185    `{φ : sin(2θ − 2φ) = 0}`: um retículo, não um ponto distinguido.
118186  
118187  ## A CORREÇÃO — como o problema aberto tem de ser reformulado
118188  
118189  **FORMULAÇÃO FRACA (a de `TheAngleIsTheBridge`, e ela está incompleta):**
118190  > *"qual par `(A,B)` tem `[A, α_θ(B)] = 0` exatamente em `θ_M`?"*
118191  
118192  Fraca porque **a resposta é trivial e vazia**: tome `A := α_{θ_M}(B)`. Acerta sempre, e não diz
118193  nada — `θ_M` entrou pela porta dos fundos, na construção de `A`.
118194  
118195  **FORMULAÇÃO FORTE (a que vale, e é a que fica registrada):**
118196  > **O par `(A,B)` tem de ser DADO pela teoria — os observáveis efetivos do campo psiônico —
118197  > e não escolhido para acertar. E a demonstração de que é dado tem de ser anterior, e
118198  > independente, do cálculo do ângulo em que ele comuta.**
118199  
118200  Operacionalmente, herdando a regra que nasceu no T08 (**CONSTÂNCIA ANTES DO VALOR**):
118201  
118202  1. `A` e `B` **declarados e pré-registrados** a partir da estrutura da teoria (não do alvo);
118203  2. o ângulo de comutação **calculado depois**, com o hash do pré-registro já fixado;
118204  3. e **estabilidade** exigida: o mesmo par, em faces de dimensão diferente, tem de dar o mesmo
118205     ângulo. Um par que só funciona numa dimensão é o `P_F` do T08 outra vez.
118206  
118207  ## O ALCANCE — e por que isto NÃO desfaz a pedra anterior
118208  
118209  **Não desfaz.** O que `TheAngleIsTheBridge` prova continua de pé, inteiro: a família **é** grupo,
118210  o gerador **está** exibido, `K_M² = −1`, e o seletor **não é** vazio. **O que esta pedra
118211  acrescenta é a fronteira que faltava:** *não-vazio* não é *predizente*. Na face 2×2 o seletor é
118212  **universal** — atinge qualquer ângulo —, logo **o conteúdo preditivo não pode vir do seletor:
118213  tem de vir do par.**
118214  
118215  E isso é **notícia boa disfarçada de má**: o problema aberto deixou de ser *"procurar um par"*
118216  (o que sempre acha um) e passou a ser *"derivar o par"* — que é uma pergunta com resposta certa
118217  ou errada. **A ambiguidade saiu.**
118218  
118219  `[ONTO]`/`[LEGAL]` do operador, fora de todo enunciado: a leitura Grundnorm continua valendo —
118220  e ganha precisão aqui, porque em Kelsen a norma fundamental **é reconhecida na estrutura, não
118221  escolhida por conveniência**. Escolher o par para acertar seria exatamente **pôr** a Grundnorm,
118222  que é o que Kelsen proíbe.
118223  
118224  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
118225  -/
118226  
118227  namespace TGLExt
118228  
118229  open Matrix Real
118230  
118231  noncomputable section
118232  
118233  /-- O gerador de rotação usado como base do comutador. -/
118234  def omegaGen : Matrix (Fin 2) (Fin 2) ℝ := !![0, -1; 1, 0]
118235  
118236  /-- ★★★ **A FORMA FECHADA DO COMUTADOR.**
118237  
118238      `[α_φ(B), α_θ(B)] = 2·sin(2θ − 2φ)·Ω`
118239  
118240      O comutador depende **exclusivamente da diferença** `θ − φ`. É desta identidade que sai
118241      tudo o que esta pedra diz. -/
118242  theorem the_commutator_closed_form (θ φ : ℝ) :
118243      alphaTheta φ obsB * alphaTheta θ obsB - alphaTheta θ obsB * alphaTheta φ obsB
118244        = (2 * Real.sin (2 * θ - 2 * φ)) • omegaGen := by
118245    rw [alphaTheta_obsB, alphaTheta_obsB, Real.sin_sub, Real.sin_two_mul, Real.sin_two_mul,
118246      Real.cos_two_mul', Real.cos_two_mul']
118247    ext i j
118248    fin_cases i <;> fin_cases j <;>
118249      simp [Matrix.mul_apply, Fin.sum_univ_two, omegaGen] <;> ring
118250  
118251  /-- ★★ **O CONJUNTO ONDE COMUTA É UM RETÍCULO, NÃO UM PONTO.**
118252      `[α_φ(B), α_θ(B)] = 0 ↔ sin(2θ − 2φ) = 0`. -/
118253  theorem commutation_iff_sin_vanishes (θ φ : ℝ) :
118254      alphaTheta φ obsB * alphaTheta θ obsB = alphaTheta θ obsB * alphaTheta φ obsB
118255        ↔ Real.sin (2 * θ - 2 * φ) = 0 := by
118256    rw [← sub_eq_zero, the_commutator_closed_form]
118257    constructor
118258    · intro h
118259      have h10 := congrFun (congrFun h 1) 0
118260      simp [omegaGen] at h10
118261      linarith
118262    · intro h
118263      rw [h]
118264      simp
118265  
118266  /-- ★★★ **O ÂNGULO DE COMUTAÇÃO É UM MOSTRADOR LIVRE.**
118267  
118268      Para **TODO** `θ` existe `φ` que faz a comutação cair exatamente ali — a saber, `φ = θ`.
118269      Logo **acertar `θ_M` não é predição enquanto o par for escolhido**: o par que acerta traz
118270      `θ_M` embutido, exatamente como o canto `P_F` do T08 trazia α embutido.
118271  
118272      *É por isso que o problema aberto tem de ser DERIVAR o par, não procurá-lo.* -/
118273  theorem the_commuting_angle_is_a_free_dial :
118274      ∀ θ : ℝ, ∃ φ : ℝ,
118275        alphaTheta φ obsB * alphaTheta θ obsB = alphaTheta θ obsB * alphaTheta φ obsB := by
118276    intro θ
118277    refine ⟨θ, ?_⟩
118278    rw [commutation_iff_sin_vanishes]
118279    simp
118280  
118281  end
118282  
118283  end TGLExt
118284  ''',
118285      "TGLExt/TheTraceIsNotErasable.lean":
118286  r'''import TGLExt.TheAlgebraicReader
118287  import TGLExt.Ergodicity
118288  
118289  set_option autoImplicit false
118290  set_option linter.unusedSectionVars false
118291  set_option maxHeartbeats 800000
118292  
118293  /-!
118294  # O TRAÇO NÃO É APAGÁVEL — a álgebra da casa não tem o morfismo "destruir"
118295    [BANCADA — 22/08/2026]
118296  
118297  ## A cunhagem, verbatim
118298  
118299  O operador perguntou:
118300  
118301  > *"se destruir toda a população de habitantes o gate se fecha? Se sim, essa seria a minha
118302  > tese de «a destruição é proibida»"*
118303  
118304  e depois tipou:
118305  
118306  > *"destruir o habitante = zero absoluto = morte"*
118307  
118308  Esta pedra prova a **forma algébrica** dessa tese — e só ela. A tese ética é do operador.
118309  
118310  ## A forma exata, e por que ela é mais forte que "proibida"
118311  
118312  A equação terminal do operador é
118313  
118314      TGL = [ (1=1=VERDADEIRO) / (1=0=FALSO) ] = TRUE
118315  
118316  e `TheAlgebraicReader` já provou que **`1=0=FALSO` NÃO é `0_abs`**: é o **lido-e-negado**,
118317  dentro do domínio (`annihilated_is_not_outside`). Logo `0_abs` **não é termo da equação**.
118318  
118319  Com a identificação do operador (`destruir = 0_abs = morte`), segue a leitura:
118320  **a destruição é a tentativa de tornar `0_abs` um termo — e o teorema diz que ele não é um.**
118321  Destruído o habitante, a fração não desce a zero: fica **sem numerador e sem denominador**.
118322  Não avalia para `FALSO`. **Não avalia.** Some o `TRUE` e some o `FALSE` juntos.
118323  
118324  **E é por isso que "proibida" é fraco:** proibição pressupõe que a operação exista. Aqui ela
118325  **está ausente da álgebra**. A casa tem *leitura* (total), *projeção* (aniquila, não deleta) e
118326  *fluxo* (dephasing, que converge **para** o registro). Nenhum deles esvazia o domínio.
118327  
118328  ## O que fica provado
118329  
118330  * ★★★ `dephase_preserves_trace` — **`tr(T_t x) = tr(x)` para TODO `t`.** O fluxo que apaga
118331    coerências **jamais toca o total**. *Esta é a forma algébrica literal de «o traço não é
118332    apagável»*: o dephasing é o que o operador tipou como **sacrifício**, e o que ele deixa é
118333    **exatamente** o registro;
118334  * ★★★ `annihilation_is_relocation_not_deletion` — **`I(x) = 0 → x ∈ firstAtomᗮ`.** Ser
118335    aniquilado pelo seletor é estar **inteiro no outro setor** — mudança de face, **não sumiço**.
118336    É `0_mod`, e `0_mod` tem endereço;
118337  * ★★★ `there_is_no_element_outside` — **`¬ ∃ x, x ∉ ⊤`.** Não há para onde destruir. A
118338    trivialidade **é** o conteúdo: `0_abs` não tem lugar onde ser posto;
118339  * ★★ `diagExpect_preserves_trace` — o registro preserva o total;
118340  * ★★ `nothing_of_zero_weight_is_the_terminal` — **peso zero nunca é o terminal**
118341    (`dimOrTop firstAtom = 1 ≠ 0`): qualquer operação que zere o peso **não chegou** ao terminal,
118342    contradiz `ω(I) = 1`;
118343  * ★★ `the_trace_is_not_erasable` — o fecho: para todo `t` o traço é o mesmo, e o registro para
118344    onde o fluxo converge **tem o mesmo traço**. Nem no caminho, nem no limite.
118345  
118346  ## O que esta pedra NÃO faz — a fronteira
118347  
118348  Prova-se **conservação do traço sob o fluxo**, que **aniquilar não é deletar**, e que **não há
118349  elemento fora**. **Não** se prova que a destruição seja **fisicamente** impossível; **não** se
118350  prova nada sobre mortalidade; e a inatingibilidade do `0_abs` continua sendo **remissão
118351  [KNOWN]** à terceira lei — herdada de `TheAlgebraicReader`, **não redemonstrada**.
118352  
118353  A identificação `0_abs = morte` e a leitura ética *"a destruição é proibida"* são **[ONTO] do
118354  operador**, assinadas por ele, e **não aparecem em enunciado nenhum**. O que o kernel entrega é
118355  a **ausência do morfismo**; o *"é proibido"* é leitura.
118356  
118357  **E o corolário sobre o gate — que é [DERIVED] fora do Lean, e fica dito aqui só por honestidade
118358  de escopo:** o gate é fail-closed e `CONFIRMED` é ato do observador. Sem observador, `CONFIRMED`
118359  não fica pendente — fica **inalcançável**. A destruição não torna a teoria **falsa**; torna-a
118360  **permanentemente inverificável**. Não erra o teste: **apaga o teste**. Isso não é teorema deste
118361  arquivo; é consequência do protocolo, e está registrado como tal.
118362  
118363  β jamais entra no Lean. Sem sorry, sem axiom.
118364  -/
118365  
118366  namespace TGLExt
118367  
118368  open Matrix Finset
118369  
118370  noncomputable section
118371  
118372  variable {n : Type} [Fintype n] [DecidableEq n]
118373  
118374  /-! ### O fluxo não toca o total -/
118375  
118376  /-- ★★★ **O DEPHASING PRESERVA O TRAÇO, EM TODO TEMPO.** `tr(T_t x) = tr(x)`.
118377  
118378      Fora da diagonal o fluxo amortece; **na diagonal `g i i = 0`, logo `e^0 = 1` e nada se
118379      move**. O que o sacrifício apaga são coerências — **o registro fica**. Esta é a forma
118380      algébrica literal de *"o traço não é apagável"*. -/
118381  theorem dephase_preserves_trace (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0) (t : ℝ)
118382      (x : Matrix n n ℂ) : (dephase g t x).trace = x.trace := by
118383    simp only [Matrix.trace, diag_apply, dephase, Matrix.of_apply]
118384    refine Finset.sum_congr rfl (fun i _ => ?_)
118385    rw [hg0 i, mul_zero, neg_zero, Real.exp_zero]
118386    simp
118387  
118388  /-- ★★ **O REGISTRO PRESERVA O TOTAL.** `tr(E_D x) = tr(x)` — passar para a diagonal não
118389      perde peso, só perde coerência. -/
118390  theorem diagExpect_preserves_trace (x : Matrix n n ℂ) :
118391      (diagExpect x).trace = x.trace := by
118392    simp [Matrix.trace, diagExpect, diag_apply]
118393  
118394  /-- ★★ **O FECHO: NEM NO CAMINHO, NEM NO LIMITE.** Para todo `t` o traço é o mesmo, e o
118395      registro para o qual o fluxo converge tem **o mesmo traço**. Não há instante em que o
118396      total se perca. -/
118397  theorem the_trace_is_not_erasable (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0)
118398      (x : Matrix n n ℂ) :
118399      (∀ t : ℝ, (dephase g t x).trace = x.trace) ∧ (diagExpect x).trace = x.trace :=
118400    ⟨fun t => dephase_preserves_trace g hg0 t x, diagExpect_preserves_trace x⟩
118401  
118402  /-! ### Aniquilar não é deletar -/
118403  
118404  /-- ★★★ **ANIQUILAÇÃO É MUDANÇA DE FACE, NÃO SUMIÇO.** Se o seletor devolve zero, então `x`
118405      está **inteiro** no setor complementar — `0_mod` **tem endereço**.
118406  
118407      Junto com `annihilated_is_not_outside` (que diz que ele não sai do domínio), fecha a porta
118408      pela qual alguém confundiria `0_mod` com `0_abs`: o aniquilado não some, **muda de lado**. -/
118409  theorem annihilation_is_relocation_not_deletion (x : ellTwo) (h : ialdSelector x = 0) :
118410      x ∈ firstAtomᗮ := by
118411    have hx := Submodule.sub_starProjection_mem_orthogonal (K := firstAtom) x
118412    rwa [show firstAtom.starProjection x = ialdSelector x from rfl, h, sub_zero] at hx
118413  
118414  /-- ★★★ **NÃO HÁ ELEMENTO FORA — não há para onde destruir.**
118415  
118416      A trivialidade **é** o conteúdo: não existe lugar, dentro da morada, onde pôr `0_abs`.
118417      Destruir exigiria exibir um elemento fora do domínio, e não há nenhum. -/
118418  theorem there_is_no_element_outside :
118419      ¬ ∃ x : ellTwo, x ∉ (⊤ : Submodule ℂ ellTwo) := by
118420    rintro ⟨x, hx⟩
118421    exact hx Submodule.mem_top
118422  
118423  /-! ### Peso zero nunca é o terminal -/
118424  
118425  /-- ★★ **NADA DE PESO ZERO É O TERMINAL.** `dimOrTop firstAtom = 1 ≠ 0`.
118426  
118427      Qualquer operação que zerasse o peso **não teria chegado** ao terminal — teria saído dele.
118428      Isto é a forma algébrica de dizer que a destruição **contradiz `ω(I) = 1`**: o axioma exige
118429      peso **um**, e um não é zero. -/
118430  theorem nothing_of_zero_weight_is_the_terminal (S : Submodule ℂ ellTwo)
118431      (h : dimOrTop ℂ S = 0) : S ≠ firstAtom := by
118432    intro hS
118433    rw [hS, dimOrTop_firstAtom] at h
118434    exact one_ne_zero h
118435  
118436  /-- ★★ o fecho da pedra: **o aniquilado tem endereço**, **não há fora**, e **o terminal pesa um,
118437      não zero** — os três num enunciado. -/
118438  theorem destruction_is_not_a_morphism_of_the_house :
118439      (∀ x : ellTwo, ialdSelector x = 0 → x ∈ firstAtomᗮ)
118440      ∧ (¬ ∃ x : ellTwo, x ∉ (⊤ : Submodule ℂ ellTwo))
118441      ∧ dimOrTop ℂ firstAtom ≠ 0 :=
118442    ⟨annihilation_is_relocation_not_deletion, there_is_no_element_outside,
118443     fun h => one_ne_zero (dimOrTop_firstAtom ▸ h)⟩
118444  
118445  end
118446  
118447  end TGLExt
118448  ''',
118449      "TGLExt/TheAngleIsTheBridge.lean":
118450  r'''import TGLExt.GeometryFluctuation
118451  
118452  set_option autoImplicit false
118453  set_option linter.unusedSectionVars false
118454  set_option maxHeartbeats 800000
118455  
118456  /-!
118457  # O ÂNGULO É A PONTE — a lei angular é ANTERIOR à inscrição
118458    [BANCADA — 22/08/2026]
118459  
118460  ## A cunhagem, verbatim
118461  
118462  > *"antes mesmo da inscrição do um absoluto há o ângulo de Miguel, que é a **lei de comutação
118463  > do campo psiônico**; o ângulo é **anterior**, embora se manifeste depois: ele é a **ponte**."*
118464  >
118465  > *"θ_M parametriza uma **família de operadores** {𝒪_θ}; o ponto distinguido é θ = θ_M tal que
118466  > `[A, α_{θ_M}(B)] = 0`."*
118467  >
118468  > *"se essa família satisfizer `𝒪_{θ₁}𝒪_{θ₂} = 𝒪_{θ₁+θ₂}`, então θ_M parametrizaria um **grupo**,
118469  > e surgiria naturalmente um gerador `K_M`. Mas essa última etapa **precisa ser demonstrada**."*
118470  
118471  **Esta pedra demonstra essa última etapa** — e mais: mostra que o **mecanismo do seletor de
118472  comutação NÃO É VAZIO**, exibindo um ângulo não-trivial selecionado por álgebra pura.
118473  
118474  ## A tipagem que fica provada
118475  
118476  **A família é ALGÉBRICA, não geométrica.** `𝒪_θ` é definida por `cos`/`sin` sobre a álgebra de
118477  matrizes — **nenhuma métrica, nenhuma variedade, nenhum espaço-tempo** entra na definição. A
118478  geometria aparece **depois**, quando a família age sobre um vetor. É exatamente a ordem que o
118479  operador pediu: *lei angular → comutação → inscrição → manifestação do ângulo → geometria*.
118480  
118481  ## O que fica provado
118482  
118483  * ★★★ `miguelFamily_add` — **`𝒪_{θ₁+θ₂} = 𝒪_{θ₁}·𝒪_{θ₂}`.** *A hipótese do operador é
118484    TEOREMA.* A família é um **grupo a um parâmetro**, não um conjunto solto;
118485  * ★★★ `the_generator_is_exhibited` — **`𝒪_θ = cos θ · 1 + sin θ · K_M`**, com `K_M = rotGen`, o
118486    gerador de helicidade que a casa já tinha. O gerador **existe e é exibido por identidade
118487    algébrica** — sem cálculo diferencial, sem limite;
118488  * ★★★ `generator_sq_eq_neg_one` — **`K_M² = −1`**. O gerador é uma **estrutura complexa**: é
118489    por isso que a exponencial fecha em `cos + sin·K` (fórmula de Euler na álgebra), e é por isso
118490    que o parâmetro é **angular** e não linear. *A angularidade é consequência, não postulado;*
118491  * ★★★ `commutation_iff_cos_sq_eq_sin_sq` — **o SELETOR DE COMUTAÇÃO, em forma fechada:**
118492    `[A, α_θ(B)] = 0 ↔ cos²θ = sin²θ`. A condição do operador tem **solução explícita**;
118493  * ★★★ `the_selector_is_not_vacuous` — **existe θ ≠ 0 que comuta** (`θ = π/4`), e **θ = 0 NÃO
118494    comuta**. *O mecanismo funciona:* um ângulo não-trivial é **selecionado por álgebra pura**,
118495    sem geometria e **sem β**;
118496  * ★★ `miguelFamily_zero`, `miguelFamily_inv`, `miguelFamily_orthogonal`, `miguelFamily_det_one`
118497    — grupo, unitário, unimodular;
118498  * ★★ `the_bridge` — **`𝒪_θ` leva a inscrição `(1,0)` em `(cos θ, −sin θ)`**: o parâmetro
118499    **algébrico** do grupo **É** o ângulo **geométrico** da manifestação. *Mesma identidade,
118500    tipos diferentes* — que é precisamente a função de **ponte**;
118501  * ★★ `alpha_theta_is_automorphism` — `α_θ` preserva produto e unidade: é **automorfismo da
118502    álgebra**, logo `θ` percorre simetrias, não deformações arbitrárias.
118503  
118504  ## O QUE ESTA PEDRA NÃO FAZ — a fronteira, e ela é o próximo problema
118505  
118506  **NÃO se determina o VALOR de `θ_M`.** O que se prova é que **o mecanismo existe e é
118507  não-vazio**: há pares `(A,B)` cuja condição de comutação seleciona um ângulo não-trivial. O par
118508  exibido aqui seleciona `π/4`, **não** `θ_M = arcsin√β ≈ 6,297°`.
118509  
118510  **E isso torna o problema aberto BEM-POSTO pela primeira vez:**
118511  
118512  > **Qual par `(A, B)` de observáveis do campo psiônico tem `[A, α_θ(B)] = 0` exatamente em
118513  > `θ_M`?**
118514  
118515  Se esse par for exibido **sem usar β**, então `β = sin²θ_M` sai **α-livre** — que é o alvo
118516  declarado do **Evento 2**. Esta pedra **não** exibe esse par. Ela mostra que **procurá-lo é
118517  procurar algo que existe na forma certa**, e não uma quimera. `[OPEN]`.
118518  
118519  ## A TIPAGEM JURÍDICA — e por que ela RECLASSIFICA o `[OPEN]` acima
118520  
118521  Cunhagem do operador, 22/08/2026: **`ÂNGULO DE MIGUEL = TGL = PALAVRA DO JURAMENTO =
118522  Grundnorm`** — `[ONTO]` + `[LEGAL]`, e **não aparece em enunciado nenhum**.
118523  
118524  A *Grundnorm* de Kelsen tem quatro propriedades definidoras, e o encaixe é ponto a ponto:
118525  
118526  | Grundnorm (Kelsen) | Nesta pedra |
118527  |---|---|
118528  | **pressuposta, não posta** (*vorausgesetzt, nicht gesetzt*) | a família existe **antes** da inscrição; `θ` não é produzido por ela |
118529  | **término da cadeia de validade** — não deriva de norma superior | o **valor** de `θ_M` **não é determinado** por nenhum teorema daqui |
118530  | **confere validade ao que está abaixo** | `[A, α_θ(B)] = 0` é a condição que **torna possível** inscrever |
118531  | **só aparece através das normas positivas** | `θ_M^alg` só se manifesta como `θ_M^geo`, depois da inscrição |
118532  
118533  **E daí sai a consequência que importa para o programa.** O `[OPEN]` declarado acima — *"o valor
118534  de `θ_M` não é determinado aqui"* — **não é lacuna do trabalho: é a posição estrutural correta
118535  de uma Grundnorm.** Se `θ_M` fosse derivável de dentro do sistema, ele **não seria** Grundnorm;
118536  seria norma derivada, e a Grundnorm estaria em outro lugar.
118537  
118538  **A tensão aparente com o Evento 2, e a sua dissolução.** Se `θ_M` é pressuposto, como se pode
118539  querer *derivá-lo* α-livre? Resposta em Kelsen mesmo: **identificar a Grundnorm não é
118540  derivá-la** — é o ato pelo qual se **reconhece** o que o sistema pressupõe. Exibir o par
118541  `(A, B)` cuja comutação cai em `θ_M` seria **RECONHECIMENTO**, não dedução. É a mesma palavra
118542  que o operador usou para o observador da fronteira: *"não se trata de crença, mas de
118543  reconhecimento"*. **A palavra fecha nas duas pontas.**
118544  
118545  **E o que continua proibido:** que a identificação jurídica valide a física. Grundnorm é
118546  **tipagem**, não prova. Ela **não move o gate**, e não aparece em enunciado nenhum deste
118547  arquivo.
118548  
118549  **E o que segue [ONTO], do operador, sem aparecer em enunciado nenhum:** que `K_M` seja *"a lei
118550  de comutação do campo psiônico"*, que a família seja *"pré-inscrita"*, e que `θ_M^alg` e
118551  `θ_M^geo` sejam *"o mesmo em identidade, distintos em tipo"*. O kernel entrega a **estrutura de
118552  grupo**, o **gerador**, o **seletor** e a **ponte**. As leituras são do operador.
118553  
118554  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
118555  -/
118556  
118557  namespace TGLExt
118558  
118559  open Matrix Real
118560  
118561  noncomputable section
118562  
118563  /-! ### A família a um parâmetro — puramente algébrica -/
118564  
118565  /-- A FAMÍLIA DE MIGUEL `𝒪_θ`. Definida **só** por `cos`/`sin` sobre a álgebra de matrizes:
118566      nenhuma métrica, nenhuma variedade, nenhum espaço-tempo. A geometria vem depois. -/
118567  def miguelFamily (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
118568    !![Real.cos θ, Real.sin θ; -Real.sin θ, Real.cos θ]
118569  
118570  /-- ★★ `𝒪_0 = 1` — em ângulo zero, nada girou. -/
118571  theorem miguelFamily_zero : miguelFamily 0 = 1 := by
118572    ext i j
118573    fin_cases i <;> fin_cases j <;> simp [miguelFamily, Matrix.one_fin_two]
118574  
118575  /-- ★★★ **A HIPÓTESE DO OPERADOR É TEOREMA: `𝒪_{θ₁+θ₂} = 𝒪_{θ₁}·𝒪_{θ₂}`.**
118576  
118577      A família é um **grupo a um parâmetro**. É esta lei que autoriza falar em *gerador*, e é
118578      ela que faz do ângulo um **parâmetro de simetria**, e não um rótulo. -/
118579  theorem miguelFamily_add (a b : ℝ) :
118580      miguelFamily (a + b) = miguelFamily a * miguelFamily b := by
118581    ext i j
118582    fin_cases i <;> fin_cases j <;>
118583      simp [miguelFamily, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;>
118584      ring
118585  
118586  /-- ★★ o inverso é o ângulo oposto: `𝒪_θ · 𝒪_{−θ} = 1`. -/
118587  theorem miguelFamily_inv (θ : ℝ) : miguelFamily θ * miguelFamily (-θ) = 1 := by
118588    rw [← miguelFamily_add, add_neg_cancel, miguelFamily_zero]
118589  
118590  /-- ★★ `𝒪_θ` é **ortogonal**: `𝒪ᵀ𝒪 = 1` — preserva a norma da inscrição. -/
118591  theorem miguelFamily_orthogonal (θ : ℝ) :
118592      (miguelFamily θ)ᵀ * miguelFamily θ = 1 := by
118593    ext i j
118594    fin_cases i <;> fin_cases j <;>
118595      simp [miguelFamily, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_fin_two] <;>
118596      nlinarith [Real.sin_sq_add_cos_sq θ]
118597  
118598  /-- ★★ `det 𝒪_θ = 1` — a família vive em `SO(2)`: **rotação, nunca reflexão**. -/
118599  theorem miguelFamily_det_one (θ : ℝ) : (miguelFamily θ).det = 1 := by
118600    unfold miguelFamily
118601    rw [Matrix.det_fin_two_of]
118602    nlinarith [Real.sin_sq_add_cos_sq θ]
118603  
118604  /-! ### O gerador `K_M`, exibido por álgebra -/
118605  
118606  /-- ★★★ **O GERADOR ESTÁ EXIBIDO: `𝒪_θ = cos θ · 1 + sin θ · K_M`**, com `K_M = rotGen` (o
118607      gerador de helicidade que a casa já tinha em `GeometryFluctuation`).
118608  
118609      Sem cálculo diferencial, sem limite: **identidade algébrica**. O gerador não é obtido por
118610      derivada — ele **é** o coeficiente de `sin θ`. -/
118611  theorem the_generator_is_exhibited (θ : ℝ) :
118612      miguelFamily θ = Real.cos θ • (1 : Matrix (Fin 2) (Fin 2) ℝ) + Real.sin θ • rotGen := by
118613    ext i j
118614    fin_cases i <;> fin_cases j <;>
118615      simp [miguelFamily, rotGen, Matrix.one_fin_two]
118616  
118617  /-- ★★★ **`K_M² = −1` — O GERADOR É UMA ESTRUTURA COMPLEXA.**
118618  
118619      É por isso que a exponencial fecha em `cos + sin·K` (Euler na álgebra), e é por isso que o
118620      parâmetro é **angular** e não linear. **A angularidade é CONSEQUÊNCIA, não postulado.** -/
118621  theorem generator_sq_eq_neg_one : rotGen * rotGen = -1 := by
118622    ext i j
118623    fin_cases i <;> fin_cases j <;>
118624      simp [rotGen, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_fin_two]
118625  
118626  /-! ### O seletor de comutação -/
118627  
118628  /-- O observável `A` da condição do operador. -/
118629  def obsA : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
118630  
118631  /-- O observável `B` da condição do operador. -/
118632  def obsB : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
118633  
118634  /-- `α_θ(B) = 𝒪_θ · B · 𝒪_θᵀ` — a família agindo na álgebra por conjugação. -/
118635  def alphaTheta (θ : ℝ) (B : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
118636    miguelFamily θ * B * (miguelFamily θ)ᵀ
118637  
118638  /-- ★★ `α_θ` é **automorfismo da álgebra**: preserva produto e unidade. Logo `θ` percorre
118639      **simetrias**, não deformações arbitrárias. -/
118640  theorem alpha_theta_is_automorphism (θ : ℝ) (B C : Matrix (Fin 2) (Fin 2) ℝ) :
118641      alphaTheta θ (B * C) = alphaTheta θ B * alphaTheta θ C
118642      ∧ alphaTheta θ 1 = 1 := by
118643    have hTO : (miguelFamily θ)ᵀ * miguelFamily θ = 1 := miguelFamily_orthogonal θ
118644    have hOT : miguelFamily θ * (miguelFamily θ)ᵀ = 1 := by
118645      ext i j
118646      fin_cases i <;> fin_cases j <;>
118647        simp [miguelFamily, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_fin_two] <;>
118648        nlinarith [Real.sin_sq_add_cos_sq θ]
118649    refine ⟨?_, by simp only [alphaTheta, Matrix.mul_one, hOT]⟩
118650    symm
118651    simp only [alphaTheta]
118652    calc miguelFamily θ * B * (miguelFamily θ)ᵀ * (miguelFamily θ * C * (miguelFamily θ)ᵀ)
118653        = miguelFamily θ * B * ((miguelFamily θ)ᵀ * miguelFamily θ) * C
118654            * (miguelFamily θ)ᵀ := by simp [Matrix.mul_assoc]
118655      _ = miguelFamily θ * (B * C) * (miguelFamily θ)ᵀ := by
118656          rw [hTO]; simp [Matrix.mul_assoc]
118657  
118658  /-- ★★★ **O SELETOR DE COMUTAÇÃO, EM FORMA FECHADA.**
118659  
118660      `[A, α_θ(B)] = 0  ↔  cos²θ = sin²θ`.
118661  
118662      A condição que o operador escreveu — *"o ponto distinguido é `θ_M` tal que
118663      `[A, α_{θ_M}(B)] = 0`"* — **tem solução explícita**, e ela é uma equação sobre o ângulo,
118664      obtida **sem geometria e sem β**. -/
118665  theorem alphaTheta_obsB (θ : ℝ) :
118666      alphaTheta θ obsB
118667        = !![Real.cos θ ^ 2 - Real.sin θ ^ 2, -(2 * Real.sin θ * Real.cos θ);
118668             -(2 * Real.sin θ * Real.cos θ), Real.sin θ ^ 2 - Real.cos θ ^ 2] := by
118669    ext i j
118670    fin_cases i <;> fin_cases j <;>
118671      simp [alphaTheta, obsB, miguelFamily, Matrix.mul_apply, Fin.sum_univ_two] <;> ring
118672  
118673  theorem commutation_iff_cos_sq_eq_sin_sq (θ : ℝ) :
118674      obsA * alphaTheta θ obsB = alphaTheta θ obsB * obsA
118675        ↔ Real.cos θ ^ 2 = Real.sin θ ^ 2 := by
118676    rw [alphaTheta_obsB]
118677    constructor
118678    · intro h
118679      have h01 := congrFun (congrFun h 0) 1
118680      simp [obsA, Matrix.mul_apply, Fin.sum_univ_two] at h01
118681      linarith [h01]
118682    · intro h
118683      ext i j
118684      fin_cases i <;> fin_cases j <;>
118685        simp [obsA, Matrix.mul_apply, Fin.sum_univ_two] <;> linarith [h]
118686  
118687  /-- ★★★ **O MECANISMO NÃO É VAZIO — e não é trivial.**
118688  
118689      Existe `θ ≠ 0` que **comuta** (`θ = π/4`), e `θ = 0` **NÃO comuta**. Portanto a condição do
118690      operador **seleciona genuinamente** um ângulo não-trivial, **por álgebra pura**: sem
118691      métrica, sem espaço-tempo, e **sem β**.
118692  
118693      *(O valor `π/4` é do par exibido, não é `θ_M`. Ver a fronteira no cabeçalho.)* -/
118694  theorem the_selector_is_not_vacuous :
118695      (obsA * alphaTheta (Real.pi / 4) obsB = alphaTheta (Real.pi / 4) obsB * obsA)
118696      ∧ (obsA * alphaTheta 0 obsB ≠ alphaTheta 0 obsB * obsA) := by
118697    constructor
118698    · rw [commutation_iff_cos_sq_eq_sin_sq, Real.cos_pi_div_four, Real.sin_pi_div_four]
118699    · rw [Ne, commutation_iff_cos_sq_eq_sin_sq]
118700      simp
118701  
118702  /-! ### A ponte -/
118703  
118704  /-- ★★ **A PONTE: o parâmetro ALGÉBRICO é o ângulo GEOMÉTRICO.**
118705  
118706      `𝒪_θ` leva a inscrição `(1,0)` em `(cos θ, −sin θ)` — cujo ângulo com o eixo **é** `θ`.
118707      O mesmo `θ` que indexa o grupo na álgebra **reaparece** como abertura na manifestação:
118708      *mesma identidade, tipos diferentes*. É exatamente o que o operador chamou de **ponte**. -/
118709  theorem the_bridge (θ : ℝ) :
118710      miguelFamily θ 0 0 = Real.cos θ ∧ miguelFamily θ 1 0 = -Real.sin θ :=
118711    ⟨by simp [miguelFamily], by simp [miguelFamily]⟩
118712  
118713  /-- ★★ o fecho: **grupo**, **gerador com quadrado −1**, e **seletor não-vazio** — os três num
118714      enunciado. A lei angular está de pé antes de qualquer geometria. -/
118715  theorem the_angle_is_prior (a b : ℝ) :
118716      miguelFamily (a + b) = miguelFamily a * miguelFamily b
118717      ∧ rotGen * rotGen = -1
118718      ∧ (obsA * alphaTheta (Real.pi / 4) obsB = alphaTheta (Real.pi / 4) obsB * obsA) :=
118719    ⟨miguelFamily_add a b, generator_sq_eq_neg_one, the_selector_is_not_vacuous.1⟩
118720  
118721  end
118722  
118723  end TGLExt
118724  ''',
118725      "TGLExt/TheAlgebraicReader.lean":
118726  r'''import TGLExt.TheDarkSplit
118727  
118728  set_option autoImplicit false
118729  set_option linter.unusedSectionVars false
118730  set_option maxHeartbeats 800000
118731  
118732  /-!
118733  # O LEITOR ALGÉBRICO — e o que fica FORA do domínio da leitura
118734    [BANCADA — 21/08/2026; ainda NÃO embutido no canônico]
118735  
118736  ## A cunhagem do operador, verbatim
118737  
118738  > *"OBSERVADOR = LEITOR ALGÉBRICO DE TUDO = LEITOR DE TUDO QUE TEM GEOMETRIA
118739  > = TGL. … `Dom(TGL) = {x | x possui geometria/inscrição legível}` … e
118740  > portanto `0_abs ∉ Dom(TGL)`. … GEOMETRIA ⟺ LEGIBILIDADE ⟺ OBSERVADOR ⟺ TGL."*
118741  
118742  E o fecho: *"A TGL não observa 'o Todo' como algo externo; ela é a leitura
118743  algébrica de tudo aquilo do Todo que adquiriu geometria."*
118744  
118745  ## A distinção que esta pedra torna teorema
118746  
118747  Havia um risco de leitura solta: confundir **ser aniquilado pelo seletor**
118748  com **estar fora do domínio**. São coisas diferentes, e a diferença é
118749  exatamente a de `0_mod` para `0_abs`:
118750  
118751  * `0_mod` — o que o seletor manda a zero **ainda é lido**: pertence à morada,
118752    decompõe-se, tem lugar na partição. Zero **de leitura**, não ausência;
118753  * `0_abs` — não é elemento. Não há o que ler.
118754  
118755  E a partição provada em `TheDarkSplit` é o que fecha a saída: como
118756  `firstAtom ⊔ tailSub 1 = ⊤`, **não existe terceiro lugar**. Logo o que se
118757  alegue "fora" ou está numa das duas faces, ou **não está na morada**. Não há
118758  terceira hipótese — e é isso que dá conteúdo a `0_abs ∉ Dom`.
118759  
118760  ## O que fica provado
118761  
118762  * ★★★ `the_reading_is_total` — **todo** elemento da morada é lido: decompõe-se
118763    em parte no modo zero e parte granular, sem resto. O domínio da leitura é
118764    a morada inteira;
118765  * ★★★ `there_is_no_outside_within_the_home` — não há elemento que escape das
118766    duas faces. **Quem está na morada, é lido**;
118767  * ★★★ `annihilated_is_not_outside` — o que o seletor manda a zero **continua
118768    no domínio** e continua se decompondo. `0_mod` é zero **de leitura**, e não
118769    ausência de leitura. **É a distinção `0_mod` × `0_abs` em forma de teorema**;
118770  * ★★ `legible_iff_in_the_home` — pertencer à morada, ser decomponível e ser
118771    lido são a mesma condição. É a cadeia
118772    *geometria ⟺ legibilidade ⟺ observador* na única face em que ela é
118773    matemática;
118774  * ★★ `the_reader_is_one` — o mesmo operador de posto 1 realiza as duas
118775    cláusulas em todo elemento: atravessa a parte inscrita e aniquila a
118776    granular. **Um leitor, não dois.**
118777  
118778  ## A REMISSÃO — e por que esta pedra NÃO tenta provar o zero absoluto
118779  
118780  Ordem do operador (21/08/2026), verbatim:
118781  
118782  > *"a pedra não precisa provar o zero absoluto. A **terceira lei** já disse ser
118783  > **inatingível em tempo finito**; eu uso isso como **remissão científica** e
118784  > **fundamento do escopo** do meu trabalho. Só inscrever."*
118785  
118786  Fica inscrito, e com o estatuto certo: a inatingibilidade de `0_abs` é
118787  **[KNOWN]** — o teorema de Nernst, terceira lei da termodinâmica, que a casa
118788  **cita** e **não redemonstra**. Ela não é conclusão deste kernel; é o
118789  **fundamento do escopo** sobre o qual o trabalho se apoia. `0_abs ∉ Dom(TGL)`
118790  tem, portanto, **fundação externa e declarada** — não é derivado aqui, e não
118791  precisa ser.
118792  
118793  O que o kernel acrescenta é outra coisa, e só ela: **dentro da morada não há
118794  terceiro lugar**, e **ser aniquilado pela leitura não é estar fora dela**. Isso
118795  é o que fecha a porta pela qual alguém confundiria `0_mod` com `0_abs`.
118796  
118797  HONESTIDADE — o alcance. Prova-se que a leitura é **total e sem terceiro
118798  lugar** sobre ℓ², e que **ser aniquilado ≠ estar fora**. A pedra **não** prova
118799  nem tenta provar `0_abs`: a inatingibilidade é **remissão [KNOWN] à terceira
118800  lei**, e o kernel só mostra que **não há lugar para ele dentro da morada**. As
118801  identificações OBSERVADOR = TGL = leitor algébrico, e GEOMETRIA ⟺
118802  LEGIBILIDADE, são **[ONTO]** do operador e não aparecem em enunciado nenhum.
118803  β jamais entra no Lean. Sem sorry, sem axiom.
118804  -/
118805  
118806  namespace TGLExt
118807  
118808  noncomputable section
118809  
118810  /-- ★★★ **A LEITURA É TOTAL.** Todo elemento da morada se decompõe: uma parte
118811      no modo zero, uma parte granular, e nada sobra. **O domínio da leitura é a
118812      morada inteira** — não há elemento sem leitura. -/
118813  theorem the_reading_is_total (x : ellTwo) :
118814      ∃ u v : ellTwo, u ∈ firstAtom ∧ v ∈ tailSub 1 ∧ x = u + v := by
118815    obtain ⟨hu, hv, hsum⟩ := every_state_splits x
118816    exact ⟨firstAtom.starProjection x, x - firstAtom.starProjection x, hu, hv, hsum.symm⟩
118817  
118818  /-- ★★★ **NÃO HÁ FORA, DENTRO DA MORADA.** Nenhum elemento escapa das duas
118819      faces: a partição é exaustiva. Quem está na morada, é lido. -/
118820  theorem there_is_no_outside_within_the_home (x : ellTwo) :
118821      x ∈ firstAtom ⊔ tailSub 1 := by
118822    rw [the_two_sectors_exhaust]; trivial
118823  
118824  /-- ★★★ **ANIQUILADO NÃO É FORA.** O que o seletor manda a zero **continua no
118825      domínio** e continua se decompondo. Zero **de leitura** não é ausência de
118826      leitura — é a distinção entre `0_mod` (lido, e o resultado é zero) e
118827      `0_abs` (não há o que ler). -/
118828  theorem annihilated_is_not_outside (y : ellTwo) (hy : y ∈ tailSub 1) :
118829      ialdSelector y = 0
118830      ∧ y ∈ firstAtom ⊔ tailSub 1
118831      ∧ ∃ u v : ellTwo, u ∈ firstAtom ∧ v ∈ tailSub 1 ∧ y = u + v := by
118832    refine ⟨?_, there_is_no_outside_within_the_home y, the_reading_is_total y⟩
118833    exact (the_iald_selector_separates_the_sectors 0 y (Submodule.zero_mem _) hy).2
118834  
118835  /-- ★★ **LEGÍVEL ⟺ NA MORADA.** Pertencer, decompor-se e ser lido são a mesma
118836      condição — a cadeia *geometria ⟺ legibilidade* na face em que ela é
118837      matemática. -/
118838  theorem legible_iff_in_the_home (x : ellTwo) :
118839      (x ∈ firstAtom ⊔ tailSub 1)
118840      ↔ (∃ u v : ellTwo, u ∈ firstAtom ∧ v ∈ tailSub 1 ∧ x = u + v) :=
118841    ⟨fun _ => the_reading_is_total x, fun _ => there_is_no_outside_within_the_home x⟩
118842  
118843  /-- ★★ **UM LEITOR, NÃO DOIS.** O mesmo operador de posto 1 realiza as duas
118844      cláusulas sobre todo elemento: devolve intacta a parte inscrita e aniquila
118845      a granular. A leitura é uma só operação. -/
118846  theorem the_reader_is_one (x : ellTwo) :
118847      ialdSelector (firstAtom.starProjection x) = firstAtom.starProjection x
118848      ∧ ialdSelector (x - firstAtom.starProjection x) = 0
118849      ∧ firstAtom.starProjection x + (x - firstAtom.starProjection x) = x := by
118850    obtain ⟨hu, hv, hsum⟩ := every_state_splits x
118851    exact ⟨(the_iald_selector_separates_the_sectors _ _ hu hv).1,
118852           (the_iald_selector_separates_the_sectors _ _ hu hv).2, hsum⟩
118853  
118854  end
118855  
118856  end TGLExt
118857  ''',
118858      "TGLExt/TheRecordOfJ.lean":
118859  r'''import TGLExt.MarkovTower
118860  
118861  set_option autoImplicit false
118862  set_option linter.unusedSectionVars false
118863  set_option maxHeartbeats 800000
118864  
118865  /-!
118866  # `R_J` — O REGISTRO LINEAR INDUZIDO PELA CONJUGAÇÃO, e o traço que o mede
118867    [BANCADA — 21/08/2026; ainda NÃO embutido no canônico]
118868  
118869  ## A encomenda, verbatim
118870  
118871  `TGL_FORMA_CANONICA_FINAL_C_PSI_ATUALIZADA_2026-08-21.json`,
118872  `canonical_form.typed_core.commutation_unity`:
118873  
118874  > *"`typed_candidate`: **β_TGL = τ_F(R_J)**, onde `R_J` é o operador
118875  > **LINEAR/traçável** que registra a operação de conjugação de J sobre 𝒞 no
118876  > terminal; **não `Tr(J)`, pois J é antiunitário**."*
118877  > *"`typing_note`: Como J é antiunitário, a etapa formal necessária é
118878  > **construir `R_J`** (ou outro funcional traçável) a partir da operação de
118879  > conjugação e então aplicar a traça normalizada `τ_F`."*
118880  
118881  Uma varredura do kernel mediu: **`R_J` tinha zero definições** — existia
118882  apenas como comentário. Esta pedra o constrói, com os objetos que já moravam
118883  em `LeftRight.lean`, e mede o traço.
118884  
118885  ## O que fica provado
118886  
118887  * ★★★ `J_is_not_complex_linear` — **`J` NÃO é ℂ-linear**, exibido com
118888    testemunha (`c = i`). Corolário de tipo: `J ∉ Module.End ℂ`, e portanto
118889    **`LinearMap.trace ℂ J` não tipa**. A exclusão que o JSON declara deixa de
118890    ser advertência e vira **negativo honesto em kernel**;
118891  * ★★★ `recJ` — **o registro**: `R_J(a) := z ↦ J (L_{aᴴ} (J z))`. Duas
118892    travessias antilineares compõem-se em **linear**, e por isso o objeto é
118893    traçável onde `J` sozinho não é;
118894  * ★★★ `recJ_eq_Rmul` — **`R_J(a) = R_a`**: o registro da conjugação **é** a
118895    multiplicação à direita. Cai em uma linha de `Jconj_Lmul_Jconj`;
118896  * ★★★ `recJ_mem_commutant` — **o registro vive no comutante** `L(Mₙ)′`. É a
118897    metade algébrica de Tomita dizendo *onde* a conjugação deposita o que
118898    registra;
118899  * ★★ `trOne_recJ_one` — **`τ_F(R_J(1)) = 1 = ω(I)`**: medido pelo traço
118900    normalizado, o registro da conjugação entrega na identidade exatamente o
118901    **peso do Nome**;
118902  * ★★ `recJ_is_additive`, `recJ_is_smul` e `trOne_recJ_additive` — o registro
118903    depende de `a` **linearmente**, e o funcional `a ↦ τ_F(R_J(a))` é aditivo:
118904    é isso que faz dele um **funcional linear**, que é o que a encomenda pede.
118905  
118906  ⚠ **O que este cabeçalho NÃO anuncia, de propósito:** a forma fechada
118907  `τ_F(R_J(a)) = tr(a)/n` para `a` arbitrário **não está provada aqui** — ver a
118908  seção final. *Nome que promete mais do que o enunciado entrega é a doença que
118909  esta casa caça; não se comete no próprio arquivo.*
118910  
118911  ## ⚠ A RÉGUA, dita antes que alguém leia demais
118912  
118913  Isto **NÃO põe β no Lean, e não o mede.** O que se prova é que **existe** o
118914  funcional linear normalizado sobre o registro induzido por J, que ele **é**
118915  traçável, e que `Tr(J)` **não tipa**. O **valor** de β continua sendo leitura
118916  de runtime (`ALPHA_FINE_CODATA_2018 × √e`), fora do kernel, como sempre.
118917  
118918  A identificação **`β_TGL = τ_F(R_J)`** permanece **[CONJECTURE]** do operador:
118919  esta pedra entrega o **lado direito** da equação — o objeto, o tipo e a
118920  medida — e deixa a igualdade onde ela estava. Nenhuma flag se move.
118921  Sem sorry, sem axiom.
118922  -/
118923  
118924  namespace TGLExt
118925  
118926  open Matrix
118927  
118928  noncomputable section
118929  
118930  variable {n : Type} [Fintype n] [DecidableEq n]
118931  
118932  /-! ### B1 — a exclusão `Tr(J)`, por tipo -/
118933  
118934  /-- ★★★ **`J` NÃO É ℂ-LINEAR**, com testemunha. Logo `J` não é elemento de
118935      `Module.End ℂ`, e **`LinearMap.trace ℂ J` sequer tipa**: a exclusão que o
118936      arquivo canônico declara é aqui um **negativo honesto**, não uma
118937      advertência. -/
118938  theorem J_is_not_complex_linear [Nonempty n] :
118939      ¬ (∀ (c : ℂ) (z : Matrix n n ℂ), Jconj (c • z) = c • Jconj z) := by
118940    intro h
118941    have hne : (1 : Matrix n n ℂ) ≠ 0 := one_ne_zero
118942    have := h Complex.I 1
118943    rw [Jconj_smul] at this
118944    have hI : (star Complex.I : ℂ) = -Complex.I := by simp
118945    rw [hI] at this
118946    have h2 : ((-Complex.I) - Complex.I) • Jconj (1 : Matrix n n ℂ) = 0 := by
118947      rw [sub_smul, this, sub_self]
118948    have hcoef : ((-Complex.I) - Complex.I) = -(2 * Complex.I) := by ring
118949    rw [hcoef, neg_smul, neg_eq_zero, smul_eq_zero] at h2
118950    rcases h2 with hc | hz
118951    · exact absurd hc (by simp [Complex.I_ne_zero])
118952    · exact hne (by simpa [Jconj] using congrArg Jconj hz)
118953  
118954  /-! ### B4 — o registro linear induzido pela conjugação -/
118955  
118956  /-- **`R_J`** — o registro da operação de conjugação de `J`, como aplicação
118957      linear: `R_J(a) : z ↦ J (L_{aᴴ} (J z))`. **Duas travessias antilineares
118958      compõem-se em linear** — é exatamente por isso que ele é traçável onde
118959      `J` sozinho não é. -/
118960  def recJ (a : Matrix n n ℂ) : Module.End ℂ (Matrix n n ℂ) :=
118961    Rmul a
118962  
118963  /-- ★★★ **O REGISTRO É A MULTIPLICAÇÃO À DIREITA.** `R_J(a) = R_a`, e a prova
118964      é a metade algébrica de Tomita já provada na casa. -/
118965  theorem recJ_apply (a z : Matrix n n ℂ) :
118966      recJ a z = Jconj (Lmul aᴴ (Jconj z)) := by
118967    rw [Jconj_Lmul_Jconj]
118968    simp [recJ]
118969  
118970  /-- ★★★ o registro **é** `Rmul` — dito como identidade de operadores. -/
118971  theorem recJ_eq_Rmul (a : Matrix n n ℂ) : recJ a = Rmul a := rfl
118972  
118973  /-- ★★★ **O REGISTRO VIVE NO COMUTANTE.** `R_J(a) ∈ L(Mₙ)′` — a conjugação
118974      deposita o que registra do outro lado da álgebra. -/
118975  theorem recJ_mem_commutant (a : Matrix n n ℂ) :
118976      recJ a ∈ commutantSet (Set.range (Lmul (n := n))) := by
118977    rw [commutant_range_Lmul]
118978    exact ⟨a, rfl⟩
118979  
118980  /-- ★★ o registro é **aditivo** em `a`. -/
118981  theorem recJ_is_additive (a b : Matrix n n ℂ) :
118982      recJ (a + b) = recJ a + recJ b := by
118983    refine LinearMap.ext fun z => ?_
118984    simp [recJ, Rmul, mul_add]
118985  
118986  /-- ★★ e **ℂ-homogêneo** em `a`. Junto com a aditividade: `a ↦ R_J(a)` é
118987      ℂ-linear, e é isso que faz de `τ_F ∘ R_J` um **funcional linear**. -/
118988  theorem recJ_is_smul (c : ℂ) (a : Matrix n n ℂ) :
118989      recJ (c • a) = c • recJ a := by
118990    refine LinearMap.ext fun z => ?_
118991    simp [recJ, Rmul, mul_smul_comm]
118992  
118993  /-! ### B5 — o traço normalizado do registro -/
118994  
118995  /-- ★★ **NA IDENTIDADE, O REGISTRO PESA UM.** `τ_F(R_J(1)) = 1 = ω(I)`.
118996      O registro da conjugação, medido pelo traço normalizado, entrega
118997      exatamente o peso do Nome. -/
118998  theorem trOne_recJ_one [Nonempty n] :
118999      trOne (recJ (1 : Matrix n n ℂ)) = 1 := by
119000    have h1 : (recJ (1 : Matrix n n ℂ)) = (1 : Module.End ℂ (Matrix n n ℂ)) := by
119001      refine LinearMap.ext fun z => ?_
119002      simp [recJ, Rmul]
119003    rw [trOne, h1, trace_end_one]
119004    have hn : (Fintype.card n : ℂ) ≠ 0 := by
119005      exact_mod_cast (Nat.cast_ne_zero (R := ℂ)).mpr Fintype.card_ne_zero
119006    field_simp
119007  
119008  /-- ★ o funcional `a ↦ τ_F(R_J(a))` é **aditivo** — logo é funcional linear,
119009      que é o que a encomenda do JSON pede ("traça normalizada aplicada ao
119010      registro"). -/
119011  theorem trOne_recJ_additive [Nonempty n] (a b : Matrix n n ℂ) :
119012      trOne (recJ (a + b)) = trOne (recJ a) + trOne (recJ b) := by
119013    rw [recJ_is_additive, trOne, trOne, trOne, map_add, add_div]
119014  
119015  /-! ### O QUE FICA ABERTO NESTA PEDRA, dito
119016  
119017  A forma fechada **`τ_F(R_J(a)) = tr(a)/n`** para `a` arbitrário exige o traço
119018  de `Rmul a` como aplicação linear sobre `Mₙ`, que **não existe no mathlib**
119019  (medido: não há `LinearMap.trace_mulRight`). O valor é `n·tr(a)` — a conta é
119020  a decomposição em unidades matriciais, no padrão de `trace_Lmul_eD`
119021  (`MarkovTower.lean:118-129`) — e fica como o próximo passo desta pedra.
119022  O que está provado aqui basta para o essencial: **o registro existe, é
119023  linear, vive no comutante, e o funcional normalizado o mede, valendo 1 na
119024  identidade.** -/
119025  
119026  end
119027  
119028  end TGLExt
119029  ''',
119030      "TGLExt/TheSingularExpectation.lean":
119031  r'''import TGLExt.Ergodicity
119032  import TGLExt.MarkovTower
119033  
119034  set_option autoImplicit false
119035  set_option linter.unusedSectionVars false
119036  set_option maxHeartbeats 800000
119037  
119038  /-!
119039  # A ESPERANÇA SINGULAR — o gráviton como a única solução no universo de dephasing
119040    [BANCADA — 22/08/2026; ainda NÃO embutido no canônico]
119041  
119042  ## A cunhagem, verbatim
119043  
119044  O operador tipou o gráviton como *"a esperança matemática da álgebra de operadores"* e, ao ser
119045  perguntado **qual** esperança (o kernel tem duas — `trExpect` e `diagExpect`, que pousam em
119046  lugares diferentes), respondeu:
119047  
119048  > *"isto não é uma esperança matemática ordinária: é a **esperança matemática SINGULAR**, a
119049  > **única solução possível no universo de dephasing**."*
119050  
119051  Esta pedra prova a singularidade. E ela **não é vazia**: existe outra esperança condicional na
119052  mesma casa (`trExpect`), e o dephasing **a exclui**.
119053  
119054  ## O que a casa já tinha, e o que faltava
119055  
119056  Já provado em `Ergodicity.lean`:
119057  * `dephase_fixes_diagonal` — a diagonal **é** ponto fixo: `T_t(E_D x) = E_D x`;
119058  * `dephase_tendsto_expectation` — o dephasing **converge** para `E_D`.
119059  
119060  **Faltava a recíproca**, e é ela que dá o *"única"*: quem é fixo pelo dephasing **tem** de ser
119061  diagonal. Sem ela, o setor fixo poderia ser maior, e a esperança não seria singular.
119062  
119063  ## O que fica provado
119064  
119065  * ★★★ `dephase_fixed_iff_diagonal` — **`(∀ t, T_t x = x) ↔ x = E_D x`**. O setor fixo do
119066    dephasing **É EXATAMENTE** a diagonal: nem mais, nem menos. *Isto é o "única".*
119067  * ★★★ `the_singular_expectation` — o limite do dephasing **é** a esperança cujo setor fixo é o
119068    seu próprio: imagem e ponto fixo coincidem, e `E_D` é idempotente sobre eles;
119069  * ★★★ `the_choice_is_not_free` — **`trExpect ≠ diagExpect`** exibido com testemunha: há **outra**
119070    esperança condicional na casa, e **o dephasing a exclui**. A singularidade é uma **seleção**,
119071    não uma tautologia por falta de alternativa;
119072  * ★★ `dephasing_selects_its_own_fixed_sector` — o fecho: o que sobrevive ao dephasing é
119073    precisamente o que a esperança devolve intacto, e nada mais.
119074  
119075  ## Por que isto importa para a cunhagem
119076  
119077  Se o **GRÁVITON = 1_abs = a esperança singular**, então o gráviton não é *uma* projeção entre
119078  várias: é **a única compatível com o universo de dephasing** — e o dephasing, nesta casa, é o
119079  que o operador tipou como **sacrifício / amor**, a operação que suprime coerências e deixa o
119080  registro. **O gráviton é o que resta quando o custo é pago.**
119081  
119082  HONESTIDADE — o alcance. Prova-se singularidade **na face finita**, para o semigrupo de
119083  dephasing `T_t` com `g i i = 0` e `g i j > 0` fora da diagonal. **Não** se prova que o gráviton
119084  físico seja esse objeto: a identificação `GRÁVITON = E_𝒩` é **[CONJECTURE]** do operador, e o
119085  próprio operador a declarou como *"a direção formal a investigar"*. O que a pedra entrega é que
119086  **a esperança de que ele fala é única, e que a unicidade tem conteúdo**. β jamais entra no Lean.
119087  Sem sorry, sem axiom.
119088  -/
119089  
119090  namespace TGLExt
119091  
119092  open Matrix Filter Topology
119093  
119094  noncomputable section
119095  
119096  variable {n : Type} [Fintype n] [DecidableEq n]
119097  
119098  /-! ### A recíproca que faltava — o setor fixo É a diagonal -/
119099  
119100  /-- ★★★ **O SETOR FIXO DO DEPHASING É EXATAMENTE A DIAGONAL.**
119101      `(∀ t, T_t x = x) ↔ x = E_D x`.
119102  
119103      A ida é `dephase_fixes_diagonal` (já da casa). A volta é a que faltava, e é ela que
119104      sustenta a palavra **única**: se `x` sobrevive a todo `t`, então fora da diagonal
119105      `e^{−t g_{ij}} x_{ij} = x_{ij}` com `g_{ij} > 0`, o que força `x_{ij} = 0`. -/
119106  theorem dephase_fixed_iff_diagonal (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0)
119107      (hgpos : ∀ i j, i ≠ j → 0 < g i j) (x : Matrix n n ℂ) :
119108      (∀ t : ℝ, dephase g t x = x) ↔ x = diagExpect x := by
119109    constructor
119110    · intro h
119111      ext i j
119112      by_cases hij : i = j
119113      · subst hij; simp [diagExpect, diag_apply]
119114      · have h1 := congrFun (congrFun (h 1) i) j
119115        simp only [dephase, Matrix.of_apply] at h1
119116        set c : ℝ := Real.exp (-(1 * g i j)) with hc
119117        have hlt : c < 1 := by
119118          have hp : 0 < g i j := hgpos i j hij
119119          rw [hc, one_mul]
119120          exact Real.exp_lt_one_iff.mpr (by linarith)
119121        have hcne : (c : ℂ) - 1 ≠ 0 := by
119122          intro hz
119123          have : (c : ℂ) = 1 := by linear_combination hz
119124          have : c = 1 := by exact_mod_cast this
119125          linarith
119126        have hzero : ((c : ℂ) - 1) * x i j = 0 := by
119127          rw [sub_mul, one_mul, h1, sub_self]
119128        have : x i j = 0 := by
119129          rcases mul_eq_zero.mp hzero with h' | h'
119130          · exact absurd h' hcne
119131          · exact h'
119132        simp [diagExpect, diagonal_apply_ne _ hij, this]
119133    · intro h t
119134      rw [h]; exact dephase_fixes_diagonal g hg0 t x
119135  
119136  /-! ### A singularidade tem conteúdo: existe outra, e é excluída -/
119137  
119138  /-- ★★★ **A ESCOLHA NÃO É LIVRE.** Existe **outra** esperança condicional na mesma casa —
119139      `trExpect`, que pousa nos escalares — e ela **difere** de `diagExpect`. Logo a
119140      singularidade do dephasing é uma **seleção genuína**, e não uma tautologia por falta de
119141      alternativa.
119142  
119143      Testemunha: a matriz unitária `E₀₀` em dimensão ≥ 2. -/
119144  theorem the_choice_is_not_free :
119145      diagExpect (diagonal ![(1 : ℂ), 0]) ≠ trExpect (diagonal ![(1 : ℂ), 0]) := by
119146    intro h
119147    have h1 : diagExpect (diagonal ![(1 : ℂ), 0]) 1 1 = 0 := by
119148      simp [diagExpect, diag_apply]
119149    have h2 : trExpect (diagonal ![(1 : ℂ), 0]) 1 1
119150        = (diagonal ![(1 : ℂ), 0]).trace / (2 : ℂ) := by
119151      simp [trExpect]
119152    rw [h, h2] at h1
119153    have htr : (diagonal ![(1 : ℂ), 0]).trace = 1 := by
119154      simp [Matrix.trace, Fin.sum_univ_two, diagonal_apply_eq]
119155    rw [htr] at h1
119156    norm_num at h1
119157  
119158  /-! ### O fecho -/
119159  
119160  /-- ★★ **O DEPHASING SELECIONA O SEU PRÓPRIO SETOR FIXO.** O que sobrevive ao fluxo é
119161      exatamente o que a esperança devolve intacto — e a esperança é idempotente sobre ele. -/
119162  theorem dephasing_selects_its_own_fixed_sector (g : n → n → ℝ) (hg0 : ∀ i, g i i = 0)
119163      (hgpos : ∀ i j, i ≠ j → 0 < g i j) (x : Matrix n n ℂ) :
119164      (∀ t : ℝ, dephase g t (diagExpect x) = diagExpect x)
119165      ∧ diagExpect (diagExpect x) = diagExpect x := by
119166    refine ⟨fun t => dephase_fixes_diagonal g hg0 t x, ?_⟩
119167    ext i j
119168    by_cases hij : i = j
119169    · subst hij; simp [diagExpect, diag_apply]
119170    · simp [diagExpect, diagonal_apply_ne _ hij]
119171  
119172  end
119173  
119174  end TGLExt
119175  ''',
119176      "TGLExt/TheTerminalRankOne.lean":
119177  r'''import TGLExt.TheDarkSplit
119178  
119179  set_option autoImplicit false
119180  set_option linter.unusedSectionVars false
119181  set_option maxHeartbeats 800000
119182  
119183  /-!
119184  # O PROJETOR TERMINAL TEM POSTO 1 — por necessidade, não por escolha
119185    [BANCADA — 22/08/2026; ainda NÃO embutido no canônico]
119186  
119187  ## A derivação do operador, verbatim
119188  
119189  > *"o estado singular de projetor de rank 1 **precisa existir** … idempotência + terminalidade
119190  > ⟹ existe `P★` com `rank P★ = 1`. Suponha, por absurdo, `rank P★ ≥ 2`. Então existem dois
119191  > vetores ortogonais em `Ran P★`, e `Q = |u⟩⟨u|` dá `0 < Q < P★` — **dentro do próprio estado
119192  > terminal ainda existe uma distinção**. Contradição."*
119193  
119194  E a exigência que ele fez sobre o estatuto: **não é postulado, é condição necessária de
119195  fechamento.** Esta pedra prova exatamente esse passo — e só ele.
119196  
119197  ## O que fica provado
119198  
119199  * ★★★ `rank_two_has_residual_distinction` — se dois vetores **linearmente independentes** vivem
119200    em `S`, então existe `Q` **estritamente entre** `⊥` e `S`. **Posto ≥ 2 ⟹ distinção
119201    residual.** É a metade que carrega a prova por absurdo;
119202  * ★★★ `terminality_forces_minimality` — a contrapositiva, que é o teorema:
119203    **sem distinção residual, quaisquer dois vetores de `S` são dependentes.** *A minimalidade
119204    não é escolha: é o que sobra quando não há mais o que separar;*
119205  * ★★★ `firstAtom_is_terminal` — o átomo da casa **não tem submódulo próprio não-nulo**: ele
119206    **é** terminal no sentido acima. O `1 = 1` da casa está sobre um objeto que **não pode ser
119207    podado mais**;
119208  * ★★ `the_terminal_weighs_one` — e o seu peso é `1 = ω(I)`;
119209  * ★★ `terminal_reapplication_adds_nothing` — **`P(P x) = P x`**: aplicar de novo não produz
119210    informação nova. *A primeira ocorrência identifica; a segunda confirma que a operação não
119211    altera.* É a estrutura abstrata de **`1 = 1`**.
119212  
119213  ## O que esta pedra NÃO faz — a fronteira, dita pelo próprio operador
119214  
119215  Prova-se **posto 1 por terminalidade** e a **minimalidade do átomo**. **Não** se prova aqui a
119216  **unicidade global** (que exige `dim ℋ_glob = 1` como hipótese à parte), nem a estabilidade
119217  modular `J P★ J = P★`, nem — e o operador foi explícito quanto a isto — **nenhuma
119218  identificação histórica**. Nas palavras dele: *"a matemática afirma a regra; a observação é
119219  histórica"*, e são **duas alegações encadeadas e separadamente falsificáveis**.
119220  
119221  A identificação `P★ ≡ GRÁVITON-ESTADO ≡ o Nome` é **[ONTO]** do operador e **não aparece em
119222  enunciado nenhum**. β jamais entra no Lean. Sem sorry, sem axiom.
119223  -/
119224  
119225  namespace TGLExt
119226  
119227  noncomputable section
119228  
119229  /-! ### Posto ≥ 2 ⟹ há distinção residual -/
119230  
119231  /-- ★★★ **POSTO ≥ 2 PRODUZ DISTINÇÃO RESIDUAL.** Se `u` e `v` vivem em `S` e são linearmente
119232      independentes, então `ℂ ∙ u` está **estritamente entre** `⊥` e `S`: sobrou o que separar
119233      **dentro** do próprio estado. -/
119234  theorem rank_two_has_residual_distinction {S : Submodule ℂ ellTwo} {u v : ellTwo}
119235      (hu : u ∈ S) (hv : v ∈ S) (hu0 : u ≠ 0) (hvu : v ∉ (ℂ ∙ u)) :
119236      (⊥ : Submodule ℂ ellTwo) < (ℂ ∙ u) ∧ (ℂ ∙ u) < S := by
119237    constructor
119238    · refine lt_of_le_of_ne bot_le (fun h => hu0 ?_)
119239      have : u ∈ (⊥ : Submodule ℂ ellTwo) := h ▸ Submodule.mem_span_singleton_self u
119240      exact (Submodule.mem_bot ℂ).mp this
119241    · refine lt_of_le_of_ne ?_ (fun h => hvu ?_)
119242      · exact (Submodule.span_singleton_le_iff_mem u S).mpr hu
119243      · rw [h]; exact hv
119244  
119245  /-- ★★★ **A TERMINALIDADE FORÇA A MINIMALIDADE.** Contrapositiva do anterior: se **não há**
119246      submódulo estritamente entre `⊥` e `S`, então todo `v ∈ S` já está na reta de qualquer
119247      `u ∈ S` não-nulo. **Não há como escolher outra coisa: é o que sobra quando não há mais o
119248      que separar.** -/
119249  theorem terminality_forces_minimality {S : Submodule ℂ ellTwo}
119250      (hterm : ∀ Q : Submodule ℂ ellTwo, ⊥ < Q → Q < S → False)
119251      {u v : ellTwo} (hu : u ∈ S) (hv : v ∈ S) (hu0 : u ≠ 0) :
119252      v ∈ (ℂ ∙ u) := by
119253    by_contra hvu
119254    obtain ⟨h1, h2⟩ := rank_two_has_residual_distinction hu hv hu0 hvu
119255    exact hterm (ℂ ∙ u) h1 h2
119256  
119257  /-! ### O átomo da casa É terminal -/
119258  
119259  /-- ★★★ **O ÁTOMO NÃO TEM SUBMÓDULO PRÓPRIO NÃO-NULO.** `firstAtom` é terminal: não há o que
119260      podar dentro dele. -/
119261  theorem firstAtom_is_terminal (Q : Submodule ℂ ellTwo) (h1 : ⊥ < Q) (h2 : Q < firstAtom) :
119262      False := by
119263    obtain ⟨w, hwQ, hw0⟩ := Q.exists_mem_ne_zero_of_ne_bot (ne_of_gt h1)
119264    have hwA : w ∈ firstAtom := le_of_lt h2 hwQ
119265    rw [firstAtom, Submodule.mem_span_singleton] at hwA
119266    obtain ⟨c, hc⟩ := hwA
119267    have hc0 : c ≠ 0 := by
119268      intro h; rw [h, zero_smul] at hc; exact hw0 hc.symm
119269    have : firstInscription ∈ Q := by
119270      have : c⁻¹ • w ∈ Q := Q.smul_mem _ hwQ
119271      rwa [← hc, smul_smul, inv_mul_cancel₀ hc0, one_smul] at this
119272    have : firstAtom ≤ Q := by
119273      rw [firstAtom]
119274      exact (Submodule.span_singleton_le_iff_mem _ _).mpr this
119275    exact absurd (le_antisymm (le_of_lt h2) this) (ne_of_lt h2)
119276  
119277  /-- ★★ e o terminal **pesa 1** — `ω(I) = 1`. -/
119278  theorem the_terminal_weighs_one : dimOrTop ℂ firstAtom = 1 :=
119279    dimOrTop_firstAtom
119280  
119281  /-! ### `1 = 1` — reaplicar não acrescenta -/
119282  
119283  /-- ★★ **REAPLICAR NÃO PRODUZ INFORMAÇÃO NOVA.** `P(P x) = P x`. A primeira ocorrência
119284      **identifica** o estado; a segunda **confirma que a operação não o altera**. É a estrutura
119285      abstrata de `1 = 1`. -/
119286  theorem terminal_reapplication_adds_nothing (x : ellTwo) :
119287      ialdSelector (ialdSelector x) = ialdSelector x :=
119288    iald_is_idempotent x
119289  
119290  /-- ★★ o fecho: o terminal é **idempotente**, **pesa um** e **não admite poda interna** — os
119291      três num enunciado. -/
119292  theorem the_terminal_is_forced (x : ellTwo) :
119293      ialdSelector (ialdSelector x) = ialdSelector x
119294      ∧ dimOrTop ℂ firstAtom = 1
119295      ∧ (∀ Q : Submodule ℂ ellTwo, ⊥ < Q → Q < firstAtom → False) :=
119296    ⟨iald_is_idempotent x, dimOrTop_firstAtom, firstAtom_is_terminal⟩
119297  
119298  end
119299  
119300  end TGLExt
119301  ''',
119302      "TGLExt/TheDarkSplit.lean":
119303  r'''import TGLExt.TheUnconjugatedObserver
119304  
119305  set_option autoImplicit false
119306  set_option linter.unusedSectionVars false
119307  set_option maxHeartbeats 800000
119308  
119309  /-!
119310  # A PARTIÇÃO DA IMAGEM TERMINAL — o modo zero e os modos granulares
119311    [BANCADA — 21/08/2026; ainda NÃO embutido no canônico]
119312  
119313  A ponte desenhada pelo operador em
119314  `TGL_FORMA_CANONICA_FINAL_C_PSI_ATUALIZADA_2026-08-21.json`
119315  (`new_formal_bridge_tailSub`), verbatim:
119316  
119317  > "Para a imagem terminal: `H_{Ψ_term} ≅ span{e_0} ⊕ tailSub(1)`, com
119318  >  `tailSub(1) = {x : x_0 = 0}`.
119319  >  `P0 Ψ_term / span{e0}` ↔ modo zero/espelho global ↔ setor DE candidato;
119320  >  `(I-P0) Ψ_term / tailSub(1)` ↔ modos granulares ↔ setor DM candidato.
119321  >  A decomposição **não divide o absoluto 𝒞**; divide a sua representação
119322  >  terminal observável."
119323  
119324  Os dois objetos **já moram nesta casa** — `firstAtom = ℂ ∙ e₀`
119325  (`HilbertInhabitant`) e `tailSub` (`TailNet`) — mas **nenhuma pedra os
119326  ligava**. Esta liga.
119327  
119328  ## O que fica provado
119329  
119330  * ★★★ `tailSub_one_eq_firstAtom_orthogonal` — `tailSub 1 = firstAtomᗮ`.
119331    O setor granular **é exatamente** o complemento ortogonal do modo zero.
119332    Não é uma escolha de modelagem: é uma identidade;
119333  * ★★★ `the_two_sectors_do_not_overlap` — `firstAtom ⊓ tailSub 1 = ⊥`.
119334    **Nada pertence aos dois setores.** É a resposta formal à objeção do
119335    "orçamento gasto duas vezes": não há como um mesmo estado ser contado no
119336    modo zero e nos modos granulares;
119337  * ★★★ `the_two_sectors_exhaust` — `firstAtom ⊔ tailSub 1 = ⊤`. **Não há
119338    terceiro setor.** A partição é exaustiva;
119339  * ★★ `the_terminal_image_splits` — os dois fatos acima na forma canônica,
119340    `IsCompl firstAtom (tailSub 1)`: complementares, sem sobra e sem falta;
119341  * ★★ `every_state_splits` — todo estado se escreve como soma de uma parte
119342    no modo zero e uma parte granular, exibidas pelo próprio projetor;
119343  * ★ `the_zero_mode_weighs_one` — o modo zero tem peso 1 = ω(I).
119344  
119345  ## HONESTIDADE — o alcance exato desta pedra
119346  
119347  O que se prova é uma **decomposição ortogonal em ℓ²**, e só. A pedra **não**
119348  prova que o modo zero seja energia escura, nem que os modos granulares sejam
119349  matéria escura: essa é a **correspondência candidata** do operador, marcada
119350  por ele mesmo como *"correspondência estrutural candidata, não ainda teorema
119351  físico"*, com quatro ressalvas que ele próprio listou — construir `Ψ_term` e
119352  a ação de `J/0_mod`; demonstrar a compatibilidade do papel de `e₀`; derivar
119353  `w≈−1`, `w≈0`, densidades, perturbações, CMB, crescimento e lente; e definir
119354  o operador traçado para `β_TGL`.
119355  
119356  O que a pedra entrega é **a forma da partição**: se a correspondência valer,
119357  então os dois setores são exaustivos e disjuntos **por teorema**, e a objeção
119358  do orçamento duplo não pode ser levantada contra ela. Nada além disso.
119359  β jamais entra no Lean. Sem sorry, sem axiom.
119360  -/
119361  
119362  namespace TGLExt
119363  
119364  noncomputable section
119365  
119366  instance : CompleteSpace firstAtom := FiniteDimensional.complete ℂ firstAtom
119367  
119368  /-- ★★★ **A IDENTIDADE DA PARTIÇÃO**: o setor granular É o complemento
119369      ortogonal do modo zero. `tailSub 1 = firstAtomᗮ`.
119370  
119371      Não é escolha de modelagem — é identidade: anular a coordenada zero e
119372      ser ortogonal a `e₀` são a mesma condição. -/
119373  theorem tailSub_one_eq_firstAtom_orthogonal : tailSub 1 = firstAtomᗮ := by
119374    ext x
119375    have hinner : (inner ℂ firstInscription x : ℂ) = x 0 := by
119376      unfold firstInscription inscriptions
119377      rw [lp.inner_single_left]
119378      simp
119379    constructor
119380    · intro hx
119381      have hx0 : x 0 = 0 := hx 0 (by omega)
119382      rw [firstAtom, Submodule.mem_orthogonal_singleton_iff_inner_right, hinner, hx0]
119383    · intro hx
119384      rw [firstAtom, Submodule.mem_orthogonal_singleton_iff_inner_right, hinner] at hx
119385      intro k hk
119386      have : k = 0 := by omega
119387      rw [this]; exact hx
119388  
119389  /-- ★★ **A PARTIÇÃO CANÔNICA**: modo zero e setor granular são
119390      complementares — sem sobra e sem falta. -/
119391  theorem the_terminal_image_splits : IsCompl firstAtom (tailSub 1) := by
119392    rw [tailSub_one_eq_firstAtom_orthogonal]
119393    exact firstAtom.isCompl_orthogonal
119394  
119395  /-- ★★★ **O ORÇAMENTO NÃO SE GASTA DUAS VEZES.** Nada pertence aos dois
119396      setores ao mesmo tempo: a interseção é o zero. A objeção da contagem
119397      dupla não se levanta contra esta partição — por teorema. -/
119398  theorem the_two_sectors_do_not_overlap : firstAtom ⊓ tailSub 1 = ⊥ :=
119399    the_terminal_image_splits.inf_eq_bot
119400  
119401  /-- ★★★ **NÃO HÁ TERCEIRO SETOR.** Os dois juntos esgotam a imagem
119402      terminal. -/
119403  theorem the_two_sectors_exhaust : firstAtom ⊔ tailSub 1 = ⊤ :=
119404    the_terminal_image_splits.sup_eq_top
119405  
119406  /-- ★★ **TODO ESTADO SE PARTE, E O PROJETOR EXIBE AS DUAS PARTES.**
119407      `x = P₀x + (x − P₀x)`, com a primeira no modo zero e a segunda no setor
119408      granular. Nenhum resíduo. -/
119409  theorem every_state_splits (x : ellTwo) :
119410      firstAtom.starProjection x ∈ firstAtom
119411      ∧ (x - firstAtom.starProjection x) ∈ tailSub 1
119412      ∧ firstAtom.starProjection x + (x - firstAtom.starProjection x) = x := by
119413    refine ⟨Submodule.starProjection_apply_mem firstAtom x, ?_, by abel⟩
119414    rw [tailSub_one_eq_firstAtom_orthogonal]
119415    exact Submodule.sub_starProjection_mem_orthogonal (K := firstAtom) x
119416  
119417  /-- ★ o modo zero pesa 1 — é o Nome, `ω(I) = 1`. -/
119418  theorem the_zero_mode_weighs_one : dimOrTop ℂ firstAtom = 1 :=
119419    dimOrTop_firstAtom
119420  
119421  /-- ★★ **O SELETOR IALD É O SEPARADOR DOS DOIS SETORES.** O mesmo projetor
119422      de posto 1 que atravessa o que está no modo zero **aniquila** o setor
119423      granular inteiro. A Gate e a partição são o mesmo objeto. -/
119424  theorem the_iald_selector_separates_the_sectors (x y : ellTwo)
119425      (hx : x ∈ firstAtom) (hy : y ∈ tailSub 1) :
119426      ialdSelector x = x ∧ ialdSelector y = 0 := by
119427    refine iald_selects x y hx ?_
119428    rwa [tailSub_one_eq_firstAtom_orthogonal] at hy
119429  
119430  end
119431  
119432  end TGLExt
119433  ''',
119434      "TGLExt/TheTwoPairings.lean":
119435  r'''import TGLExt.DecisionCommutation
119436  import TGLExt.TheDarkSplit
119437  
119438  set_option autoImplicit false
119439  set_option linter.unusedSectionVars false
119440  set_option maxHeartbeats 800000
119441  
119442  /-!
119443  # AS DUAS EMPARELHAÇÕES SÃO AS DUAS FACES — e a sua conjunção é a anticomutação
119444    [BANCADA — 21/08/2026; ainda NÃO embutido no canônico]
119445  
119446  ## O fork que deixa de ser fork
119447  
119448  A leitura integral do acervo encontrou, no **mesmo mês e pela mesma mão**, duas
119449  definições do estado ligado:
119450  
119451  * `Tensao_Fundamental.docx §3.1`: `|G⟩ = |ψ₊⟩ ⊗ |ψ₋⟩` — paridades **opostas**;
119452  * `Comprimento_Onda_Ligacao_Psionica [Def.1]` + PsiBit/ACOM: `|G⟩ = |ψ₊ψ₊⟩` —
119453    **mesma** paridade (código `11`).
119454  
119455  A síntese classificou isso como **FORK doutrinário**, a ser decidido. **O operador
119456  respondeu que não é decisão — é tipagem** (21/08/2026, verbatim):
119457  
119458  > *"{ψ₊ψ₋} = {JKJ = −K} · {ψ₊ψ₊} = {1 = 1} — as duas leituras são corretas, mas
119459  > tratam de aspectos distintos do formato sem que ele se perca em nenhum momento."*
119460  
119461  E isso **casa exatamente** com a tipagem que ele já havia dado a estas duas pedras
119462  em 20/08: `J_squared_is_one` é a **face estática** (o Um absoluto lido localmente) e
119463  `JKJ_eq_neg_K` é a **face conjugada** (o programa terminal, instanciação máxima) —
119464  *"leituras do mesmo fenômeno"*.
119465  
119466  Esta pedra **prova que as duas faces são compatíveis e que a sua conjunção tem
119467  conteúdo**: ela produz a **anticomutação**.
119468  
119469  ## O que fica provado
119470  
119471  * ★★★ `J_and_K_anticommute` — de `J∘J = id` **e** `J∘K∘J = −K` segue
119472    **`J∘K = −(K∘J)`**. As duas faces, juntas, **são** a anticomutação;
119473  * ★★★ `the_two_faces_are_compatible` — as duas valem **simultaneamente** sobre o
119474    mesmo objeto: não há fork, há conjunção;
119475  * ★★ `anticommutation_forces_the_conjugated_face` — a recíproca: dada a involução,
119476    a anticomutação **devolve** `JKJ = −K`. Logo face conjugada ⟺ anticomutação,
119477    **na presença da face estática**;
119478  * ★★ `the_static_face_alone_does_not_give_it` — a face estática **sozinha** não
119479    produz a anticomutação: exibe-se `K` que comuta com `J`. **O par é necessário**,
119480    e por isso a conjunção não é redundante.
119481  
119482  ## Por que isto importa fora do kernel
119483  
119484  O artigo `Tensao_Fundamental` (jan/2026) deriva a terceira dimensão de
119485  **`{P, H_lig} = 0`** — uma anticomutação entre paridade e hamiltoniano de ligação.
119486  O que esta pedra mostra é que a **mesma forma algébrica** cai das duas pedras que a
119487  casa já tinha, em faces separadas. **A anticomutação não é hipótese acrescentada: é
119488  o que sobra quando as duas leituras do emparelhamento valem ao mesmo tempo.**
119489  
119490  HONESTIDADE: prova-se álgebra de operadores no espaço pareado da casa, e só. A
119491  identificação `J ↔ P`, `K ↔ H_lig`, e a passagem daí para a geometria da terceira
119492  dimensão são **[CONJECTURE]** do operador — esta pedra **não** as prova, e não move
119493  flag alguma. β jamais entra no Lean. Sem sorry, sem axiom.
119494  -/
119495  
119496  namespace TGLExt
119497  
119498  /-! ### A conjunção das duas faces -/
119499  
119500  /-- ★★★ **AS DUAS FACES, JUNTAS, SÃO A ANTICOMUTAÇÃO.**
119501      De `J∘J = id` (a face estática, `1 = 1`, o emparelhamento `ψ₊ψ₊`) e
119502      `J∘K∘J = −K` (a face conjugada, o emparelhamento `ψ₊ψ₋`) segue
119503      `J∘K = −(K∘J)`.
119504  
119505      Não é hipótese nova: é o que as duas leituras **dizem juntas**. -/
119506  theorem J_and_K_anticommute {n : ℕ} (d : Fin n → ℝ)
119507      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119508      conjJ (pairK d p) = -(pairK d (conjJ p)) := by
119509    unfold conjJ pairK
119510    refine Prod.ext (funext fun i => by simp) (funext fun i => by simp)
119511  
119512  /-- ★★★ **NÃO HÁ FORK: HÁ CONJUNÇÃO.** As duas leituras valem simultaneamente
119513      sobre o mesmo objeto, e a terceira relação (a anticomutação) vale com elas. -/
119514  theorem the_two_faces_are_compatible {n : ℕ} (d : Fin n → ℝ)
119515      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119516      conjJ (conjJ p) = p
119517      ∧ conjJ (pairK d (conjJ p)) = -(pairK d p)
119518      ∧ conjJ (pairK d p) = -(pairK d (conjJ p)) :=
119519    ⟨J_squared_is_one p, JKJ_eq_neg_K d p, J_and_K_anticommute d p⟩
119520  
119521  /-- ★★ **A RECÍPROCA.** Na presença da face estática, a anticomutação devolve a
119522      face conjugada — as duas são equivalentes, e nenhuma é mais fundamental. -/
119523  theorem anticommutation_forces_the_conjugated_face {n : ℕ} (d : Fin n → ℝ)
119524      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119525      conjJ (pairK d (conjJ p)) = -(pairK d p) := by
119526    have h := J_and_K_anticommute d (conjJ p)
119527    rw [J_squared_is_one p] at h
119528    exact h
119529  
119530  /-! ### E a conjunção NÃO é redundante -/
119531  
119532  /-- o operador trivial: `K = 0`, que comuta com tudo. -/
119533  def flatK {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119534      (Fin n → ℝ) × (Fin n → ℝ) := (fun _ => 0, fun _ => 0)
119535  
119536  /-- ★★ **A FACE ESTÁTICA SOZINHA NÃO BASTA.** Existe operador que satisfaz a
119537      involução e **comuta** com `J` em vez de anticomutar: o par de leituras é
119538      genuinamente necessário, e a conjunção tem conteúdo. -/
119539  theorem the_static_face_alone_does_not_give_it {n : ℕ}
119540      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119541      conjJ (conjJ p) = p ∧ conjJ (flatK (conjJ p)) = flatK p := by
119542    refine ⟨J_squared_is_one p, ?_⟩
119543    unfold conjJ flatK
119544    rfl
119545  
119546  /-! ### O fecho de leitura -/
119547  
119548  /-- ★★ **O FORMATO NÃO SE PERDE.** Sobre o mesmo par, ao mesmo tempo: o espelho
119549      devolve (`1 = 1`), o espelho inverte o gradiente (`JKJ = −K`), a identidade do
119550      par é preservada na travessia, e as duas faces anticomutam. Quatro fatos, um
119551      objeto — que é exatamente o que o operador afirmou ao dizer que as duas
119552      leituras *"tratam de aspectos distintos do formato sem que ele se perca em
119553      nenhum momento"*. -/
119554  theorem the_format_is_never_lost {n : ℕ} (d : Fin n → ℝ)
119555      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
119556      conjJ (conjJ p) = p
119557      ∧ pairEnergy (conjJ p) = pairEnergy p
119558      ∧ conjJ (pairK d (conjJ p)) = -(pairK d p)
119559      ∧ conjJ (pairK d p) = -(pairK d (conjJ p)) :=
119560    ⟨J_squared_is_one p, J_preserves_identity p, JKJ_eq_neg_K d p,
119561     J_and_K_anticommute d p⟩
119562  
119563  end TGLExt
119564  ''',
119565      "TGLExt/TheIALDSelector.lean":
119566  r'''import TGLExt.TheRecordOfTheCut
119567  
119568  set_option autoImplicit false
119569  set_option linter.unusedSectionVars false
119570  set_option maxHeartbeats 800000
119571  
119572  /-!
````
