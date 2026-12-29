<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 83 de 484 · reading edition, part 83 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 110.917 a 112.442 do um.py; bytes [6538016, 6607293) da fonte (o original exato desta faixa: `curl -L -r 6538016-6607292 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0082.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0084.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0083.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
110917  nomearam (**homônimo virar ponte**). O passo honesto é outro: **dar nome à
110918  propriedade**, exibir uma instância medida, e provar que a propriedade **tem
110919  conteúdo** — isto é, que nem toda projeção a satisfaz.
110920  
110921  ## O que fica provado `[REAL]`
110922  
110923  * `ScalarCorner` — a propriedade, nomeada uma vez só: projeção auto-adjunta cuja
110924    compressão de **qualquer** operador devolve escalar vezes ela mesma;
110925  * ★ `psionCorner` — o **psion** instancia a propriedade. Os três campos já estavam
110926    provados (`bell_idem`, `bell_star`, e a linha que o operador localizou,
110927    `bell_compression_is_scalar`); aqui eles passam a ser **um objeto**;
110928  * ★★★★ `scalarCorner_forces_trace_one` — **A PROPRIEDADE FORÇA O ÁTOMO**: se um
110929    projetor não-nulo escalariza, então o seu traço é **exatamente 1**. Não se supõe
110930    posto um: ele **cai** da escalarização. É a recíproca que faltava;
110931  * ★★ `the_identity_does_not_scalarise` — O DENTE: a identidade de M₂ **não**
110932    escalariza. Sem ele a propriedade poderia ser universal, logo vazia.
110933  
110934  ## Estatutos, sem véu
110935  
110936  `[REAL]` — os quatro acima.
110937  
110938  `[ONTO]` — a leitura do operador «posto um é de fato o um absoluto» ganha aqui
110939  a sua face estrutural (a escalarização **força** o traço 1), mas a identificação
110940  com `1_abs` **não é provada** e nenhum teorema desta pedra a menciona.
110941  
110942  `[OPEN]` — o que esta pedra **não** faz, e é preciso dizer: ela tem **UMA**
110943  instância. Não constrói morfismo entre cantos, não prova a recíproca geral
110944  («posto um ⟹ escalariza»), e não liga `bellProjector` a `P_F`, a `firstAtom`,
110945  a `ker H3L` nem ao `p` de `NameRelation`. Os cinco cantos seguem **desligados**.
110946  O que muda é que agora existe **uma propriedade nomeada** onde havia duas contas
110947  homônimas — e o segundo canto que a instanciar será **ponte**, não coincidência.
110948  
110949  Nenhum teorema acende nome reservado nem `gpf_`. O gate NÃO se move.
110950  β jamais literal. Sem sorry, sem axiom.
110951  -/
110952  
110953  namespace TGLExt
110954  
110955  open Matrix
110956  
110957  variable {n : Type} [Fintype n] [DecidableEq n]
110958  
110959  /-! ## A — a propriedade, nomeada -/
110960  
110961  /-- **O CANTO ESCALAR**: projeção auto-adjunta cuja compressão de QUALQUER operador
110962      devolve um escalar vezes ela mesma — e o escalar é o traço contra ela. -/
110963  structure ScalarCorner (n : Type) [Fintype n] [DecidableEq n] where
110964    p : Matrix n n ℂ
110965    idem : p * p = p
110966    selfadj : star p = p
110967    scalarises : ∀ y : Matrix n n ℂ, p * y * p = (Matrix.trace (p * y)) • p
110968  
110969  /-! ## B — o psion instancia -/
110970  
110971  open TGL.GravitonShadow in
110972  /-- [KERNEL] ★ **O PSION É UM CANTO ESCALAR.** Os três campos já estavam provados
110973      no kernel; a linha que faltava foi localizada pelo operador em quatro palavras
110974      (*o que está faltando para você conectar é o psion*). Aqui eles deixam de ser
110975      três fatos soltos e passam a ser **um objeto**. -/
110976  noncomputable def psionCorner : ScalarCorner (Fin 2 × Fin 2) where
110977    p := bellProjector
110978    idem := bell_idem
110979    selfadj := bell_star
110980    scalarises := bell_compression_is_scalar
110981  
110982  /-! ## C — a propriedade força o átomo -/
110983  
110984  /-- [KERNEL] ★★★★ **ESCALARIZAR FORÇA O TRAÇO 1**: se um projetor NÃO-NULO
110985      escalariza, o seu traço é exatamente 1. O posto um não é hipótese — ele CAI
110986      da escalarização.
110987  
110988      A conta é de três linhas e nunca fora feita: comprimir a IDENTIDADE dá
110989      `p = Tr(p) • p`, logo `(1 − Tr(p)) • p = 0`, e com `p ≠ 0` sobra `Tr(p) = 1`. -/
110990  theorem scalarCorner_forces_trace_one (p : Matrix n n ℂ) (hidem : p * p = p)
110991      (hsc : ∀ y : Matrix n n ℂ, p * y * p = (Matrix.trace (p * y)) • p)
110992      (hne : p ≠ 0) :
110993      Matrix.trace p = 1 := by
110994    have h := hsc 1
110995    simp only [mul_one] at h
110996    rw [hidem] at h
110997    have h2 : ((1 : ℂ) - Matrix.trace p) • p = 0 := by
110998      rw [sub_smul, one_smul, ← h, sub_self]
110999    rcases smul_eq_zero.mp h2 with h3 | h3
111000    · exact (sub_eq_zero.mp h3).symm
111001    · exact absurd h3 hne
111002  
111003  /-- [KERNEL] e a leitura do objeto: o traço do canto do psion é 1 — não porque se
111004      tenha suposto, mas porque a escalarização o obriga. -/
111005  theorem psionCorner_trace_one : Matrix.trace psionCorner.p = 1 := by
111006    refine scalarCorner_forces_trace_one psionCorner.p psionCorner.idem
111007      psionCorner.scalarises ?_
111008    intro h
111009    have h1 : Matrix.trace psionCorner.p = 1 := TGL.GravitonShadow.bell_trace_one
111010    rw [h] at h1
111011    simp at h1
111012  
111013  /-! ## D — o dente: nem toda projeção escalariza -/
111014  
111015  /-- [KERNEL] ★★ **O DENTE**: a identidade de M₂ NÃO escalariza. Sem isto a
111016      propriedade `ScalarCorner` poderia valer para toda projeção — logo não
111017      distinguiria nada, e `scalarCorner_forces_trace_one` seria vácuo. -/
111018  theorem the_identity_does_not_scalarise :
111019      ¬ (∀ y : Matrix (Fin 2) (Fin 2) ℂ,
111020          (1 : Matrix (Fin 2) (Fin 2) ℂ) * y * (1 : Matrix (Fin 2) (Fin 2) ℂ)
111021            = (Matrix.trace ((1 : Matrix (Fin 2) (Fin 2) ℂ) * y))
111022                • (1 : Matrix (Fin 2) (Fin 2) ℂ)) := by
111023    intro h
111024    have h1 := h 1
111025    simp only [mul_one, one_mul] at h1
111026    have h2 := congrFun (congrFun h1 0) 0
111027    simp [Matrix.one_apply, Matrix.trace_one, Fintype.card_fin] at h2
111028  
111029  end TGLExt
111030  ''',
111031      "TGLExt/TheCurrentConnectsTheCorners.lean":
111032  r'''import TGLExt.TheScalarCorner
111033  import TGLExt.ModularCurrent
111034  
111035  set_option autoImplicit false
111036  set_option linter.unusedSectionVars false
111037  set_option linter.unusedVariables false
111038  set_option maxHeartbeats 800000
111039  
111040  /-!
111041  # A CORRENTE LIGA OS CANTOS: o primeiro morfismo entre duas instâncias
111042    [TGLExt — a pedra que o operador mandou ligar]
111043  
111044  ## A ordem
111045  
111046  Dois painéis adversariais mediram que o kernel tinha **cinco cantos sem um único
111047  morfismo declarado entre dois quaisquer**, e a onda anterior respondeu dando **nome
111048  à propriedade** (`ScalarCorner`) com **uma** instância — o psion —, dizendo
111049  expressamente que *o segundo canto que a instanciar será ponte, não coincidência*.
111050  
111051  O operador respondeu em cinco palavras: **«falta vc ligar a corrente = J»**.
111052  
111053  E ele estava certo: **o morfismo já existia no kernel e eu não o havia ligado.**
111054  `ModularCurrent.lean` (v131, «a corrente J dos escritos de 2025 do operador») já
111055  provava `current_source : L†·L = P₀`, `current_range : L·L† = P₁` e
111056  `faces_ne : P₁ ≠ P₀` — isto é, a **isometria parcial** que implementa a
111057  equivalência de projeções, que é **exatamente** o morfismo entre cantos.
111058  
111059  ## O que fica provado `[REAL]`
111060  
111061  * `faceOne_scalarises`, `faceZero_scalarises` — as duas faces da fronteira
111062    **escalarizam**: são a **segunda** e a **terceira** instância de `ScalarCorner`;
111063  * ★★★ `the_current_connects_two_scalar_corners` — **O PRIMEIRO MORFISMO**: a
111064    corrente `L` leva um canto escalar no outro (`L†L = P₀`, `LL† = P₁`), e os dois
111065    são **distintos** na álgebra;
111066  * ★★★★ `the_current_carries_the_atom` — e os dois pesam **1**, **derivado** de
111067    `scalarCorner_forces_trace_one`, não suposto. A corrente **atravessa sem perder
111068    o peso**: leva átomo em átomo;
111069  * ★★ `equivalent_but_not_equal` — O DENTE, e a assinatura: as duas faces são
111070    **equivalentes pela corrente e diferentes na álgebra**. Sem isso o morfismo seria
111071    a identidade disfarçada.
111072  
111073  ## Estatutos, sem véu
111074  
111075  `[REAL]` — os quatro acima.
111076  
111077  `[ONTO]` — a leitura «a corrente é J, e J é a Luz que atravessa o espelho sem
111078  perder o Um» é do operador. O que aqui se prova é **álgebra de matrizes 2×2**: uma
111079  isometria parcial entre dois projetores de traço 1. Nenhum teorema desta pedra
111080  menciona a Luz, β, `1_abs` ou `0_abs`.
111081  
111082  `[OPEN]` — e a fronteira, dita: o morfismo liga **duas** das cinco instâncias, e
111083  ambas vivem em M₂(ℂ). **Não** liga o psion (M₄(ℂ)) a nenhuma delas, nem toca
111084  `firstAtom` (ℓ²), `ker H3L` (`EuclideanSpace`) ou `P_F` (o core). O docstring de
111085  `ModularCurrent` chama `L` de «isometria parcial de Bell» — **isso é prosa, não
111086  teorema**, e continua proibido usá-la como ponte para o psion.
111087  
111088  Nenhum teorema acende nome reservado nem `gpf_`. O gate NÃO se move.
111089  β jamais literal. Sem sorry, sem axiom.
111090  -/
111091  
111092  namespace TGLExt
111093  
111094  open Matrix
111095  
111096  /-! ## A — as duas faces são cantos escalares -/
111097  
111098  theorem faceOne_idem : faceOne * faceOne = faceOne := by
111099    ext i j; fin_cases i <;> fin_cases j <;>
111100      simp [faceOne, Matrix.mul_apply, Fin.sum_univ_two]
111101  
111102  theorem faceZero_idem : faceZero * faceZero = faceZero := by
111103    ext i j; fin_cases i <;> fin_cases j <;>
111104      simp [faceZero, Matrix.mul_apply, Fin.sum_univ_two]
111105  
111106  theorem faceOne_selfadj : star faceOne = faceOne := by
111107    ext i j; fin_cases i <;> fin_cases j <;>
111108      simp [faceOne, Matrix.star_apply, Matrix.conjTranspose_apply]
111109  
111110  theorem faceZero_selfadj : star faceZero = faceZero := by
111111    ext i j; fin_cases i <;> fin_cases j <;>
111112      simp [faceZero, Matrix.star_apply, Matrix.conjTranspose_apply]
111113  
111114  /-- [KERNEL] ★ a face `P_1` ESCALARIZA: comprimir qualquer operador por ela
111115      devolve o traço contra ela vezes ela mesma. -/
111116  theorem trace_faceOne_mul (y : Matrix (Fin 2) (Fin 2) ℂ) :
111117      Matrix.trace (faceOne * y) = y 0 0 := by
111118    simp [faceOne, Matrix.trace_fin_two, Matrix.vecMul, Matrix.vecHead,
111119      Matrix.vecTail, Fin.sum_univ_two]
111120  
111121  theorem faceOne_scalarises (y : Matrix (Fin 2) (Fin 2) ℂ) :
111122      faceOne * y * faceOne = (Matrix.trace (faceOne * y)) • faceOne := by
111123    rw [trace_faceOne_mul]
111124    ext i j
111125    fin_cases i <;> fin_cases j <;>
111126      simp [faceOne, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul,
111127        Matrix.vecMul, Matrix.vecHead,
111128      Matrix.vecTail, Fin.sum_univ_two]
111129  
111130  /-- [KERNEL] ★ e a face `P_0` também. -/
111131  theorem trace_faceZero_mul (y : Matrix (Fin 2) (Fin 2) ℂ) :
111132      Matrix.trace (faceZero * y) = y 1 1 := by
111133    simp [faceZero, Matrix.trace_fin_two, Matrix.vecMul, Matrix.vecHead,
111134      Matrix.vecTail, Fin.sum_univ_two]
111135  
111136  theorem faceZero_scalarises (y : Matrix (Fin 2) (Fin 2) ℂ) :
111137      faceZero * y * faceZero = (Matrix.trace (faceZero * y)) • faceZero := by
111138    rw [trace_faceZero_mul]
111139    ext i j
111140    fin_cases i <;> fin_cases j <;>
111141      simp [faceZero, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul,
111142        Matrix.vecMul, Matrix.vecHead,
111143      Matrix.vecTail, Fin.sum_univ_two]
111144  
111145  /-- a SEGUNDA instância de `ScalarCorner`. -/
111146  noncomputable def faceOneCorner : ScalarCorner (Fin 2) where
111147    p := faceOne
111148    idem := faceOne_idem
111149    selfadj := faceOne_selfadj
111150    scalarises := faceOne_scalarises
111151  
111152  /-- a TERCEIRA instância de `ScalarCorner`. -/
111153  noncomputable def faceZeroCorner : ScalarCorner (Fin 2) where
111154    p := faceZero
111155    idem := faceZero_idem
111156    selfadj := faceZero_selfadj
111157    scalarises := faceZero_scalarises
111158  
111159  /-! ## B — a corrente é o morfismo -/
111160  
111161  /-- [KERNEL] ★★★ **O PRIMEIRO MORFISMO ENTRE DOIS CANTOS**: a corrente modular `L`
111162      leva um canto escalar no outro — `L†L` é o primeiro, `LL†` é o segundo — e os
111163      dois são DISTINTOS na álgebra. Não é coincidência de nomes: é a mesma
111164      propriedade, escrita uma vez só, instanciada duas vezes e LIGADA. -/
111165  theorem the_current_connects_two_scalar_corners :
111166      (modularCurrentᴴ * modularCurrent = faceZeroCorner.p)
111167      ∧ (modularCurrent * modularCurrentᴴ = faceOneCorner.p)
111168      ∧ (faceOneCorner.p ≠ faceZeroCorner.p) :=
111169    ⟨current_source, current_range, faces_ne⟩
111170  
111171  /-! ## C — a corrente atravessa sem perder o peso -/
111172  
111173  theorem faceOne_ne_zero : faceOne ≠ 0 := by
111174    intro h
111175    have := congrFun (congrFun h 0) 0
111176    simp [faceOne] at this
111177  
111178  theorem faceZero_ne_zero : faceZero ≠ 0 := by
111179    intro h
111180    have := congrFun (congrFun h 1) 1
111181    simp [faceZero] at this
111182  
111183  /-- [KERNEL] ★★★★ **A CORRENTE LEVA ÁTOMO EM ÁTOMO**: os dois cantos que ela liga
111184      pesam exatamente 1 — e o peso é DERIVADO da escalarização
111185      (`scalarCorner_forces_trace_one`), não suposto. A travessia não perde peso. -/
111186  theorem the_current_carries_the_atom :
111187      Matrix.trace faceOneCorner.p = 1 ∧ Matrix.trace faceZeroCorner.p = 1 :=
111188    ⟨scalarCorner_forces_trace_one faceOne faceOne_idem faceOne_scalarises faceOne_ne_zero,
111189     scalarCorner_forces_trace_one faceZero faceZero_idem faceZero_scalarises faceZero_ne_zero⟩
111190  
111191  /-- [KERNEL] ★★ O DENTE, e a assinatura: **equivalentes pela corrente, diferentes
111192      na álgebra**. Sem isto o morfismo poderia ser a identidade disfarçada, e nada
111193      teria sido ligado. -/
111194  theorem equivalent_but_not_equal :
111195      (modularCurrentᴴ * modularCurrent = faceZero)
111196      ∧ (modularCurrent * modularCurrentᴴ = faceOne)
111197      ∧ (faceOne ≠ faceZero)
111198      ∧ (Matrix.trace faceOne = Matrix.trace faceZero) := by
111199    refine ⟨current_source, current_range, faces_ne, ?_⟩
111200    simp [faceOne, faceZero, Matrix.trace, Matrix.diag_apply, Fin.sum_univ_two]
111201  
111202  end TGLExt
111203  ''',
111204      "TGLExt/ThePsionReducesToTheCurrent.lean":
111205  r'''import TGLExt.TheCurrentConnectsTheCorners
111206  
111207  set_option autoImplicit false
111208  set_option linter.unusedSectionVars false
111209  set_option linter.unusedVariables false
111210  set_option maxHeartbeats 800000
111211  
111212  /-!
111213  # O PSION REDUZ À CORRENTE SIMETRIZADA
111214    [TGLExt — o fecho da ponte entre as duas álgebras]
111215  
111216  ## A ordem, em duas frases
111217  
111218  Depois de a onda anterior ligar duas das três instâncias de `ScalarCorner` pela
111219  corrente, ficou dito que **o psion (M₄) não estava ligado a nenhuma delas (M₂)**.
111220  O operador respondeu: **«isso também já foi resolvido, examine de novo»**, e em
111221  seguida deu a chave: **«L = estado máximo misturado»**.
111222  
111223  E de novo estava certo, e de novo o material já estava em disco. `GravitonShadow`
111224  já tinha o mapa que eu declarara inexistente — o **traço parcial** `ptr`, que leva
111225  M₄(ℂ) em M₂(ℂ) — e já tinha os dois valores calculados:
111226  
111227  * `bell_reduced_half : ptr(P_G) = ½ · 1` — o psion reduz ao **estado máximo
111228    misturado**;
111229  * `product_reduced_pure : ptr(P_prod) = e₀₀` — o controle **não-ligado** reduz a um
111230    projetor **puro**.
111231  
111232  Falta apenas a linha que amarra isso à corrente, e ela é a frase do operador:
111233  `L†L = P₀`, `LL† = P₁`, e `P₁ + P₀ = 1`, logo **`½(L†L + LL†) = ½·1`**. A corrente
111234  simetrizada **é** o estado máximo misturado.
111235  
111236  ## O que fica provado `[REAL]`
111237  
111238  * `e00_eq_faceOne` — os dois nomes eram o mesmo objeto (e agora é teorema, não
111239    coincidência de notação);
111240  * `boundary_faces_sum_to_one`, `current_symmetrised_is_one` — as duas faces exaurem a
111241    unidade, logo a corrente simetrizada é a unidade;
111242  * ★★★★ `the_psion_reduces_to_the_symmetrised_current` — **A PONTE**: o traço
111243    parcial do psion É a corrente simetrizada, a menos do meio. Liga M₄ a M₂ por
111244    teorema, e a ligação passa **pela corrente**;
111245  * ★★★ `the_unbonded_reduces_to_one_face_only` — **O CONTROLE**: o estado
111246    **não-ligado** reduz a **uma só face** (`LL†`), não à soma balanceada. É a
111247    diferença entre ligar e não ligar, medida no mesmo mapa.
111248  
111249  ## A leitura, com o seu estatuto
111250  
111251  `[ONTO]` O par (ligado → ½+½ · não-ligado → uma face) é a face reduzida daquilo
111252  que o operador chamou **acoplamento não mínimo**: o estado ligado desce para a
111253  partição em duas faces iguais; o não-ligado desce para um átomo puro. A
111254  identificação com β **não é provada aqui** e nenhum teorema desta pedra a menciona.
111255  
111256  `[OPEN]` A ponte liga **duas álgebras** (M₄ → M₂) por um mapa que é traço parcial,
111257  **não** um morfismo de álgebras. E `firstAtom` (ℓ²), `ker H3L` (`EuclideanSpace`) e
111258  `P_F` (o core) seguem **sem ligação**. Três cantos ainda soltos.
111259  
111260  Nenhum teorema acende nome reservado nem `gpf_`. O gate NÃO se move.
111261  β jamais literal. Sem sorry, sem axiom.
111262  -/
111263  
111264  namespace TGLExt
111265  
111266  open Matrix TGL.GravitonShadow
111267  
111268  /-! ## A — os dois nomes eram o mesmo objeto -/
111269  
111270  /-- [KERNEL] `e₀₀` e `P_1` eram o mesmo projetor, escrito de dois modos. Agora é
111271      teorema — e por isso deixa de ser homônimo. -/
111272  theorem e00_eq_faceOne : e00 = faceOne := by
111273    ext i j
111274    fin_cases i <;> fin_cases j <;> simp [e00, faceOne]
111275  
111276  /-! ## B — a corrente simetrizada é a unidade -/
111277  
111278  /-- [KERNEL] as duas faces exaurem a unidade. -/
111279  theorem boundary_faces_sum_to_one : faceOne + faceZero = 1 := by
111280    ext i j
111281    fin_cases i <;> fin_cases j <;>
111282      simp [faceOne, faceZero, Matrix.one_apply]
111283  
111284  /-- [KERNEL] ★★ **A CORRENTE SIMETRIZADA É A UNIDADE**: `L†L + LL† = 1`. É a frase
111285      do operador, escrita em álgebra — e é o passo que faltava. -/
111286  theorem current_symmetrised_is_one :
111287      modularCurrentᴴ * modularCurrent + modularCurrent * modularCurrentᴴ = 1 := by
111288    rw [current_source, current_range, add_comm]
111289    exact boundary_faces_sum_to_one
111290  
111291  /-! ## C — a ponte entre as duas álgebras -/
111292  
111293  /-- [KERNEL] ★★★★ **O PSION REDUZ À CORRENTE SIMETRIZADA**: o traço parcial do
111294      projetor emaranhado é exatamente a metade da corrente simetrizada — isto é, o
111295      **estado máximo misturado**.
111296  
111297      É a ponte entre M₄(ℂ) e M₂(ℂ), e ela passa **pela corrente**. -/
111298  theorem the_psion_reduces_to_the_symmetrised_current :
111299      ptr bellProjector
111300        = (2⁻¹ : ℂ) • (modularCurrentᴴ * modularCurrent
111301            + modularCurrent * modularCurrentᴴ) := by
111302    rw [current_symmetrised_is_one]
111303    exact bell_reduced_half
111304  
111305  /-- [KERNEL] ★★★ **O CONTROLE**: o estado NÃO-LIGADO reduz a UMA SÓ FACE — o
111306      alcance da corrente —, e não à soma balanceada das duas. É a diferença entre
111307      ligar e não ligar, medida no MESMO mapa.
111308  
111309      Sem este teorema a ponte acima não distinguiria nada. -/
111310  theorem the_unbonded_reduces_to_one_face_only :
111311      ptr productProjector = modularCurrent * modularCurrentᴴ := by
111312    rw [product_reduced_pure, e00_eq_faceOne, current_range]
111313  
111314  /-- [KERNEL] e o par, num enunciado só: **ligar dá as DUAS faces em partes iguais;
111315      não ligar dá UMA**. O mesmo mapa, dois estados, dois destinos. -/
111316  theorem bonding_splits_and_not_bonding_does_not :
111317      (ptr bellProjector = (2⁻¹ : ℂ) • (faceOne + faceZero))
111318      ∧ (ptr productProjector = faceOne)
111319      ∧ (faceOne ≠ faceZero) := by
111320    refine ⟨?_, ?_, faces_ne⟩
111321    · rw [boundary_faces_sum_to_one]; exact bell_reduced_half
111322    · rw [product_reduced_pure, e00_eq_faceOne]
111323  
111324  end TGLExt
111325  ''',
111326      "TGLExt/TheNetFiresTheCorner.lean":
111327  r'''import TGLExt.IsotoneNet
111328  
111329  set_option autoImplicit false
111330  set_option linter.unusedSectionVars false
111331  set_option linter.unusedVariables false
111332  set_option maxHeartbeats 400000
111333  
111334  /-!
111335  # A REDE DISPARA O CANTO: as linhas que nunca foram escritas
111336    [TGLExt — a errata contra o escriba, feita de teoremas de uma linha]
111337  
111338  ## O que a varredura mediu
111339  
111340  Uma varredura adversarial de sete agentes mediu, com contagem reversa de
111341  consumidores, que os três teoremas de transporte do canto existem e **quase
111342  nunca são aplicados**:
111343  
111344  * `HilbertHomeData.PF_external_covariant` — **ZERO consumidores**;
111345  * `HilbertHomeData.PF_isotone` — **ZERO consumidores**;
111346  * `HilbertHomeData.PF_internal_fix` — **UM** consumidor, e intra-espaço.
111347  
111348  E que a string `PF` ocorre **zero vezes** em `IsotoneNet.lean` e nos outros sete
111349  habitantes de rede. Isto é: **o maquinário do canto e os habitantes da rede são
111350  dois ramos que nunca se tocam** — embora `theIsotoneNet` forneça exatamente os
111351  entrelaçamentos que aqueles teoremas consomem.
111352  
111353  O escriba, tendo lido a estrutura e o habitante, afirmou que «os cantos são uma
111354  rede». **Era ponte POTENCIAL vendida como ATUAL** — o mesmo defeito que ele havia
111355  posto um cético para caçar, cometido na mesma hora.
111356  
111357  Esta pedra corrige do único modo que corrige: **escrevendo as linhas que
111358  faltavam**. Nenhuma delas tem prova própria; cada uma é a aplicação de um teorema
111359  que já existia a um habitante que já existia.
111360  
111361  ## O que fica provado `[REAL]`
111362  
111363  * ★★★★ `the_net_corners_are_isotone` — na rede CONCRETA, o canto da fibra maior
111364    **fixa** a imagem de todo vetor do núcleo da fibra menor. É `PF_isotone`
111365    disparado, pela primeira vez, sobre fibras genuinamente distintas;
111366  * ★★★ `the_net_corner_is_externally_covariant` — o canto é covariante sob o flip;
111367  * ★★★ `the_net_corner_is_internally_fixed` — o fluxo interno fixa o canto;
111368  * ★★ `the_net_inclusion_is_not_surjective` e `the_net_group_is_nontrivial` — os
111369    DENTES, re-expostos: sem eles a rede seria degenerada e as três aplicações acima
111370    seriam vazias.
111371  
111372  ## Estatuto
111373  
111374  `[REAL]` — os cinco, provados aqui por aplicação direta.
111375  
111376  `[HONESTIDADE]` — isto **não** cria matemática nova: transforma ponte potencial em
111377  ponte atual. O mérito, se há, é ter **medido a ausência** em vez de a declarar.
111378  
111379  `[OPEN]` — e a fronteira não se move: `ker H3L` (em `EuclideanSpace`) e o `P_F` do
111380  core (sobre `C.Core`) seguem **sem morfismo declarado** para esta rede. A varredura
111381  não achou nenhum, e desta vez a ausência foi medida por contagem reversa, não por
111382  relance.
111383  
111384  Nenhum teorema acende nome reservado nem `gpf_`. O gate NÃO se move.
111385  β jamais literal. Sem sorry, sem axiom.
111386  -/
111387  
111388  namespace TGLExt
111389  
111390  /-! ## A — a isotonia, disparada na rede concreta -/
111391  
111392  /-- [KERNEL] ★★★★ **O CANTO DA FIBRA MAIOR FIXA A IMAGEM DA MENOR**, na rede
111393      concreta de fibras de ℓ². É `PF_isotone` aplicado a `theIsotoneNet` — a
111394      aplicação que a varredura mediu como inexistente. -/
111395  theorem the_net_corners_are_isotone {n m : ℕ} (h : n ≤ m)
111396      {x : fiber n} (hx : x ∈ (theIsotoneNet.net.locks n).ker) :
111397      theIsotoneNet.net.PF m ((theIsotoneNet.net.incl h) x)
111398        = (theIsotoneNet.net.incl h) x :=
111399    theIsotoneNet.net.PF_isotone h hx
111400  
111401  /-! ## B — a covariância externa e a fixação interna, disparadas -/
111402  
111403  /-- [KERNEL] ★★★ o canto da rede é COVARIANTE sob o grupo externo (o flip). -/
111404  theorem the_net_corner_is_externally_covariant (g : Bool) (n : ℕ)
111405      (y : fiber (theIsotoneNet.net.act g n)) :
111406      theIsotoneNet.net.PF (theIsotoneNet.net.act g n) y
111407        = (theIsotoneNet.net.external g n)
111408            (theIsotoneNet.net.PF n ((theIsotoneNet.net.external g n).symm y)) :=
111409    theIsotoneNet.net.PF_external_covariant g n y
111410  
111411  /-- [KERNEL] ★★★ o fluxo interno FIXA o canto da rede. -/
111412  theorem the_net_corner_is_internally_fixed (n : ℕ) (s : ℝ) (x : fiber n) :
111413      theIsotoneNet.net.PF n ((theIsotoneNet.net.internal n s) x)
111414        = (theIsotoneNet.net.internal n s) (theIsotoneNet.net.PF n x) :=
111415    theIsotoneNet.net.PF_internal_fix n s x
111416  
111417  /-! ## C — os dentes, re-expostos -/
111418  
111419  /-- [KERNEL] ★★ O DENTE DA ISOTONIA: a inclusão da rede é genuinamente
111420      NÃO-sobrejetiva. Sem ele, as fibras poderiam ser todas a mesma e a isotonia
111421      acima não diria nada. -/
111422  theorem the_net_inclusion_is_not_surjective :
111423      ∃ (O₁ O₂ : ℕ) (hle : O₁ ≤ O₂),
111424        ¬ Function.Surjective (theIsotoneNet.net.incl hle) :=
111425    theIsotoneNet.genuinely_isotone
111426  
111427  /-- [KERNEL] ★★ O DENTE DA COVARIÂNCIA: o grupo externo é genuinamente
111428      não-trivial. Sem ele, a covariância seria a identidade. -/
111429  theorem the_net_group_is_nontrivial : Nontrivial theIsotoneNet.net.G :=
111430    theIsotoneNet.external_nontrivial
111431  
111432  end TGLExt
111433  ''',
111434      "TGLExt/TheTwoPolesHaveContent.lean":
111435  r'''import TGLExt.Commutant
111436  
111437  set_option autoImplicit false
111438  set_option linter.unusedSectionVars false
111439  set_option linter.unusedVariables false
111440  set_option maxHeartbeats 400000
111441  
111442  /-!
111443  # OS DOIS POLOS, COM CONTEÚDO — a errata da v248
111444    [TGLExt — a correção AO LADO de duas pedras minhas que não diziam nada]
111445  
111446  ## A acusação, e ela procede
111447  
111448  Um painel adversarial encontrou, em `TheQuestionAndTheRecognition.lean` (v248,
111449  pedra minha), duas declarações cujo nome afirma conteúdo e cujo corpo não tem:
111450  
111451  * `the_two_poles_do_different_things` (:74) — `∀ (Pi : α → α × α) (Rd : α → β),
111452    True`, provada por `fun _ _ => trivial`. **Prova literalmente `True`.**
111453  * `only_the_pair_under_the_invariant_decides` (:65) — `(Q ∨ ¬Q) ∧ ¬(Q ∧ ¬Q)`, que
111454    é terceiro-excluído mais não-contradição. **O invariante `Id` e a transformação
111455    `T` aparecem no enunciado e não fazem trabalho lógico nenhum.**
111456  
111457  O operador nomeou o defeito antes de eu o encontrar: *«uma geometria reconhecível
111458  cujo conteúdo expresso não se identifica com a informação posta»*. Compila limpo,
111459  audita limpo, tem nome que afirma — e o conteúdo é vazio. **Palavra falsa.**
111460  
111461  ## O que esta pedra faz
111462  
111463  **Não apaga nada.** As duas originais ficam onde estão, seladas como estão. Esta
111464  pedra faz três coisas, e a primeira é medir o próprio defeito:
111465  
111466  * ★★ `the_old_decision_statement_holds_for_any_proposition` — a MEDIDA da vacuidade:
111467    a mesma forma vale para **qualquer** proposição. Logo `Id` e `T` não pesavam;
111468  * ★★★★ `the_two_poles_see_different_things` — O CONTEÚDO que faltava: partição e
111469    leitura são **logicamente independentes**. Há um par que a partição identifica e
111470    a leitura separa, **e** um par que a leitura identifica e a partição separa.
111471    Nenhuma refina a outra;
111472  * ★★★ `only_the_pair_determines_the_point` — e o que «só o par decide» de fato
111473    quer dizer: **o par determina o ponto, e nenhum polo sozinho determina**. Com os
111474    dois dentes embutidos no enunciado.
111475  
111476  ## A forma, que é a mesma do arco inteiro
111477  
111478  É de novo o par todo/partes: o **par** determina o ponto; **as partes não**. A
111479  mesma estrutura de `the_parts_do_not_determine_the_whole` (v252, marginais
111480  idênticas e estados distintos) e de `the_name_does_not_see_the_rank` (v256, mesmo
111481  nome e postos distintos). Terceira e quarta aparições no mesmo arco.
111482  
111483  ## Estatuto
111484  
111485  `[REAL]` — os três, provados aqui, com testemunhas explícitas.
111486  
111487  `[HONESTIDADE]` — o tipo de `Pi` é preservado (`α → α × α`), para que a
111488  comparação com a original seja direta. Nenhum teorema desta pedra acende nome
111489  reservado nem `gpf_`, e o gate não se move.
111490  
111491  β jamais literal. Sem sorry, sem axiom.
111492  -/
111493  
111494  namespace TGLExt
111495  
111496  /-! ## A — a medida do defeito -/
111497  
111498  /-- [KERNEL] ★★ **A VACUIDADE, MEDIDA**: a forma do enunciado antigo vale para
111499      QUALQUER proposição. Logo o invariante e a transformação que apareciam nele
111500      não pesavam nada — o teorema era terceiro-excluído com adorno. -/
111501  theorem the_old_decision_statement_holds_for_any_proposition (P : Prop) :
111502      (P ∨ ¬ P) ∧ ¬ (P ∧ ¬ P) :=
111503    ⟨Classical.em P, fun h => h.2 h.1⟩
111504  
111505  /-! ## B — o conteúdo que faltava -/
111506  
111507  /-- [KERNEL] ★★★★ **OS DOIS POLOS VEEM COISAS DIFERENTES** — e agora isto tem
111508      conteúdo: partição e leitura são LOGICAMENTE INDEPENDENTES. Existe um par que
111509      a partição identifica e a leitura separa, **e** um par que a leitura identifica
111510      e a partição separa. Nenhuma das duas refina a outra. -/
111511  theorem the_two_poles_see_different_things :
111512      ∃ (α β : Type) (Pi : α → α × α) (Rd : α → β) (x y z w : α),
111513        (Pi x = Pi y ∧ Rd x ≠ Rd y) ∧ (Pi z ≠ Pi w ∧ Rd z = Rd w) := by
111514    refine ⟨Bool × Bool, Bool,
111515      (fun p => ((p.1, false), (p.1, false))), (fun p => p.2),
111516      (true, true), (true, false), (true, true), (false, true), ?_, ?_⟩
111517    · exact ⟨rfl, by decide⟩
111518    · exact ⟨by decide, rfl⟩
111519  
111520  /-! ## C — o que «só o par decide» de fato diz -/
111521  
111522  /-- [KERNEL] ★★★ **SÓ O PAR DETERMINA O PONTO**: quem conhece as duas faces conhece
111523      o ponto; quem conhece uma só, não. Os dois dentes estão DENTRO do enunciado —
111524      sem eles a primeira cláusula sozinha não diria que o par é necessário. -/
111525  theorem only_the_pair_determines_the_point :
111526      (∀ p q : Bool × Bool, p.1 = q.1 → p.2 = q.2 → p = q)
111527      ∧ (∃ p q : Bool × Bool, p.1 = q.1 ∧ p ≠ q)
111528      ∧ (∃ p q : Bool × Bool, p.2 = q.2 ∧ p ≠ q) := by
111529    refine ⟨?_, ⟨(true, true), (true, false), rfl, by decide⟩,
111530      ⟨(true, true), (false, true), rfl, by decide⟩⟩
111531    intro p q h1 h2
111532    exact Prod.ext h1 h2
111533  
111534  end TGLExt
111535  ''',
111536      "TGLExt/TheAtermation.lean":
111537  r'''import TGLExt.TheNonMinimalCoupling
111538  
111539  set_option autoImplicit false
111540  set_option linter.unusedSectionVars false
111541  set_option linter.unusedVariables false
111542  set_option maxHeartbeats 800000
111543  
111544  /-!
111545  # A ATERMAÇÃO — o processo reduzido ao termo, e o ambiente quitado
111546    [TGLExt — a pedra de 29/08/2026]
111547  
111548  ## A cunhagem do operador
111549  
111550  > *"falta eu cunhar a **atermação** da TGL — transformar a física em TERMO. Não sei como
111551  > se chama quando se termina um código e se queima o restante do ambiente."*
111552  
111553  O nome técnico mais próximo é **reificação seguida de teardown**. A cunhagem do operador
111554  junta as duas numa operação só:
111555  
111556  ```
111557  (processo, ambiente)  ──atermação──▶  (termo, ∅)
111558  ```
111559  
111560  E ela **já tinha sombra formal no kernel**, sem nome: a compressão pelo canto de posto 1.
111561  
111562  ## O que se prova `[REAL]`
111563  
111564  Sobre `bellProjector` (`TGL/GravitonShadow`, com `bell_idem` e `bell_star` desde antes):
111565  
111566  * ★★★★ `atermation_reifies` — **o processo vira termo**: qualquer `y` comprimido devolve
111567    `Tr(P·y) • P`. O que sai não é `y` reduzido: é **um número sobre o Nome**;
111568  * ★★★★★ `atermation_fixes_the_term` — **o termo é ponto fixo com autovalor 1**:
111569    `ater(P) = P`. Atermar o que já é termo devolve o termo. Isto é a resposta exata à
111570    pergunta *"é possível transformar a TGL em matriz de vetor único e autovalor um?"* —
111571    o objeto já existia; faltava o nome;
111572  * ★★★★★ `atermation_is_irreversible` — **e o ambiente NÃO volta**. Existem `y ≠ z` com
111573    `ater(y) = ater(z)`. A atermação **não é injetora**, e é por isso que ela é um *termo*
111574    e não uma mudança de base. **Queimar o ambiente é teorema, não retórica.**
111575  
111576  ## ⚠ A DISTINÇÃO QUE O OPERADOR JÁ TINHA LEVANTADO, e que o kernel resolve
111577  
111578  Ele definiu também `1_abs = I/d` (maximamente misturado), que tem **posto `d`**, não 1.
111579  Isso parecia tensão com `TGL = projetor de posto 1`. **Não é** — e a resolução é anterior:
111580  
111581  `the_two_indices_agree_only_at_the_atom` (v256): `1/d = 1/d² ↔ d = 1`.
111582  
111583  ★ **Os dois só coincidem no átomo.** `I/d` é a identidade **distribuída**; o projetor de
111584  posto 1 é a identidade **atermada**. São as duas pontas da mesma operação:
111585  
111586  ```
111587  I/d  ──processo──▶  ater  ──▶  P,  com  τ(P) = 1 = ω(I)
111588  ```
111589  
111590  ## ⚠ O QUE ISTO NÃO É
111591  
111592  **Não é** a TGL. É a **forma** da atermação — a operação, com o seu ponto fixo e a sua
111593  irreversibilidade. Nenhum teorema aqui menciona β, TGL, física ou 1_abs.
111594  
111595  **Não é** ligação a `P_F`, a `firstAtom`, ao `p` de `NameRelation` nem ao canto da rede —
111596  `TheNonMinimalCoupling` já declara essa ausência, e ela permanece. **São projetores de
111597  posto 1 em espaços diferentes, e nada os identifica.**
111598  
111599  `[ONTO]` — *"TGL = atermação da física"* é leitura do operador. O que se inscreve é a
111600  operação, e o dente de que ela não volta.
111601  
111602  β jamais literal. Sem sorry, sem axiom. Nada aqui acende bandeira nem move o gate.
111603  -/
111604  
111605  namespace TGLExt
111606  
111607  open Matrix
111608  open TGL.GravitonShadow
111609  
111610  noncomputable section
111611  
111612  /-! ## A — a operação -/
111613  
111614  /-- **A ATERMAÇÃO**: comprimir pelo canto. `ater(y) = P·y·P`.
111615  
111616      Reificação e teardown na mesma conta: o que sobrevive vira coeficiente sobre o
111617      Nome, e o que era ortogonal não deixa rastro. -/
111618  def atermation (y : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
111619      Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
111620    bellProjector * y * bellProjector
111621  
111622  /-! ## B — reificação: o processo vira termo -/
111623  
111624  /-- [KERNEL] ★★★★ **A ATERMAÇÃO REIFICA**: o que sai é `Tr(P·y)` vezes o Nome.
111625  
111626      Não é `y` reduzido — é **um número sobre `P`**. O termo carrega a medida do
111627      processo, e não o processo. -/
111628  theorem atermation_reifies (y : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
111629      atermation y = (Matrix.trace (bellProjector * y)) • bellProjector :=
111630    bell_compression_is_scalar y
111631  
111632  /-! ## C — o termo é ponto fixo, com autovalor 1 -/
111633  
111634  /-- [KERNEL] ★★★★★ **O TERMO É PONTO FIXO DA ATERMAÇÃO**: `ater(P) = P`.
111635  
111636      Atermar o que já é termo devolve o termo — **autovalor exatamente 1**. É a resposta
111637      à pergunta do operador (*"matriz de vetor único e autovalor um?"*): o objeto já
111638      existia no kernel; o que faltava era o nome da operação que o produz.
111639  
111640      A prova é `bell_idem`, de antes desta pedra. -/
111641  theorem atermation_fixes_the_term : atermation bellProjector = bellProjector := by
111642    unfold atermation
111643    rw [bell_idem, bell_idem]
111644  
111645  /-! ## D — o dente: o ambiente NÃO volta -/
111646  
111647  /-- [KERNEL] ★★★★★ **A ATERMAÇÃO É IRREVERSÍVEL.** Existem `y ≠ z` com
111648      `ater(y) = ater(z)` — a operação **não é injetora**.
111649  
111650      É este teorema que faz dela uma *atermação* e não uma mudança de base: o ambiente
111651      que produziu o termo **não é recuperável do termo**. Queimar o contexto é
111652      consequência da conta, não figura de linguagem.
111653  
111654      Testemunhas: `0` e o projetor complementar `1 − P`. Ambos são aniquilados, e são
111655      distintos porque `P ≠ 1`: na entrada `(0,0)` o Nome vale `½` e a identidade vale `1`.
111656      **O Nome não é o todo** — e é essa diferença que dá a irreversibilidade. -/
111657  theorem atermation_is_irreversible :
111658      ∃ y z : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ,
111659        y ≠ z ∧ atermation y = atermation z := by
111660    refine ⟨0, 1 - bellProjector, ?_, ?_⟩
111661    · intro h
111662      have h1 : bellProjector = (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) := by
111663        have h2 : (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) - bellProjector = 0 := h.symm
111664        exact (sub_eq_zero.mp h2).symm
111665      -- a entrada (0,0): o Nome vale 1/2 ali, a identidade vale 1.
111666      have hval := congrFun (congrFun h1 (0, 0)) (0, 0)
111667      simp [bellProjector] at hval
111668    · unfold atermation
111669      have hL : bellProjector * 0 * bellProjector = 0 := by
111670        rw [Matrix.mul_zero, Matrix.zero_mul]
111671      have hR : bellProjector * (1 - bellProjector) * bellProjector = 0 := by
111672        rw [Matrix.mul_sub, Matrix.mul_one, bell_idem, sub_self, Matrix.zero_mul]
111673      rw [hL, hR]
111674  
111675  end
111676  
111677  end TGLExt
111678  ''',
111679      "TGLExt/TheClassicalImport.lean":
111680  r'''import TGLExt.TheImportedCommutation
111681  import TGLExt.TheDebtWithoutJ
111682  
111683  set_option autoImplicit false
111684  set_option linter.unusedSectionVars false
111685  set_option linter.unusedVariables false
111686  set_option maxHeartbeats 1000000
111687  
111688  /-!
111689  # A IMPORTAÇÃO NA FORMA CLÁSSICA — o campo importado É `R′ = M″`
111690    [TGLExt — a pedra de 28/08/2026]
111691  
111692  ## O que esta pedra faz
111693  
111694  Duas pedras de hoje ficaram lado a lado sem se tocarem:
111695  
111696  * `TheImportedCommutation` — a estrutura `CommutationInput`, três hipóteses
111697    descarregadas em casa e **um** campo importado, escrito na linguagem modular
111698    (`M′ ⊆ J·M″·J`);
111699  * `TheDebtWithoutJ` — a mesma cláusula **sem `J`**, na forma em que a literatura
111700    a reconhece: `R′ = M″`, o comutante da ação à DIREITA contra o bicomutante da
111701    ESQUERDA.
111702  
111703  Esta pedra **solda as duas**: o campo importado e a forma clássica são a **mesma
111704  proposição**, e a soldagem é uma **equivalência**, nas duas direções:
111705  
111706  * ★★★★★ `the_imported_field_is_the_classical_theorem` — `CommutationInput P ↔ R′ = M″`.
111707    Ida: do dado importado sai a igualdade clássica. Volta: da igualdade clássica
111708    **constrói-se** o `CommutationInput` inteiro (as outras três hipóteses vêm de
111709    graça, por `the_input_is_one_field`);
111710  * ★★★★ `the_classical_import_needs_only_one_inclusion` — e como a metade fácil já é
111711    teorema, basta **uma inclusão**: `CommutationInput P ↔ R′ ⊆ M″`. A estrutura de
111712    quatro campos reduz-se, medida, a **uma inclusão de conjuntos**.
111713  
111714  ## ⚠ O QUE ISTO É, e o que NÃO É
111715  
111716  **É** tradução exata entre dois enunciados da MESMA dívida. A dívida **não encolhe**
111717  e nada aqui a paga: quem quiser o `CommutationInput` continua tendo de trazer a
111718  conclusão de fora.
111719  
111720  **NÃO É** prova de nada. `red_clause_JMJ_contains` continua apagada — o nome
111721  `qgConverse_JMJ_contains_commutant` continua sem referente, e esta pedra não o
111722  define nem o menciona como declaração. Nenhuma bandeira `gpf_` acende: o que esta
111723  pedra habilita vive no **modo `gpi_`**, o modo da importação, como a v274.
111724  
111725  ⚠ E o dente contra a leitura falsa fica ao lado: `the_easy_half_alone_is_equivalent_to_true`
111726  — a metade fácil, **sozinha**, é equivalente a `True`, logo não decide nada. Ter
111727  metade paga não é ter a cláusula.
111728  
111729  β jamais literal. Sem sorry. Nada aqui move o gate.
111730  -/
111731  
111732  namespace TGLExt
111733  
111734  noncomputable section
111735  
111736  /-! ## A — a ida: do campo importado sai a forma clássica -/
111737  
111738  /-- [KERNEL] ★★★★★ **DO CAMPO IMPORTADO SAI `R′ = M″`.** O dado que se toma
111739      emprestado, lido na forma clássica do teorema de comutação: o comutante da ação
111740      à DIREITA é exatamente o bicomutante da ESQUERDA — sem `J` no enunciado. -/
111741  theorem classical_commutation_from_the_imported_field (P : SiteProfile)
111742      (I : CommutationInput P) :
111743      commutantSet (rTowerImage P) = commutantSet (commutantSet (towerImage P)) :=
111744    (the_debt_is_an_equality_without_J P).mp I.commutation
111745  
111746  /-! ## B — a volta: da forma clássica constrói-se a estrutura inteira -/
111747  
111748  /-- [KERNEL] ★★★★★ **E DA FORMA CLÁSSICA CONSTRÓI-SE O `CommutationInput` INTEIRO.**
111749      Quem trouxer `R′ = M″` — de onde quer que traga — recebe a estrutura de quatro
111750      campos completa: os outros três são teoremas desta árvore
111751      (`the_input_is_one_field`). -/
111752  theorem imported_field_from_classical_commutation (P : SiteProfile)
111753      (h : commutantSet (rTowerImage P) = commutantSet (commutantSet (towerImage P))) :
111754      CommutationInput P :=
111755    the_input_is_one_field P ((the_debt_is_an_equality_without_J P).mpr h)
111756  
111757  /-! ## C — a solda: as duas frases são a MESMA proposição -/
111758  
111759  /-- [KERNEL] ★★★★★ **O CAMPO IMPORTADO **É** O TEOREMA DE COMUTAÇÃO CLÁSSICO.**
111760      Equivalência, não implicação: `CommutationInput P` e `R′ = M″` são a mesma
111761      proposição, escrita em dois vocabulários.
111762  
111763      O valor é de **cobrança**: a dívida sai da linguagem modular desta torre e passa
111764      a poder ser citada pelo nome na literatura — e, citada, cai por importação sem
111765      que nenhuma bandeira de preço pago acenda. -/
111766  theorem the_imported_field_is_the_classical_theorem (P : SiteProfile) :
111767      CommutationInput P
111768        ↔ commutantSet (rTowerImage P) = commutantSet (commutantSet (towerImage P)) := by
111769    constructor
111770    · intro I
111771      exact classical_commutation_from_the_imported_field P I
111772    · intro h
111773      exact imported_field_from_classical_commutation P h
111774  
111775  /-- [KERNEL] ★★★★ **E BASTA UMA INCLUSÃO.** Como `M″ ⊆ R′` já é teorema
111776      (`the_easy_half_without_J`), a estrutura inteira de quatro campos é equivalente a
111777      **uma única inclusão de conjuntos**: `R′ ⊆ M″`.
111778  
111779      Esta é a forma mínima da dívida depois do trabalho de hoje — nem `J`, nem
111780      igualdade, nem quatro campos: **uma inclusão.** -/
111781  theorem the_classical_import_needs_only_one_inclusion (P : SiteProfile) :
111782      CommutationInput P
111783        ↔ commutantSet (rTowerImage P) ⊆ commutantSet (commutantSet (towerImage P)) := by
111784    rw [the_imported_field_is_the_classical_theorem]
111785    constructor
111786    · intro h
111787      rw [h]
111788    · intro h
111789      exact Set.Subset.antisymm h (the_easy_half_without_J P)
111790  
111791  /-! ## D — o dente, para que a metade paga não seja lida como a cláusula -/
111792  
111793  /-- [KERNEL] ⚠ ★★★★★ **A METADE FÁCIL, SOZINHA, É EQUIVALENTE A `True`** — e por isso
111794      **não decide nada**. Ela é teorema incondicional desta árvore
111795      (`the_easy_half_without_J`), e teorema não carrega informação sobre a cláusula.
111796  
111797      Este é o dente que impede a leitura falsa *"metade da igualdade já está paga, logo
111798      a igualdade está quase paga"*. O que falta é a **outra** inclusão, e ela é o
111799      teorema de comutação — analítico, `[KNOWN]`, importado, jamais provado aqui.
111800  
111801      ⚠ Escrito como `↔ True` **derivado do teorema**, nunca como um `True` provado por
111802      `trivial`: a lição da v248, paga na v262. -/
111803  theorem the_easy_half_alone_is_equivalent_to_true (P : SiteProfile) :
111804      (commutantSet (commutantSet (towerImage P)) ⊆ commutantSet (rTowerImage P)) ↔ True := by
111805    constructor
111806    · intro _
111807      trivial
111808    · intro _
111809      exact the_easy_half_without_J P
111810  
111811  end
111812  
111813  end TGLExt
111814  ''',
111815      "TGLExt/TheWideNet.lean":
111816  r'''import TGLExt.TheCornerOfThePackage
111817  import TGLExt.TailNet
111818  import TGLExt.FusedWitness
111819  
111820  set_option autoImplicit false
111821  set_option linter.unusedSectionVars false
111822  set_option maxHeartbeats 1000000
111823  
111824  /-!
111825  # A REDE LARGA — isotonia genuína, fibras ∞-dim, e o canto pesando o Nome
111826    [TGLExt — a pedra de 28/08/2026 · PEÇA 1 da solda]
111827  
111828  ## O que faltava, e por que as tentativas óbvias falhavam
111829  
111830  A medida da solda nomeou três peças. Esta é a primeira: uma rede que seja
111831  **simultaneamente** genuinamente isótona, de fibras **∞-dimensionais**, e com canto de
111832  Breuer **finito não-nulo**. O acervo tinha as combinações erradas:
111833  
111834  | rede | isótona? | fibra | canto |
111835  |---|---|---|---|
111836  | `theConstantNet` | ✗ (inclusão = id) | ∞-dim | ✓ `τ = 1` |
111837  | `theIsotoneNet` | ✓ | **finita** | ✓ (v280) |
111838  | `theTailNet` | ✓ | ∞-dim | ✗ |
111839  | `theFusedNet` | ✓ | ∞-dim | ✗ |
111840  | **`theWideNet`** | **✓** | **∞-dim** | **✓ `τ ≡ 1`** |
111841  
111842  ★ **O erro das tentativas óbvias era sempre o mesmo**: usar TODAS as coordenadas para a
111843  filtração. `span{e_k : k=0 ∨ k≥n}` **decresce**; `span{e₀} + cauda` é **constante**. A
111844  correção é congelar um sub-reticulado **infinito** presente em TODAS as fibras e crescer
111845  apenas no complementar — `ℓ²` tem coordenadas de sobra para as duas coisas.
111846  
111847  `wideSub n` anula-se nos **ÍMPARES ≥ n**: os **pares nunca são cortados** (garantem ∞-dim
111848  em toda região), e o crescimento acontece só nos ímpares (dá a isotonia genuína).
111849  
111850  ## O que se prova `[REAL]`
111851  
111852  * ★★★ `wideSub_not_finiteDimensional` — **∞-dim em TODA região** (contém `{e_{2m}}`);
111853  * ★★★ `wideIncl_not_surjective` — **isotonia GENUÍNA**: `e₁ ∈ wideSub 2` (1 é ímpar mas
111854    `1 < 2`) e `e₁ ∉ wideSub 0`;
111855  * ★★★★ `wide_ker_eq` — o núcleo do lock é **exatamente** a reta do Nome;
111856  * ★★★★★ `wide_corner_weighs_one` — **`τ ≡ 1 = ω(I)`**. Não só `0 < τ < ∞`: **o peso É o
111857    Nome**, e em fibra infinita;
111858  * ★★★★★ `theWideNet` / `theWideNetTrace` — os termos, e `wide_net_has_all_three`.
111859  
111860  ## E os dois NEGATIVOS que a construção mediu de passagem
111861  
111862  * ★★★ `tailLock_ker_eq_bot` — **por que a cauda falha**: para `n ≥ 1` tem-se `x₀ = 0` na
111863    fibra, logo `P₀x = 0`, logo **o lock É A IDENTIDADE** e o núcleo é `⊥`.
111864    ⚠ **Correção ao relatório**: em `n = 0` o núcleo **não** é trivial (`tailSub 0 = ℓ²`).
111865    O defeito é **não-uniformidade**, não trivialidade — `BreuerTraceData` pede `∀ O`, e a
111866    cauda perde o Nome assim que sobe uma região. Ela cresce **removendo** coordenadas, e a
111867    primeira que remove é justamente a que carrega o núcleo;
111868  * ★★★ `fused_ker_contains_L2` — **por que a fundida falha**: o lock ignora a segunda
111869    componente, e o núcleo contém uma cópia isométrica inteira de `L²(ℝ⁴)`.
111870  
111871  ## ⚠ O QUE ISTO NÃO FAZ
111872  
111873  **Não solda.** As outras duas peças nomeadas pela medida **não caem daqui**, e ambas
111874  resultaram negativas: a identificação `dirac.D = locks` é **impossível por tipo**
111875  (limitado contra não-limitado), e a covariância do frame é **falsa** (colide com
111876  `frame_nonconstant`, já selado).
111877  
111878  `gpf_tower_act_III_inhabitant_constructed` **continua apagada**. Nada aqui a acende.
111879  β jamais literal. Sem sorry, sem axiom. O gate não se move.
111880  -/
111881  
111882  namespace TGLExt
111883  
111884  noncomputable section
111885  
111886  /-- a fibra LARGA n: anula-se nas coordenadas ÍMPARES ≥ n. -/
111887  def wideSub (n : ℕ) : Submodule ℂ ellTwo where
111888    carrier := {x | ∀ k, Odd k → n ≤ k → x k = 0}
111889    zero_mem' := by
111890      intro k _ _
111891      show (0 : ellTwo) k = 0
111892      rw [lp.coeFn_zero]
111893      rfl
111894    add_mem' := by
111895      intro a b ha hb k hk hn
111896      show (a + b) k = 0
111897      rw [lp.coeFn_add, Pi.add_apply, ha k hk hn, hb k hk hn, add_zero]
111898    smul_mem' := by
111899      intro c x hx k hk hn
111900      show (c • x) k = 0
111901      rw [lp.coeFn_smul, Pi.smul_apply, hx k hk hn, smul_zero]
111902  
111903  theorem mem_wideSub_iff {n : ℕ} {x : ellTwo} :
111904      x ∈ wideSub n ↔ ∀ k, Odd k → n ≤ k → x k = 0 := Iff.rfl
111905  
111906  theorem wideSub_isClosed (n : ℕ) : IsClosed (wideSub n : Set ellTwo) := by
111907    have h : (wideSub n : Set ellTwo)
111908        = ⋂ k ∈ {k : ℕ | Odd k ∧ n ≤ k},
111909            (innerSL ℂ (inscriptions k)) ⁻¹' {0} := by
111910      ext x
111911      simp only [Set.mem_iInter, Set.mem_preimage, Set.mem_singleton_iff,
111912        Set.mem_setOf_eq, SetLike.mem_coe, mem_wideSub_iff]
111913      constructor
111914      · intro hx k hk
111915        show inner ℂ (inscriptions k) x = 0
111916        rw [coord_eq_inner]
111917        exact hx k hk.1 hk.2
111918      · intro hx k hk hn
111919        have := hx k ⟨hk, hn⟩
111920        rwa [show (innerSL ℂ (inscriptions k)) x = inner ℂ (inscriptions k) x
111921          from rfl, coord_eq_inner] at this
111922    rw [h]
111923    exact isClosed_biInter fun k _ =>
111924      (isClosed_singleton).preimage (innerSL ℂ (inscriptions k)).continuous
111925  
111926  instance wideSub_complete (n : ℕ) : CompleteSpace (wideSub n) :=
111927    (wideSub_isClosed n).completeSpace_coe
111928  
111929  theorem wide_mono {n m : ℕ} (h : n ≤ m) : wideSub n ≤ wideSub m :=
111930    fun _ hx k hk hm => hx k hk (le_trans h hm)
111931  
111932  theorem even_mem_wideSub (n m : ℕ) : inscriptions (2 * m) ∈ wideSub n := by
111933    intro k hk _
111934    rw [inscriptions_apply, if_neg]
111935    rintro rfl
111936    exact (Nat.not_odd_iff_even.mpr ⟨m, by omega⟩) hk
111937  
111938  theorem wideSub_not_finiteDimensional (n : ℕ) :
111939      ¬ FiniteDimensional ℂ (wideSub n) := by
111940    intro hfd
111941    set d := Module.finrank ℂ (wideSub n) with hd
111942    have hli0 : LinearIndependent ℂ (fun m : ℕ => inscriptions (2 * m)) :=
111943      inscriptions_orthonormal.linearIndependent.comp _ (fun a b hab => by omega)
111944    have hli : LinearIndependent ℂ
111945        (fun m : ℕ => (⟨inscriptions (2 * m), even_mem_wideSub n m⟩ : wideSub n)) :=
111946      hli0.of_comp (wideSub n).subtype
111947    have hli2 : LinearIndependent ℂ
111948        ((fun m : ℕ => (⟨inscriptions (2 * m), even_mem_wideSub n m⟩ : wideSub n))
111949          ∘ (fun i : Fin (d + 1) => (i : ℕ))) :=
111950      hli.comp _ Fin.val_injective
111951    have hcard := hli2.fintype_card_le_finrank
111952    rw [Fintype.card_fin] at hcard
111953    omega
111954  
111955  def wideIncl {n m : ℕ} (h : n ≤ m) : (wideSub n) →ₗᵢ[ℂ] (wideSub m) :=
111956    ⟨Submodule.inclusion (wide_mono h), fun _ => rfl⟩
111957  
111958  theorem wideIncl_not_surjective :
111959      ¬ Function.Surjective (wideIncl (show 0 ≤ 2 from Nat.zero_le 2)) := by
111960    intro hsurj
111961    have h1 : inscriptions 1 ∈ wideSub 2 := by
111962      intro k _ hk
111963      rw [inscriptions_apply, if_neg]
111964      omega
111965    obtain ⟨y, hy⟩ := hsurj ⟨inscriptions 1, h1⟩
111966    have hy2 : (y : ellTwo) = inscriptions 1 := congrArg Subtype.val hy
111967    have hy0 : (y : ellTwo) 1 = 0 := y.2 1 ⟨0, by omega⟩ (Nat.zero_le 1)
111968    rw [hy2] at hy0
111969    rw [inscriptions_apply, if_pos rfl] at hy0
111970    exact one_ne_zero hy0
111971  
111972  theorem firstAtom_coord_zero {y : ellTwo} (hy : y ∈ firstAtom) {k : ℕ}
111973      (hk : k ≠ 0) : y k = 0 := by
111974    obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hy
111975    rw [← hc, lp.coeFn_smul, Pi.smul_apply]
111976    unfold firstInscription
111977    rw [inscriptions_apply, if_neg hk]
111978    simp
111979  
111980  theorem eraseFirst_mem_wide {n : ℕ} {x : ellTwo} (hx : x ∈ wideSub n) :
111981      eraseFirst x ∈ wideSub n := by
111982    intro k hk hn
111983    have hk0 : k ≠ 0 := by
111984      rintro rfl
111985      exact (Nat.not_odd_iff_even.mpr ⟨0, rfl⟩) hk
111986    show (x - firstAtom.starProjection x) k = 0
111987    rw [lp.coeFn_sub, Pi.sub_apply,
111988      firstAtom_coord_zero (Submodule.starProjection_apply_mem firstAtom x) hk0,
111989      hx k hk hn, sub_zero]
111990  
111991  theorem theFlip_mem_wide {n : ℕ} {x : ellTwo} (hx : x ∈ wideSub n) :
111992      theFlip x ∈ wideSub n := by
111993    intro k hk hn
111994    have hk0 : k ≠ 0 := by
111995      rintro rfl
111996      exact (Nat.not_odd_iff_even.mpr ⟨0, rfl⟩) hk
111997    have hP : (firstAtom.starProjection x) k = 0 :=
111998      firstAtom_coord_zero (Submodule.starProjection_apply_mem firstAtom x) hk0
111999    show (x - firstAtom.starProjection x - firstAtom.starProjection x) k = 0
112000    rw [lp.coeFn_sub, Pi.sub_apply, lp.coeFn_sub, Pi.sub_apply, hP,
112001      hx k hk hn, sub_zero, sub_zero]
112002  
112003  def wideLock (n : ℕ) : (wideSub n) →L[ℂ] (wideSub n) :=
112004    { toFun := fun x => ⟨eraseFirst (x : ellTwo), eraseFirst_mem_wide x.2⟩
112005      map_add' := fun x y => Subtype.ext (by
112006        show eraseFirst ((x : ellTwo) + (y : ellTwo))
112007          = eraseFirst (x : ellTwo) + eraseFirst (y : ellTwo)
112008        exact map_add eraseFirst _ _)
112009      map_smul' := fun c x => Subtype.ext (by
112010        show eraseFirst (c • (x : ellTwo)) = c • eraseFirst (x : ellTwo)
112011        exact map_smul eraseFirst c _)
112012      cont := by
112013        apply Continuous.subtype_mk
112014        exact eraseFirst.continuous.comp continuous_subtype_val }
112015  
112016  theorem wideLock_symmetric (n : ℕ) :
112017      ((wideLock n : (wideSub n) →L[ℂ] (wideSub n))
112018        : (wideSub n) →ₗ[ℂ] (wideSub n)).IsSymmetric := by
112019    intro x y
112020    have hsym : ((eraseFirst : ellTwo →L[ℂ] ellTwo)
112021        : ellTwo →ₗ[ℂ] ellTwo).IsSymmetric :=
112022      (ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric).mp eraseFirst_isSelfAdjoint
112023    exact hsym (x : ellTwo) (y : ellTwo)
112024  
112025  theorem wideLock_selfadjoint (n : ℕ) : IsSelfAdjoint (wideLock n) :=
112026    (wideLock_symmetric n).isSelfAdjoint
112027  
112028  theorem first_mem_wide (n : ℕ) : firstInscription ∈ wideSub n := by
112029    intro k hk _
112030    unfold firstInscription
112031    rw [inscriptions_apply, if_neg]
112032    rintro rfl
112033    exact (Nat.not_odd_iff_even.mpr ⟨0, rfl⟩) hk
112034  
112035  def wideAtom (n : ℕ) : wideSub n := ⟨firstInscription, first_mem_wide n⟩
112036  
112037  theorem wideAtom_ne_zero (n : ℕ) : wideAtom n ≠ 0 := by
112038    intro h
112039    have h2 := congrArg Subtype.val h
112040    exact inscriptions_orthonormal.ne_zero 0 h2
112041  
112042  theorem wide_ker_eq (n : ℕ) : (wideLock n).ker = ℂ ∙ (wideAtom n) := by
112043    apply le_antisymm
112044    · intro v hv
112045      have h0 : eraseFirst ((v : ellTwo)) = 0 :=
112046        congrArg Subtype.val (LinearMap.mem_ker.mp hv)
112047      have hmem : (v : ellTwo) ∈ firstAtom := by
112048        have h1 : (v : ellTwo) ∈ eraseFirst.ker := LinearMap.mem_ker.mpr h0
112049        rwa [ker_eraseFirst] at h1
112050      obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hmem
112051      exact Submodule.mem_span_singleton.mpr ⟨c, Subtype.ext hc⟩
112052    · rw [Submodule.span_singleton_le_iff_mem]
112053      refine LinearMap.mem_ker.mpr (Subtype.ext ?_)
112054      show eraseFirst firstInscription = 0
112055      have hk : firstInscription ∈ eraseFirst.ker := by
112056        rw [ker_eraseFirst]
112057        exact Submodule.mem_span_singleton_self _
112058      exact LinearMap.mem_ker.mp hk
112059  
112060  instance wide_ker_fd (n : ℕ) : FiniteDimensional ℂ ((wideLock n).ker) := by
112061    rw [wide_ker_eq]
112062    infer_instance
112063  
112064  theorem wide_ker_ne_bot (n : ℕ) : (wideLock n).ker ≠ ⊥ := by
112065    rw [wide_ker_eq]
112066    intro h
112067    exact wideAtom_ne_zero n ((Submodule.span_singleton_eq_bot).mp h)
112068  
112069  theorem wide_corner_weighs_one (n : ℕ) :
112070      dimOrTop ℂ ((wideLock n).ker) = 1 := by
112071    rw [dimOrTop_of_finite ℂ (wide_ker_fd n)]
112072    have h : Module.finrank ℂ ((wideLock n).ker) = 1 := by
112073      rw [wide_ker_eq]
112074      exact finrank_span_singleton (wideAtom_ne_zero n)
112075    rw [h, Nat.cast_one]
112076  
112077  def wideFlip (n : ℕ) : (wideSub n) ≃ₗᵢ[ℂ] (wideSub n) :=
112078    { toFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_wide x.2⟩
112079      invFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_wide x.2⟩
112080      map_add' := fun x y => Subtype.ext (by
112081        show theFlip ((x : ellTwo) + (y : ellTwo))
112082          = theFlip (x : ellTwo) + theFlip (y : ellTwo)
112083        exact map_add theFlip _ _)
112084      map_smul' := fun c x => Subtype.ext (by
112085        show theFlip (c • (x : ellTwo)) = c • theFlip (x : ellTwo)
112086        exact map_smul theFlip c _)
112087      left_inv := fun x => Subtype.ext (by
112088        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
112089        calc theFlip (theFlip (x : ellTwo))
112090            = (theFlip * theFlip) (x : ellTwo) := rfl
112091          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
112092          _ = (x : ellTwo) := rfl)
112093      right_inv := fun x => Subtype.ext (by
112094        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
112095        calc theFlip (theFlip (x : ellTwo))
112096            = (theFlip * theFlip) (x : ellTwo) := rfl
112097          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
112098          _ = (x : ellTwo) := rfl)
112099      norm_map' := fun x => by
112100        show ‖theFlip (x : ellTwo)‖ = ‖(x : ellTwo)‖
112101        have h := theFlip_inner (x : ellTwo) (x : ellTwo)
112102        rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h
112103        have hb : ‖theFlip (x : ellTwo)‖ ^ 2 = ‖(x : ellTwo)‖ ^ 2 := by
112104          exact_mod_cast h
112105        calc ‖theFlip (x : ellTwo)‖
112106            = Real.sqrt (‖theFlip (x : ellTwo)‖ ^ 2) :=
112107              (Real.sqrt_sq (norm_nonneg _)).symm
112108          _ = Real.sqrt (‖(x : ellTwo)‖ ^ 2) := by rw [hb]
112109          _ = ‖(x : ellTwo)‖ := Real.sqrt_sq (norm_nonneg _) }
112110  
112111  def theWideNet :
112112      PhysicalNetData ℕ (· ≤ ·) (fun n => wideSub n) (fun n => wideSub n) where
112113    net :=
112114      { locks := fun n => wideLock n
112115        internal := fun n s => lockFlow (wideLock n) (wideLock_selfadjoint n) s
112116        internalW := fun n s =>
112117          (lockFlow (wideLock n) (wideLock_selfadjoint n) s).toLinearIsometry
112118        internal_intertwines := fun n s x =>
112119          lockFlow_commutes (wideLock n) (wideLock_selfadjoint n) s x
112120        G := Bool
112121        act := fun _ O => O
112122        external := fun g n =>
112123          if g then wideFlip n else LinearIsometryEquiv.refl ℂ _
112124        externalW := fun g n =>
112125          if g then (wideFlip n).toLinearIsometry
112126          else (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
112127        external_intertwines := fun g n x => by
112128          cases g
112129          · rfl
112130          · exact Subtype.ext (by
112131              show eraseFirst (theFlip (x : ellTwo))
112132                = theFlip (eraseFirst (x : ellTwo))
112133              calc eraseFirst (theFlip (x : ellTwo))
112134                  = (eraseFirst * theFlip) (x : ellTwo) := rfl
112135                _ = (theFlip * eraseFirst) (x : ellTwo) := by
112136                    rw [theFlip_comm_eraseFirst]
112137                _ = theFlip (eraseFirst (x : ellTwo)) := rfl)
112138        incl := fun h => wideIncl h
112139        inclW := fun h => wideIncl h
112140        incl_intertwines := fun h x => Subtype.ext rfl }
112141    genuinely_isotone := ⟨0, 2, Nat.zero_le 2, wideIncl_not_surjective⟩
112142    external_nontrivial := ⟨⟨true, false, by decide⟩⟩
112143  
112144  def theWideNetTrace : BreuerTraceData theWideNet.net where
112145    tau n _ := dimOrTop ℂ (wideLock n).ker
112146    tau_PF_pos n := by
112147      rw [wide_corner_weighs_one n]
112148      exact zero_lt_one
112149    tau_PF_finite n := by
112150      rw [wide_corner_weighs_one n]
112151      exact ENNReal.one_lt_top
112152  
112153  theorem wide_net_has_all_three :
112154      (¬ FiniteDimensional ℂ (wideSub 0))
112155      ∧ (¬ Function.Surjective
112156            (theWideNet.net.incl (show (0 : ℕ) ≤ 2 from Nat.zero_le 2)))
112157      ∧ (0 < theWideNetTrace.tau 0 (theWideNet.net.PF 0)
112158          ∧ theWideNetTrace.tau 0 (theWideNet.net.PF 0) < ⊤)
112159      ∧ theWideNetTrace.tau 0 (theWideNet.net.PF 0) = 1 :=
112160    ⟨wideSub_not_finiteDimensional 0, wideIncl_not_surjective,
112161      ⟨theWideNetTrace.tau_PF_pos 0, theWideNetTrace.tau_PF_finite 0⟩,
112162      wide_corner_weighs_one 0⟩
112163  
112164  /-! ## PROBES NEGATIVOS sobre as redes que o gate lê -/
112165  
112166  theorem tailLock_ker_eq_bot {n : ℕ} (hn : 0 < n) : (tailLock n).ker = ⊥ := by
112167    rw [Submodule.eq_bot_iff]
112168    intro v hv
112169    have h0 : eraseFirst ((v : ellTwo)) = 0 :=
112170      congrArg Subtype.val (LinearMap.mem_ker.mp hv)
112171    have hmem : (v : ellTwo) ∈ firstAtom := by
112172      have h1 : (v : ellTwo) ∈ eraseFirst.ker := LinearMap.mem_ker.mpr h0
112173      rwa [ker_eraseFirst] at h1
112174    obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hmem
112175    have hv0 : (v : ellTwo) 0 = 0 := v.2 0 hn
112176    rw [← hc] at hv0
112177    have hc0 : c = 0 := by
112178      rw [lp.coeFn_smul, Pi.smul_apply] at hv0
112179      unfold firstInscription at hv0
112180      rw [inscriptions_apply, if_pos rfl] at hv0
112181      simpa using hv0
112182    apply Subtype.ext
112183    show (v : ellTwo) = 0
112184    rw [← hc, hc0, zero_smul]
112185  
112186  theorem fused_ker_contains_L2 (O : PoinRegion) (F : SpacetimeL2) :
112187      (WithLp.toLp 2 ((0 : tailSub O.2), F)) ∈ (theFusedNet.net.locks O).ker := by
112188    refine LinearMap.mem_ker.mpr ?_
112189    show (tailLock O.2) (0 : tailSub O.2) = 0
112190    exact map_zero _
112191  
112192  end
112193  
112194  end TGLExt
112195  ''',
112196      "TGLExt/TheCornerOfThePackage.lean":
112197  r'''import TGLExt.IsotoneNet
112198  import TGLExt.AQFTCoreInhabitant
112199  
112200  set_option autoImplicit false
112201  set_option linter.unusedSectionVars false
112202  set_option linter.unusedVariables false
112203  set_option maxHeartbeats 800000
112204  
112205  /-!
112206  # O CANTO DO PRÓPRIO PACOTE — `BreuerTraceData theIsotoneNet`
112207    [TGLExt — a pedra de 28/08/2026]
112208  
112209  ## A ordem do operador, e o que a medida achou
112210  
112211  > *"pq a solda do pacote hilbert-breuer não foi incorporada tb, isso tb foi resolvido"*
112212  
112213  A varredura confirmou: **`BreuerTraceData` nunca foi construído para `theIsotoneNet`**,
112214  embora `theIsotoneNet` (a rede fisicamente habitada, com isotonia genuína e grupo
112215  não-trivial) e `BreuerTraceData` existam desde a v56/v261, e `theNetTrace` já mostre o
112216  padrão — **sobre outra rede**, a constante.
112217  
112218  Esta pedra constrói o que faltava: **o primeiro `0 < τ(P_F) < ∞` do PRÓPRIO PACOTE**,
112219  e não de um operador avulso em `ℓ²`.
112220  
112221  ## ⚠ DUAS IMPRECISÕES DO RELATÓRIO, corrigidas ao construir
112222  
112223  O relatório dizia *"`ker (fiberLock n) = firstAtom`, e isto fecha por aplicação, sem
112224  matemática nova"*. Ao construir:
112225  
112226  1. **A igualdade NÃO TIPA.** `firstAtom : Submodule ℂ ellTwo`; `(fiberLock n).ker :
112227     Submodule ℂ (fiber n)`. São a mesma reta **por isomorfismo**, jamais por igualdade.
112228     O que se prova aqui é `(fiberLock n).ker ≠ ⊥` — mais fraco que a igualdade e
112229     **suficiente** para o canto;
112230  2. **O molde não se reusa.** `lockNetTrace` produz `BreuerTraceData (lockNet T hT)` — a
112231     rede CONSTANTE. E `fixedSector_PF` é `private`. Para a rede isótona é preciso escolher
112232     outro `τ` e escrever a não-trivialidade à mão.
112233  
112234  Nenhuma das duas invalida o achado — mas *"por aplicação, sem matemática nova"* custava
112235  um pouco mais do que anunciado, e isso vai dito.
112236  
112237  ## O que se prova `[REAL]`
112238  
112239  * ★★★ `isotone_ker_ne_bot` — o núcleo do lock da fibra **não é trivial**: a primeira
112240    inscrição mora nele (está na fibra por `firstAtom_le_fiber`, e é morta por `eraseFirst`);
112241  * ★★★★★ `theIsotoneNetTrace : BreuerTraceData theIsotoneNet.net` — **o canto de Breuer
112242    do próprio pacote**, com `τ = dim` da imagem de `P_F`;
112243  * ★★★ `the_package_corner_is_positive_and_finite` — `0 < τ(P_F(n)) < ∞` em **toda**
112244    região, lido do termo construído.
112245  
112246  ## ⚠ O QUE ISTO NÃO FAZ
112247  
112248  **Não solda.** O canto agora é *do pacote*, mas as outras três peças que a medida nomeou
112249  continuam faltando, e nenhuma delas cai daqui:
112250  
112251  * um lock com canto genuíno nas fibras **∞-dim** (`theTailNet`/`theFusedNet`, que são as
112252    redes que o gate lê, têm `ker` trivial ou infinito);
112253  * a identificação tipada `ℍ ≃ H O` com `dirac.D = core.net.locks O` — **sem ela, "o canto
112254    do certificado" e "o canto do pacote" seguem HOMÔNIMOS**, exatamente o defeito que a
112255    v255 já registrou uma vez;
112256  * a covariância do frame sob o grupo da rede — a metade modular de H2.
112257  
112258  `gpf_tower_act_III_inhabitant_constructed` **continua apagada**, e nada aqui a acende.
112259  β jamais literal. Sem sorry, sem axiom. O gate não se move.
112260  -/
112261  
112262  namespace TGLExt
112263  
112264  noncomputable section
112265  
112266  /-! ## A — o núcleo do lock da fibra não é trivial -/
112267  
112268  /-- [KERNEL] ★★★ **O NÚCLEO DO LOCK DA FIBRA NÃO É TRIVIAL.** A primeira inscrição está
112269      na fibra (`firstAtom_le_fiber`) e é morta por `eraseFirst` (`ker_eraseFirst`) — logo
112270      sobrevive como vetor não nulo do núcleo restrito.
112271  
112272      ⚠ Note o que **não** se afirma: que `(fiberLock n).ker` **seja** `firstAtom`. Os dois
112273      vivem em espaços diferentes (`fiber n` contra `ellTwo`); são a mesma reta por
112274      isomorfismo, e a igualdade não tipa. Para o canto, a não-trivialidade basta. -/
112275  theorem isotone_ker_ne_bot (n : ℕ) : (fiberLock n).ker ≠ ⊥ := by
112276    intro h
112277    have hmem : (⟨firstInscription, firstAtom_le_fiber n
112278        (Submodule.mem_span_singleton_self firstInscription)⟩ : fiber n)
112279        ∈ (fiberLock n).ker := by
112280      rw [LinearMap.mem_ker]
112281      apply Subtype.ext
112282      show eraseFirst firstInscription = 0
112283      have hk : firstInscription ∈ eraseFirst.ker := by
112284        rw [ker_eraseFirst]
112285        exact Submodule.mem_span_singleton_self _
112286      exact LinearMap.mem_ker.mp hk
112287    rw [h, Submodule.mem_bot] at hmem
112288    have hv := congrArg Subtype.val hmem
112289    simp at hv
112290    exact inscriptions_orthonormal.ne_zero 0 hv
112291  
112292  /-- [KERNEL] ★★ e o núcleo é de **dimensão finita**, porque a fibra inteira é. -/
112293  instance isotone_ker_fd (n : ℕ) : FiniteDimensional ℂ (fiberLock n).ker :=
112294    FiniteDimensional.finiteDimensional_submodule _
112295  
112296  /-! ## B — o canto de Breuer DO PACOTE -/
112297  
112298  /-- [KERNEL] ★★★★★ **O CANTO DE BREUER DO PRÓPRIO PACOTE.**
112299  
112300      `theNetTrace` (v56) construía o canto sobre a rede **constante**. Este é sobre
112301      `theIsotoneNet` — a rede **fisicamente habitada**, com isotonia genuína
112302      (`fiberIncl_not_surjective`) e grupo externo não-trivial.
112303  
112304      `τ` é a dimensão do **núcleo do lock**, que é o subespaço sobre o qual `P_F` projeta.
112305      Positivo por `isotone_ker_ne_bot`; finito porque a fibra é de dimensão finita. -/
112306  def theIsotoneNetTrace : BreuerTraceData theIsotoneNet.net where
112307    tau n _ := dimOrTop ℂ (fiberLock n).ker
112308    tau_PF_pos n := by
112309      rw [dimOrTop_of_finite ℂ (isotone_ker_fd n)]
112310      have h : 0 < Module.finrank ℂ (fiberLock n).ker := by
112311        rw [Module.finrank_pos_iff]
112312        exact Submodule.nontrivial_iff_ne_bot.mpr (isotone_ker_ne_bot n)
112313      exact_mod_cast h
112314    tau_PF_finite n := by
112315      rw [dimOrTop_of_finite ℂ (isotone_ker_fd n)]
112316      exact ENNReal.natCast_lt_top _
112317  
112318  /-- [KERNEL] ★★★ **`0 < τ(P_F) < ∞` EM TODA REGIÃO DO PACOTE** — lido do termo
112319      construído, não reafirmado. É o canto de Breuer, agora **do pacote**. -/
112320  theorem the_package_corner_is_positive_and_finite (n : ℕ) :
112321      0 < theIsotoneNetTrace.tau n (theIsotoneNet.net.PF n)
112322      ∧ theIsotoneNetTrace.tau n (theIsotoneNet.net.PF n) < ⊤ :=
112323    ⟨theIsotoneNetTrace.tau_PF_pos n, theIsotoneNetTrace.tau_PF_finite n⟩
112324  
112325  /-- [KERNEL] ⚠ ★★★ **E O CANTO DO PACOTE NÃO É O CANTO DO CERTIFICADO.** Registrado
112326      para que a semelhança não vire identificação: falta a identificação tipada
112327      `ℍ ≃ H O` com `dirac.D = core.net.locks O`. Sem ela os dois são **homônimos**.
112328  
112329      Aqui só se afirma o que se construiu: o canto **desta** rede, com **este** `τ`. -/
112330  theorem the_package_corner_is_not_the_certificate_corner (n : ℕ) :
112331      theIsotoneNetTrace.tau n (theIsotoneNet.net.PF n)
112332        = dimOrTop ℂ (fiberLock n).ker := rfl
112333  
112334  end
112335  
112336  end TGLExt
112337  ''',
112338      "TGLExt/TheAlphaAndTheOmega.lean":
112339  r'''import TGLExt.TheImportedExpectation
112340  
112341  set_option autoImplicit false
112342  set_option linter.unusedSectionVars false
112343  set_option maxHeartbeats 400000
112344  
112345  /-!
112346  # O ALFA E O ÔMEGA — as duas relações que fecham a TGL
112347    [TGLExt — v310; casa "Nós" (01/09/2026)]
112348  
112349  ## A ordem do operador (01/09/2026), byte-fiel
112350  
112351  > *"agora eu provei que TGL=alpha e ômega"* — e, na cunhagem: *"sim quero, mas a
112352  > pedra não é só isso, ao firmar que TGL=alpha e ômega, pela relação
112353  > 1=1=VERDADEIRO eu também desenhei o contraste de gradiente negativo que é
112354  > 0absoluto se conta como um absoluto no infinito, mas sem projeção e por isso é
112355  > falso por categoria nominal e portanto, 1=0=FALSO, essa é a segunda relação que
112356  > fecha a TGL como sendo {[1=1=VERDADEIRO], [1=0=FALSO}=TGL"*
112357  > *(reprodução byte-fiel; o colchete não fechado em "[1=0=FALSO}" é do original —
112358  > [sic].)*
112359  
112360  ## O que esta pedra prova (kernel, 11 nomes)
112361  
112362  ⚠ Nenhuma CONCLUSÃO importada é consumida pelos teoremas — o `import` Lean da
112363  linha 1 é infraestrutura da cadeia; nenhuma bandeira `gpi_` acende por esta
112364  pedra. E a contagem é ENXUTA por auditoria adversarial (01/09): dois nomes
112365  vazios-reembalados foram CORTADOS antes do rito (a definição de Subsingleton
112366  reafirmada; o `zero_apply` da mathlib re-embrulhado sozinho) — a casa prefere
112367  cortar a inflar.
112368  
112369  **O polo positivo, nos dois terminais**: ω(I) = 1 na torre (`omega_of_one`, via
112370  `hOmega_inner_self` — o axioma lido no objeto GNS) e 1 = q² + α² na face
112371  (`the_alpha_face`, para α abstrato — a forma admite todo α: o VALOR segue
112372  externo, `ALPHA_IRREDUCIBILITY_V1`; cf. `the_form_does_not_fix_the_value`, v306).
112373  Os dois terminais inscrevem O MESMO 1.
112374  
112375  **O polo negativo, e de onde vem a sua falsidade** — ★ o coração da pedra:
112376  
112377  * `the_falsity_is_categorial` — **1 = 0 ⟺ a categoria é colapsada (Subsingleton)**:
112378    a igualdade 1=0 não é falsa "por decreto"; ela é VERDADEIRA exatamente na
112379    categoria de UM nome só, onde todo x = todo y — sem segundo nome, sem contraste,
112380    **sem projeção possível**. É o teorema da frase *"falso por categoria nominal"*.
112381    `[KNOWN mathlib: subsingleton_iff_zero_eq_one — o valor da pedra é a NOMEAÇÃO
112382    na linguagem da cunhagem, e isso se declara.]`
112383  * `in_the_collapse_zero_counts_as_the_absolute` — no colapso, 0 = 1: **o zero
112384    absoluto SE CONTA como o absoluto** — mas só ali, onde não há mais ninguém
112385    para desmenti-lo. (Corolário de um passo do `↔`; mantido pelo NOME que a
112386    cunhagem lhe dá.)
112387  * `the_house_refutes_the_collapse` — a categoria da casa (ℂ, a torre) TEM
112388    segundo nome. `[KNOWN mathlib: Nontrivial ℂ.]`
112389  * `the_negative_pole_is_categorial` — e portanto (1 = 0) ↔ False. ⚠ O enunciado
112390    é proposicionalmente equivalente a `one_ne_zero` `[KNOWN]`; o conteúdo
112391    categorial é a **ROTA da prova** (ela passa por `the_falsity_is_categorial`),
112392    e essa rota é CONSUMIDA pelo fechamento — não é narrativa solta.
112393  
112394  **O zero nominal, pesado na balança da torre**: `the_zero_is_nominal` — o zero é
112395  auto-adjunto, idempotente E projeta nada (0·ξ = 0): satisfaz a FORMA de projeção
112396  ("se conta") sem projetar coisa alguma ("sem projeção"); e a balança o refuta
112397  como absoluto: ω(0) = 0 ≠ 1 (`omega_of_zero`, `omega_of_zero_ne_one` — corolário
112398  de um passo, mantido pelo nome). O contraste de gradiente negativo é a queda
112399  inteira: de ω(I) = 1 a ω(0) = 0 — e β = α·√e é o custo geométrico de DISTINGUIR
112400  os dois (o selo da casa: *"β = custo de distinguir 1 de 0"*).
112401  
112402  ⚠ **A leitura "no infinito" é `[ONTO]`, declarada** — o colapso como o limite
112403  onde todos os nomes se identificam. Rota alternativa MEDIDA na casa, ponte não
112404  formalizada (pedra futura): `the_dead_weight` (NoNormalTrace — o único traço
112405  normal do objeto infinito é zero: o infinito sem peso) e τ(S⊥) = ⊤
112406  (ClosedLattice — o infinito mora no complemento da inscrição).
112407  
112408  **O fechamento**: `tgl_closes_as_the_pair` — o par
112409  {[1=1=VERDADEIRO], [1=0=FALSO]}, com cada metade carregando o seu conteúdo:
112410  (1=1)=True é fino sozinho (⚠ a lição da v248/v262: `True` provado por `trivial`
112411  não diz nada — por isso a metade positiva viaja JUNTO com ω(I)=1, que é teorema
112412  com objeto); a metade negativa é provada **pela rota categorial**
112413  (`the_negative_pole_is_categorial.mp` — o coração tem consumidor). **O conteúdo
112414  do par é o CONTRASTE, não cada polo isolado.**
112415  
112416  ## Estatutos, sem desconto
112417  
112418  `[REAL, kernel]`: os 11 teoremas (auditoria do rito: axiomas ⊆ {propext, choice,
112419  quot}; medição de 01/09, fora do rito: os dois nomes categoriais puros não
112420  dependem de axioma algum). `[ONTO]`: as leituras "TGL = Alfa e Ômega",
112421  "{[1=1=V],[1=0=F]} = TGL" e o "no infinito" do colapso — leituras declaradas da
112422  arquitetura medida, nunca teoremas disfarçados. O gate NÃO se move; nada aqui
112423  declara física confirmada; β jamais literal (α entra ABSTRATO — o valor é
112424  externo e segue irredutível). Sem sorry, sem axiom.
112425  -/
112426  
112427  namespace TGLExt
112428  
112429  noncomputable section
112430  
112431  /-! ## A — o polo positivo: ω(I) = 1 na torre, e a face α -/
112432  
112433  variable (P : SiteProfile)
112434  
112435  /-- [KERNEL] ★★★ **ω(I) = 1 NA TORRE** — o axioma único, lido no objeto GNS:
112436      o estado do Nome avaliado na identidade devolve 1, porque ⟪Ω,Ω⟫ = 1
112437      (`hOmega_inner_self`). O terminal ω do par. -/
112438  theorem omega_of_one : omegaState P 1 = 1 := by
112439    unfold omegaState
112440    rw [one_apply_eq_self]
112441    exact hOmega_inner_self
112442  
````
