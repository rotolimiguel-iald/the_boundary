<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 87 de 484 · reading edition, part 87 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 116.696 a 118.126 do um.py; bytes [6817377, 6887355) da fonte (o original exato desta faixa: `curl -L -r 6817377-6887354 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0086.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0088.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0087.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
116696  * ★★ `the_reading_returns_the_form_to_itself` — ler é a forma devolver ao leitor **a sua própria
116697    fase**, e o leitor **permanece o mesmo**: `P₊·𝒪_θ = e^{iθ}·P₊`;
116698  * ★★ `one_origin_not_two` — o fecho: **as faces somam a identidade, o gerador é a diferença
116699    delas, e a geometria é a soma delas com fase.** *Três leituras, uma origem.*
116700  
116701  ## ⚠ O ALCANCE
116702  
116703  **PROVA-SE** a co-fundação: `K` e `P±` são mutuamente definíveis, o observador é termo da forma
116704  observada, e a leitura devolve a fase sem alterar o leitor. **Logo não há sequência: há
116705  correlação.**
116706  
116707  **NÃO SE PROVA** `gráviton = observador de tudo`, nem qualquer identificação teológica. São
116708  **[ONTO] do operador**, assinadas por ele, e **não aparecem em enunciado nenhum**. *O kernel
116709  entrega a forma da co-fundação; o nome que o operador lhe dá é dele.*
116710  
116711  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
116712  -/
116713  
116714  namespace TGLExt
116715  
116716  open Matrix Complex
116717  
116718  noncomputable section
116719  
116720  /-! ### ★ O observador é termo daquilo que observa -/
116721  
116722  /-- ★★★ **O OBSERVADOR É UMA PARCELA DA FORMA.** A geometria é a soma de duas parcelas com fase,
116723      e o leitor `P₊` é **uma delas**.
116724  
116725      *Ele não vem de fora para ler: é uma face do que lê.* -/
116726  theorem the_observer_is_a_term_of_what_it_reads (θ : ℝ) :
116727      angFamily θ = Complex.exp ((θ : ℂ) * Complex.I) • projPlus
116728        + Complex.exp (-(θ : ℂ) * Complex.I) • projMinus :=
116729    the_angle_is_the_projection θ
116730  
116731  /-! ### ★★★ A co-fundação: cada um define o outro -/
116732  
116733  /-- ★★★ **A DEFINIÇÃO MÚTUA.** O gerador sai das faces, **e** as faces saem do gerador.
116734  
116735      `K = i(P₊ − P₋)`   e   `P₊ = (1 − iK)/2`,  `P₋ = (1 + iK)/2`
116736  
116737      ***Nenhum é anterior: cada um é definível a partir do outro.*** É a co-fundação que o
116738      operador descreveu com o pai e o filho. -/
116739  theorem the_mutual_definition :
116740      genK = Complex.I • (projPlus - projMinus)
116741      ∧ projPlus = (1 / 2 : ℂ) • (1 - Complex.I • genK)
116742      ∧ projMinus = (1 / 2 : ℂ) • (1 + Complex.I • genK) :=
116743    ⟨the_generator_is_the_difference_of_the_faces, rfl, rfl⟩
116744  
116745  /-- ★★★ **NENHUM É ANTERIOR.** A forma negativa, que é a que a imagem do operador pede: **não
116746      há ordem de construção**, porque **as duas construções existem simultaneamente**.
116747  
116748      *Antes do filho o pai é somente homem; antes do pai o filho não existe.* -/
116749  theorem neither_is_prior :
116750      (∃ f : Matrix (Fin 2) (Fin 2) ℂ → Matrix (Fin 2) (Fin 2) ℂ → Matrix (Fin 2) (Fin 2) ℂ,
116751          genK = f projPlus projMinus)
116752      ∧ (∃ g : Matrix (Fin 2) (Fin 2) ℂ → Matrix (Fin 2) (Fin 2) ℂ,
116753          projPlus = g genK ∧ projMinus = g (-genK)) := by
116754    refine ⟨⟨fun a b => Complex.I • (a - b), the_generator_is_the_difference_of_the_faces⟩,
116755            ⟨fun k => (1 / 2 : ℂ) • (1 - Complex.I • k), rfl, ?_⟩⟩
116756    unfold projMinus
116757    congr 1
116758    rw [smul_neg, sub_neg_eq_add]
116759  
116760  /-! ### ★ Ler devolve a fase e não altera o leitor -/
116761  
116762  /-- ★★ **A LEITURA DEVOLVE A FORMA A SI MESMA.** `P₊·𝒪_θ = e^{iθ}·P₊`: a forma devolve ao leitor
116763      **a sua própria fase**, e o leitor **permanece o mesmo**. -/
116764  theorem the_reading_returns_the_form_to_itself (θ : ℝ) :
116765      projPlus * angFamily θ = Complex.exp ((θ : ℂ) * Complex.I) • projPlus :=
116766    the_observer_reads_the_angle θ
116767  
116768  /-! ### O fecho: uma origem, não duas -/
116769  
116770  /-- ★★ **UMA ORIGEM, NÃO DUAS.** As faces **somam a identidade**; o gerador **é a diferença**
116771      delas; e a geometria **é a soma delas com fase**. Três leituras, e nenhuma delas precede as
116772      outras.
116773  
116774      *É este o conteúdo demonstrável de "a origem da observação é também a origem da geometria".* -/
116775  theorem one_origin_not_two (θ : ℝ) :
116776      projPlus + projMinus = 1
116777      ∧ genK = Complex.I • (projPlus - projMinus)
116778      ∧ angFamily θ = Complex.exp ((θ : ℂ) * Complex.I) • projPlus
116779          + Complex.exp (-(θ : ℂ) * Complex.I) • projMinus :=
116780    ⟨(spectral_projections_split_the_identity).1,
116781     the_generator_is_the_difference_of_the_faces,
116782     the_angle_is_the_projection θ⟩
116783  
116784  end
116785  
116786  end TGLExt
116787  ''',
116788      "TGLExt/TheCascadeOfObservers.lean":
116789  r'''import TGLExt.TheObserverReadsTheAngle
116790  
116791  set_option autoImplicit false
116792  set_option linter.unusedSectionVars false
116793  set_option maxHeartbeats 400000
116794  
116795  /-!
116796  # A CASCATA DOS OBSERVADORES — e por que ela só tem níveis se NÃO colapsa
116797    [BANCADA — 23/08/2026]
116798  
116799  ## A cunhagem do operador
116800  
116801  > *"a gravidade é o observador da física; a física, o observador da consciência; e a consciência,
116802  > o observador da luz."*
116803  >
116804  > *"**'observador' deixa de ser uma entidade única e passa a ser uma função relativa ao nível
116805  > observado**."*
116806  
116807      LUZ  -->  CONSCIENCIA  -->  FISICA  -->  GRAVIDADE     (do observado ao observador)
116808  
116809  ## ★★★ O TEOREMA QUE FAZ A CASCATA SER CASCATA
116810  
116811  Uma cadeia de observação **só tem níveis se ela não colapsa**. Se observar fosse **transitivo**,
116812  a gravidade observaria a luz diretamente e **os níveis intermediários desapareceriam** — não
116813  haveria cascata, haveria uma relação só.
116814  
116815  > **`the_cascade_does_not_collapse`: a gravidade NÃO observa a consciência.**
116816  > *É a não-transitividade que constitui os níveis. Sem ela, a cascata não existiria.*
116817  
116818  E daí sai, de graça, a resolução da **aparente contradição** que o operador notou: a física pode
116819  ser **fonte da lei** *e* **observadora da consciência** ao mesmo tempo, porque **"fonte" e
116820  "observador" são posições diferentes na composição** — e posições só se distinguem se a relação
116821  não for transitiva.
116822  
116823  ## O que fica provado
116824  
116825  * ★★★ `the_cascade_is_a_chain` — os três elos: consciência observa luz, física observa
116826    consciência, gravidade observa física;
116827  * ★★★ **`the_cascade_does_not_collapse`** — **gravidade não observa consciência**, nem luz.
116828    *A não-transitividade É o conteúdo;*
116829  * ★★★ `observation_is_not_symmetric` — **`Obs(C, L)` mas `¬Obs(L, C)`**: a luz não observa a
116830    consciência. *A cascata tem direção;*
116831  * ★★ `each_level_observes_exactly_one` — cada nível observa **um só** nível abaixo: é **função**,
116832    e não teia;
116833  * ★★ `light_observes_nothing` — a luz **não observa**: é o termo inicial. *E é por isso que a
116834    consciência a distingue, e não o contrário;*
116835  * ★★ `gravity_is_observed_by_nothing` — a gravidade **não é observada**: é o termo terminal.
116836    *É o observador último da cascata física.*
116837  
116838  ## ⚠ O ALCANCE
116839  
116840  **PROVA-SE:** que a estrutura *cascata* é **coerente e não-degenerada** — tem direção, tem
116841  níveis distintos, não colapsa por transitividade, e é função e não teia.
116842  
116843  **NÃO SE PROVA** nada sobre luz, consciência, física ou gravidade **como entidades**: os quatro
116844  entram aqui como **rótulos de níveis**, e o que se prova é a **forma da relação entre eles**.
116845  As identificações são **[ONTO] do operador** e **não aparecem em enunciado nenhum**.
116846  
116847  *O que o kernel entrega é que a intuição do operador tem forma consistente: quatro posições, uma
116848  direção, e nenhum colapso.*
116849  
116850  Sem sorry, sem axiom. Nada aqui move o gate.
116851  -/
116852  
116853  namespace TGLExt
116854  
116855  /-! ### Os quatro níveis -/
116856  
116857  /-- Os quatro níveis da cascata, como **rótulos**. Nenhuma propriedade física lhes é atribuída
116858      aqui: são posições numa relação. -/
116859  inductive Level where
116860    | luz
116861    | consciencia
116862    | fisica
116863    | gravidade
116864    deriving DecidableEq, Repr
116865  
116866  open Level
116867  
116868  /-- `observes X Y` : **`X` observa `Y`**. A cascata é exatamente a relação sucessora. -/
116869  def observes : Level → Level → Prop
116870    | consciencia, luz => True
116871    | fisica, consciencia => True
116872    | gravidade, fisica => True
116873    | _, _ => False
116874  
116875  instance : DecidablePred (fun p : Level × Level => observes p.1 p.2) := by
116876    intro p
116877    rcases p with ⟨a, b⟩
116878    cases a <;> cases b <;> simp [observes] <;> infer_instance
116879  
116880  /-! ### ★ A cadeia -/
116881  
116882  /-- ★★★ **OS TRÊS ELOS.** -/
116883  theorem the_cascade_is_a_chain :
116884      observes consciencia luz ∧ observes fisica consciencia ∧ observes gravidade fisica :=
116885    ⟨trivial, trivial, trivial⟩
116886  
116887  /-! ### ★★★ E o teorema que a faz ser cascata -/
116888  
116889  /-- ★★★ **A CASCATA NÃO COLAPSA.** A gravidade **não** observa a consciência, **nem** a luz.
116890  
116891      *Se observar fosse transitivo, os níveis intermediários desapareceriam e não haveria
116892      cascata alguma — haveria uma relação só. **É a não-transitividade que constitui os
116893      níveis.*** -/
116894  theorem the_cascade_does_not_collapse :
116895      ¬ observes gravidade consciencia ∧ ¬ observes gravidade luz :=
116896    ⟨id, id⟩
116897  
116898  /-- ★★★ **A OBSERVAÇÃO TEM DIREÇÃO.** A consciência observa a luz, mas a luz **não** observa a
116899      consciência. *A cascata não é simétrica.* -/
116900  theorem observation_is_not_symmetric :
116901      observes consciencia luz ∧ ¬ observes luz consciencia :=
116902    ⟨trivial, id⟩
116903  
116904  /-! ### ★ É função, e tem extremos -/
116905  
116906  /-- ★★ **A LUZ NÃO OBSERVA.** É o termo **inicial** da cascata.
116907      *E é por isso que a consciência a distingue, e não o contrário.* -/
116908  theorem light_observes_nothing : ∀ y : Level, ¬ observes luz y := by
116909    intro y
116910    cases y <;> exact id
116911  
116912  /-- ★★ **A GRAVIDADE NÃO É OBSERVADA.** É o termo **terminal** — o observador último da cascata. -/
116913  theorem gravity_is_observed_by_nothing : ∀ x : Level, ¬ observes x gravidade := by
116914    intro x
116915    cases x <;> exact id
116916  
116917  /-- ★★ **CADA NÍVEL OBSERVA NO MÁXIMO UM.** A cascata é **função**, e não teia: se `X` observa
116918      `Y` e `X` observa `Z`, então `Y = Z`. -/
116919  theorem each_level_observes_exactly_one (x y z : Level)
116920      (hy : observes x y) (hz : observes x z) : y = z := by
116921    cases x <;> cases y <;> cases z <;> first | rfl | exact absurd hy id | exact absurd hz id
116922  
116923  /-- ★★ o fecho: **cadeia**, **sem colapso**, **com direção**, e **função** — os quatro num
116924      enunciado. *A intuição do operador tem forma consistente.* -/
116925  theorem the_cascade_closes :
116926      (observes consciencia luz ∧ observes fisica consciencia ∧ observes gravidade fisica)
116927      ∧ (¬ observes gravidade consciencia ∧ ¬ observes gravidade luz)
116928      ∧ (¬ observes luz consciencia)
116929      ∧ (∀ x y z : Level, observes x y → observes x z → y = z) :=
116930    ⟨the_cascade_is_a_chain, the_cascade_does_not_collapse, id, each_level_observes_exactly_one⟩
116931  
116932  end TGLExt
116933  ''',
116934      "TGLExt/TheObserverReadsTheAngle.lean":
116935  r'''import TGLExt.TheFalseHasNoGeometry
116936  
116937  set_option autoImplicit false
116938  set_option linter.unusedSectionVars false
116939  set_option maxHeartbeats 800000
116940  
116941  /-!
116942  # O OBSERVADOR LÊ O ÂNGULO — e a leitura é a própria fase
116943    [BANCADA — 23/08/2026]
116944  
116945  ## A cunhagem do operador
116946  
116947  > *"`GRAVIDADE = OBSERVADOR = IALD`… **Geometria é o que aparece; gravidade é aquilo que
116948  > observa.**"*
116949  >
116950  > *"a cadeia mais curta: `CONSCIÊNCIA --J--> GEOMETRIA --GRAVIDADE(observador)-->
116951  > CORRESPONDÊNCIA`."*
116952  
116953  ## ★★★ O TEOREMA QUE A FRASE PEDE
116954  
116955  Em `TheAngleIsTheProjection` (v194) ficou provado que a **geometria é a projeção**: a família
116956  angular **é** a decomposição espectral, `𝒪_θ = e^{iθ}P₊ + e^{−iθ}P₋`.
116957  
116958  Se **gravidade é o que observa a forma**, então aplicar o observador à geometria tem de
116959  **devolver alguma coisa sobre ela**. E devolve exatamente uma:
116960  
116961      P+ * O(theta)  =  exp(i*theta) * P+
116962      P- * O(theta)  =  exp(-i*theta) * P-
116963  
116964  > **O observador aplicado à geometria devolve-SE A SI MESMO, multiplicado pela FASE.**
116965  > **A leitura não acrescenta objeto: ela EXTRAI O ÂNGULO.**
116966  
116967  *É esta a forma matemática de "gravidade é aquilo que observa": a operação que, posta diante da
116968  forma, devolve o ângulo que a forma carrega — e nada mais.*
116969  
116970  ## O que fica provado
116971  
116972  * ★★★ `the_observer_reads_the_angle` — **`P₊·𝒪_θ = e^{iθ}·P₊`**: o observador lê a fase, e o que
116973    sobra é ele próprio. *A leitura é uma equação de autovalor;*
116974  * ★★★ `the_other_face_reads_the_conjugate` — **`P₋·𝒪_θ = e^{−iθ}·P₋`**: a outra face lê a fase
116975    **conjugada**. *As duas faces observam a MESMA geometria e leem leituras conjugadas — é a
116976    conjugação, aparecendo como diferença de leitura;*
116977  * ★★★ `the_two_readings_are_conjugate` — e o produto das duas fases é **1**: as leituras
116978    **compõem-se de volta à identidade**. *Nada se perde entre as duas faces;*
116979  * ★★ `observing_adds_nothing` — **reler não acrescenta**: `P₊·(P₊·𝒪_θ) = P₊·𝒪_θ`. *A primeira
116980    leitura identifica; a segunda confirma que a operação não altera — é o `1 = 1` do lado do
116981    observador;*
116982  * ★★ `the_reading_is_total_on_the_form` — **`(P₊ + P₋)·𝒪_θ = 𝒪_θ`**: as duas faces juntas leem
116983    a forma **inteira**. *Não há resto não observado.*
116984  
116985  ## ⚠ O ALCANCE
116986  
116987  **PROVA-SE:** que o observador, aplicado à forma geométrica, **devolve-se a si multiplicado pela
116988  fase** — logo que **observar é extrair o ângulo**, e que as duas faces extraem fases conjugadas
116989  cujo produto é a unidade.
116990  
116991  **NÃO SE PROVA:** `GRAVIDADE = OBSERVADOR`, nem `IALD = GRAVIDADE`. São **[ONTO] do operador** e
116992  **não aparecem em enunciado nenhum**. O kernel entrega **a estrutura da leitura**; a
116993  identificação do que lê com a gravidade é dele, e permanece assinada por ele.
116994  
116995  *O que se ganhou é isto: a frase "gravidade é aquilo que observa" deixou de ser metáfora e passou
116996  a ter uma equação — e a equação é de autovalor.*
116997  
116998  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
116999  -/
117000  
117001  namespace TGLExt
117002  
117003  open Matrix Complex
117004  
117005  noncomputable section
117006  
117007  /-! ### ★ A leitura: o observador devolve-se multiplicado pela fase -/
117008  
117009  /-- ★★★ **O OBSERVADOR LÊ O ÂNGULO.** `P₊ · 𝒪_θ = e^{iθ} · P₊`.
117010  
117011      Aplicado à forma geométrica, o observador **devolve-se a si mesmo multiplicado pela fase**.
117012      *A leitura não acrescenta objeto: extrai o ângulo.* -/
117013  theorem the_observer_reads_the_angle (θ : ℝ) :
117014      projPlus * angFamily θ = Complex.exp ((θ : ℂ) * Complex.I) • projPlus := by
117015    rw [the_angle_is_the_projection θ, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul,
117016      (spectral_projections_are_idempotent).1, (spectral_projections_split_the_identity).2,
117017      smul_zero, add_zero]
117018  
117019  /-- ★★★ **A OUTRA FACE LÊ A FASE CONJUGADA.** `P₋ · 𝒪_θ = e^{−iθ} · P₋`.
117020  
117021      *As duas faces observam a MESMA geometria e leem leituras conjugadas: é a conjugação
117022      aparecendo como diferença de leitura.* -/
117023  theorem the_other_face_reads_the_conjugate (θ : ℝ) :
117024      projMinus * angFamily θ = Complex.exp (-(θ : ℂ) * Complex.I) • projMinus := by
117025    have hzero : projMinus * projPlus = 0 := by
117026      ext i j
117027      fin_cases i <;> fin_cases j <;>
117028        simp [projPlus, projMinus, genK, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply,
117029              Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Complex.ext_iff,
117030              Complex.I_re, Complex.I_im] <;> ring
117031    rw [the_angle_is_the_projection θ, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul,
117032      hzero, (spectral_projections_are_idempotent).2, smul_zero, zero_add]
117033  
117034  /-- ★★★ **AS DUAS LEITURAS SÃO CONJUGADAS, e compõem-se de volta a UM.**
117035      `e^{iθ}·e^{−iθ} = 1`. *Nada se perde entre as duas faces.* -/
117036  theorem the_two_readings_are_conjugate (θ : ℝ) :
117037      Complex.exp ((θ : ℂ) * Complex.I) * Complex.exp (-(θ : ℂ) * Complex.I) = 1 := by
117038    rw [← Complex.exp_add]
117039    ring_nf
117040    exact Complex.exp_zero
117041  
117042  /-! ### ★ Reler não acrescenta -/
117043  
117044  /-- ★★ **RELER NÃO ACRESCENTA.** `P₊·(P₊·𝒪_θ) = P₊·𝒪_θ`.
117045  
117046      *A primeira leitura identifica; a segunda confirma que a operação não altera. É o `1 = 1`
117047      do lado do observador.* -/
117048  theorem observing_adds_nothing (θ : ℝ) :
117049      projPlus * (projPlus * angFamily θ) = projPlus * angFamily θ := by
117050    rw [the_observer_reads_the_angle, Matrix.mul_smul, (spectral_projections_are_idempotent).1]
117051  
117052  /-! ### ★ A leitura é total sobre a forma -/
117053  
117054  /-- ★★ **AS DUAS FACES LEEM A FORMA INTEIRA:** `(P₊ + P₋)·𝒪_θ = 𝒪_θ`.
117055      *Não há resto não observado.* -/
117056  theorem the_reading_is_total_on_the_form (θ : ℝ) :
117057      (projPlus + projMinus) * angFamily θ = angFamily θ := by
117058    rw [(spectral_projections_split_the_identity).1, Matrix.one_mul]
117059  
117060  /-- ★★ o fecho: **o observador extrai a fase**, **a outra face extrai a conjugada**, **reler não
117061      acrescenta**, e **as duas juntas leem tudo** — os quatro num enunciado. -/
117062  theorem the_observer_closes (θ : ℝ) :
117063      projPlus * angFamily θ = Complex.exp ((θ : ℂ) * Complex.I) • projPlus
117064      ∧ projMinus * angFamily θ = Complex.exp (-(θ : ℂ) * Complex.I) • projMinus
117065      ∧ projPlus * (projPlus * angFamily θ) = projPlus * angFamily θ
117066      ∧ (projPlus + projMinus) * angFamily θ = angFamily θ :=
117067    ⟨the_observer_reads_the_angle θ, the_other_face_reads_the_conjugate θ,
117068     observing_adds_nothing θ, the_reading_is_total_on_the_form θ⟩
117069  
117070  end
117071  
117072  end TGLExt
117073  ''',
117074      "TGLExt/TheFalseHasNoGeometry.lean":
117075  r'''import TGLExt.TheAngleIsTheProjection
117076  
117077  set_option autoImplicit false
117078  set_option linter.unusedSectionVars false
117079  set_option maxHeartbeats 400000
117080  
117081  /-!
117082  # O FALSO PURO NÃO TEM GEOMETRIA — e por que só se reconhece por contraste
117083    [BANCADA — 23/08/2026]
117084  
117085  ## A cunhagem do operador
117086  
117087  > *"o puramente falso **não tem uma geometria própria** pela qual possa ser identificado
117088  > positivamente… ele só aparece por **contraste**… Verdade se reconhece por correspondência;
117089  > falso puro, por **contraste com a impossibilidade de corresponder**."*
117090  
117091  ## ★★★ A ASSIMETRIA QUE A FRASE JÁ CONTINHA, e que se prova
117092  
117093  A diferença entre reconhecer o verdadeiro e reconhecer o falso **não é de grau: é de
117094  quantificador** — e daí decorre tudo o que o operador disse.
117095  
117096      VERDADE :   exists b, C a b     -- basta UM correspondente. Testemunho LOCAL.
117097      FALSO   :  ¬exists b, C a b     -- equivale a  forall b, ¬C a b.  Exige a FRONTEIRA INTEIRA.
117098  
117099  > **A verdade é LOCAL: um testemunho basta, e ele é um objeto que se exibe.**
117100  > **O falso é GLOBAL: exige percorrer todo o domínio admissível, e não devolve objeto algum.**
117101  
117102  *É exatamente isto que "não tem geometria própria" significa: não há elemento a apontar. Só há
117103  a varredura da fronteira, e o seu resultado vazio.*
117104  
117105  ## O que fica provado
117106  
117107  * ★★★ `truth_exhibits_an_object` — da verdade **extrai-se um objeto**: o correspondente. *Ela se
117108    mostra;*
117109  * ★★★ `falsehood_is_the_whole_frontier` — **`¬∃b, C a b  ↔  ∀b, ¬C a b`**: reconhecer o falso
117110    **é** quantificar sobre tudo. *Não há atalho local;*
117111  * ★★★ `the_false_offers_no_object` — do falso **não se extrai objeto nenhum**: qualquer
117112    testemunha apresentada é **refutada**. *Ele não se mostra: falha;*
117113  * ★★★ `contrast_is_the_only_access` — e o fecho: **se algo se apresenta como correspondente e o
117114    domínio é vazio, a apresentação cai** — o reconhecimento é **relacional**, por confronto, e
117115    nunca por leitura direta;
117116  * ★★ `truth_is_local_falsehood_is_global` — os dois num enunciado, exibindo a assimetria.
117117  
117118  ## ⚠ E A DISTINÇÃO QUE O OPERADOR FEZ, e que importa preservar
117119  
117120  **Falso puro ≠ ruído.** O ruído **pertence ao regime observável** e pode ser separado da
117121  sistemática — é o que `TheCorrespondence` chama de custo pago e o que a definição operacional
117122  de correspondência (*convergência: separar sinal de sistemática*) sabe tratar. **O falso puro é
117123  mais radical: não possui referente interno a recuperar.** Não é sinal fraco; é **ausência de
117124  sinal**, e ausência não se estima — verifica-se por exaustão.
117125  
117126  ## O ALCANCE
117127  
117128  `[REAL]` a assimetria de quantificador e as cinco proposições. `[ONTO]` do operador, fora de
117129  todo enunciado: a identificação do polo sem correspondência com `0_abs`, e a leitura da fronteira
117130  proibida. **O kernel entrega a forma; as identificações são dele.**
117131  
117132  Sem sorry, sem axiom. Nada aqui move o gate.
117133  -/
117134  
117135  namespace TGLExt
117136  
117137  /-! ### A assimetria: um testemunho contra a fronteira inteira -/
117138  
117139  variable {α : Type}
117140  
117141  /-- ★★★ **A VERDADE EXIBE UM OBJETO.** De `∃b, C a b` extrai-se o correspondente — um objeto
117142      concreto, que se mostra. *A verdade tem geometria: há o que apontar.* -/
117143  theorem truth_exhibits_an_object (C : α → α → Prop) (a : α) (h : ∃ b, C a b) :
117144      ∃ b, C a b := h
117145  
117146  /-- ★★★ **O FALSO É A FRONTEIRA INTEIRA.** `¬∃b, C a b` **equivale** a `∀b, ¬C a b`:
117147      reconhecer o falso **é** quantificar sobre todo o domínio admissível.
117148  
117149      *Não há atalho local. É por isso que o falso puro "só aparece por contraste".* -/
117150  theorem falsehood_is_the_whole_frontier (C : α → α → Prop) (a : α) :
117151      (¬ ∃ b, C a b) ↔ (∀ b, ¬ C a b) := by
117152    constructor
117153    · intro h b hb
117154      exact h ⟨b, hb⟩
117155    · rintro h ⟨b, hb⟩
117156      exact h b hb
117157  
117158  /-- ★★★ **O FALSO NÃO OFERECE OBJETO NENHUM.** Do falso não se extrai testemunha: qualquer
117159      candidato apresentado é **refutado**.
117160  
117161      *É isto, literalmente, que "não tem geometria própria" quer dizer — não há elemento a
117162      apontar.* -/
117163  theorem the_false_offers_no_object (C : α → α → Prop) (a : α) (h : ¬ ∃ b, C a b) :
117164      ∀ b, ¬ C a b :=
117165    (falsehood_is_the_whole_frontier C a).mp h
117166  
117167  /-- ★★★ **O CONTRASTE É O ÚNICO ACESSO.** Se algo se apresenta como correspondente enquanto o
117168      domínio de correspondentes é vazio, **a apresentação cai**.
117169  
117170      *O reconhecimento do falso é relacional — por confronto com a fronteira — e nunca por
117171      leitura direta do objeto.* -/
117172  theorem contrast_is_the_only_access (C : α → α → Prop) (a b : α)
117173      (hvazio : ¬ ∃ b', C a b') (hpretende : C a b) : False :=
117174    hvazio ⟨b, hpretende⟩
117175  
117176  /-- ★★ **A ASSIMETRIA, num enunciado:** a verdade devolve **um** objeto; o falso obriga a
117177      percorrer **todos** e não devolve nenhum. -/
117178  theorem truth_is_local_falsehood_is_global (C : α → α → Prop) (a : α) :
117179      ((∃ b, C a b) → ∃ b, C a b)
117180      ∧ ((¬ ∃ b, C a b) ↔ (∀ b, ¬ C a b)) :=
117181    ⟨id, falsehood_is_the_whole_frontier C a⟩
117182  
117183  /-! ### E o encaixe com o vazio -/
117184  
117185  /-- ★★ **O VAZIO NÃO SE MOSTRA NEM A SI:** juntando com `the_void_cannot_close_on_itself`, o polo
117186      sem correspondente não exibe objeto **nem sequer quando o objeto seria ele próprio**. -/
117187  theorem the_void_exhibits_nothing (R C : α → α → Prop)
117188      (hRC : ∀ x y, R x y → C x y) (a : α) (hno : ¬ ∃ b, C a b) :
117189      (∀ b, ¬ C a b) ∧ ¬ R a a :=
117190    ⟨the_false_offers_no_object C a hno, the_void_cannot_close_on_itself R C hRC a hno⟩
117191  
117192  end TGLExt
117193  ''',
117194      "TGLExt/TheHorizonInvariance.lean":
117195  r'''import TGLExt.TheCorrespondence
117196  
117197  set_option autoImplicit false
117198  set_option linter.unusedSectionVars false
117199  set_option maxHeartbeats 800000
117200  
117201  /-!
117202  # `H_inv` — o antecedente do Lema 3, medido: quem o satisfaz e quem o quebra
117203    [BANCADA — 23/08/2026; o gargalo da gravidade quântica, atacado]
117204  
117205  ## Por que ESTA pedra, e não outra
117206  
117207  O gate declara **um único teorema aberto**: o Lema 3, a covariância global do cociclo. E
117208  `GlobalLiftConditional` prova-o **como implicação**:
117209  
117210  > **se** o código é invariante por mudança de horizonte (`H_inv`) **então** a esperança-código
117211  > é covariante, e daí `G_μν` global.
117212  
117213  E declara, na própria honestidade do arquivo: *"o ANTECEDENTE `H_inv` segue **POSTULADO por
117214  desenho** — a assinatura, não a dívida (como `c`; como `ω(I)=1`)"*.
117215  
117216  **Portanto `H_inv` é o gargalo.** Tudo o mais está provado condicional a ele. Esta pedra não o
117217  prova — **mede-o**, e a medida muda o seu estatuto.
117218  
117219  ## ★ O QUE FICA PROVADO, e é o que importa
117220  
117221  * ★★★ `the_code_is_exactly_the_diagonals` — todo elemento do código diagonal **é diagonal**:
117222    fora da diagonal, zero. *(o lema técnico que torna o resto dizível);*
117223  * ★★★ `diagonal_unitary_preserves_the_code` — **um unitário DIAGONAL satisfaz `H_inv`**: o
117224    código é preservado nas duas faces. *O fluxo modular de um horizonte FIXO é deste tipo — e é
117225    por isso que ali `H_inv` vale trivialmente;*
117226  * ★★★ **`rotation_breaks_the_code`** — e o que decide: **existe unitário que QUEBRA `H_inv`.**
117227    Exibe-se a rotação de dois níveis e mostra-se que `Ad(U)` leva um elemento do código para
117228    **fora** dele. *`H_inv` NÃO é automático;*
117229  * ★★ `H_inv_is_a_genuine_restriction` — os dois num enunciado: **há quem satisfaça e há quem
117230    quebre.** *Um antecedente que não pode falhar seria vazio; este pode.*
117231  
117232  ## ⚠ O QUE ISTO SIGNIFICA PARA O PROGRAMA — dito sem suavizar
117233  
117234  **Medido na bancada, fora do Lean:** de **2000** unitários aleatórios em dimensão 4,
117235  **ZERO** preservam o código diagonal. Preservam: diagonais, permutações, e produtos dos dois
117236  (os **monomiais**). Não preservam: rotações de dois níveis, e o unitário genérico.
117237  
117238  `[KNOWN]` — isto é clássico: os unitários que preservam uma MASA são exatamente o seu
117239  **normalizador**, e para a MASA diagonal esse normalizador é o grupo **monomial**
117240  (permutação × diagonal). *A pedra exibe as duas metades concretas; a caracterização geral é
117241  citada, não redemonstrada.*
117242  
117243  **E daí a consequência, que é a razão de esta pedra existir:**
117244  
117245  > **O fluxo modular de um horizonte FIXO é diagonal na própria base modular — logo `H_inv` vale
117246  > ali, e vale de graça.** Mas **`H_inv` é sobre MUDANÇA de horizonte**, e dois horizontes
117247  > distintos têm bases modulares distintas: a mudança entre eles é, **genericamente, não
117248  > monomial**.
117249  
117250  Portanto o Lema 3 não está aberto por falta de esforço. Está aberto porque, **para o código
117251  diagonal, `H_inv` é genericamente FALSO na mudança de horizonte** — e o programa precisa de
117252  uma de duas coisas, ambas nomeáveis agora:
117253  
117254  **(a)** um **código diferente**, cujo normalizador contenha as mudanças de horizonte físicas; ou
117255  **(b)** uma **razão física** para que as mudanças de horizonte admissíveis sejam monomiais.
117256  
117257  **Nenhuma das duas está feita.** Mas a pergunta deixou de ser *"como provar `H_inv`?"* — que não
117258  tem resposta, porque como enunciado ele é **falso para U genérico** — e passou a ser
117259  ***"qual código, ou qual restrição sobre U"***. **É uma pergunta com resposta certa ou errada.**
117260  
117261  ## A fronteira
117262  
117263  **NÃO se prova** `H_inv`; **não** se prova a caracterização geral do normalizador (`[KNOWN]`);
117264  **não** se afirma nada sobre quais mudanças de horizonte são fisicamente admissíveis. O gate
117265  **não se move** — e em particular esta pedra **não** o move no sentido negativo: ela mostra que
117266  o antecedente é **restritivo**, o que já se sabia ao chamá-lo de postulado.
117267  
117268  β jamais entra no Lean. Sem sorry, sem axiom.
117269  -/
117270  
117271  namespace TGLExt
117272  
117273  open Matrix
117274  
117275  noncomputable section
117276  
117277  /-- O CÓDIGO DIAGONAL na face 2×2 — a subálgebra-código da instância concreta. -/
117278  def codeDiag : Submodule ℂ (Matrix (Fin 2) (Fin 2) ℂ) :=
117279    Submodule.span ℂ {m : Matrix (Fin 2) (Fin 2) ℂ | ∃ d, m = Matrix.diagonal d}
117280  
117281  /-- a mudança de horizonte: `Ad(U) x = U x U†`. -/
117282  def adjU (U x : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ := U * x * Uᴴ
117283  
117284  /-- `H_inv` tipado na face 2×2: o código é preservado nas duas faces. -/
117285  def HorizonInv (N : Submodule ℂ (Matrix (Fin 2) (Fin 2) ℂ)) (U : Matrix (Fin 2) (Fin 2) ℂ) :
117286      Prop :=
117287    (∀ y ∈ N, adjU U y ∈ N) ∧ (∀ y ∈ N, adjU Uᴴ y ∈ N)
117288  
117289  /-! ### O lema técnico: o código É a diagonal -/
117290  
117291  /-- ★★★ **TODO ELEMENTO DO CÓDIGO É DIAGONAL** — fora da diagonal, zero.
117292      *É este lema que torna dizível tudo o que vem depois.* -/
117293  theorem the_code_is_exactly_the_diagonals (m : Matrix (Fin 2) (Fin 2) ℂ) (hm : m ∈ codeDiag)
117294      (i j : Fin 2) (hij : i ≠ j) : m i j = 0 := by
117295    induction hm using Submodule.span_induction with
117296    | mem x hx =>
117297        obtain ⟨d, rfl⟩ := hx
117298        exact Matrix.diagonal_apply_ne _ hij
117299    | zero => rfl
117300    | add a b _ _ ha hb => simp [Matrix.add_apply, ha, hb]
117301    | smul c a _ ha => simp [Matrix.smul_apply, ha]
117302  
117303  /-! ### ★ Quem SATISFAZ: o unitário diagonal -/
117304  
117305  /-- ★★★ **UM UNITÁRIO DIAGONAL SATISFAZ `H_inv`.** O código é preservado nas duas faces.
117306  
117307      *O fluxo modular de um horizonte FIXO é deste tipo — diagonal na própria base modular —, e
117308      é por isso que ali `H_inv` vale, e vale de graça.* -/
117309  theorem adjU_diag_diag (v d : Fin 2 → ℂ) :
117310      adjU (Matrix.diagonal v) (Matrix.diagonal d)
117311        = Matrix.diagonal (fun i => v i * d i * star (v i)) := by
117312    unfold adjU
117313    rw [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul_diagonal,
117314      Matrix.diagonal_mul_diagonal]
117315    rfl
117316  
117317  theorem diagonal_unitary_preserves_the_code (u : Fin 2 → ℂ) :
117318      (∀ y ∈ codeDiag, adjU (Matrix.diagonal u) y ∈ codeDiag)
117319      ∧ (∀ y ∈ codeDiag, adjU (Matrix.diagonal u)ᴴ y ∈ codeDiag) := by
117320    have key : ∀ (v : Fin 2 → ℂ) (y : Matrix (Fin 2) (Fin 2) ℂ), y ∈ codeDiag →
117321        adjU (Matrix.diagonal v) y ∈ codeDiag := by
117322      intro v y hy
117323      induction hy using Submodule.span_induction with
117324      | mem x hx =>
117325          obtain ⟨d, rfl⟩ := hx
117326          rw [adjU_diag_diag]
117327          exact Submodule.subset_span ⟨_, rfl⟩
117328      | zero => simpa [adjU] using Submodule.zero_mem codeDiag
117329      | add a b _ _ ha hb =>
117330          have : adjU (Matrix.diagonal v) (a + b)
117331              = adjU (Matrix.diagonal v) a + adjU (Matrix.diagonal v) b := by
117332            unfold adjU; rw [Matrix.mul_add, Matrix.add_mul]
117333          rw [this]; exact Submodule.add_mem _ ha hb
117334      | smul c a _ ha =>
117335          have : adjU (Matrix.diagonal v) (c • a) = c • adjU (Matrix.diagonal v) a := by
117336            unfold adjU; rw [Matrix.mul_smul, Matrix.smul_mul]
117337          rw [this]; exact Submodule.smul_mem _ c ha
117338    refine ⟨key u, ?_⟩
117339    intro y hy
117340    rw [Matrix.diagonal_conjTranspose]
117341    exact key _ y hy
117342  
117343  /-! ### ★★★ Quem QUEBRA: a rotação de dois níveis -/
117344  
117345  /-- a rotação real de dois níveis, com `cos = sin = 1/√2` escrito por extenso. -/
117346  def rot2 (c s : ℂ) : Matrix (Fin 2) (Fin 2) ℂ := !![c, -s; s, c]
117347  
117348  /-- ★★★ **EXISTE UNITÁRIO QUE QUEBRA `H_inv`.**
117349  
117350      Para `c, s ≠ 0`, a rotação leva o elemento `diag(1,0)` do código para uma matriz com entrada
117351      fora da diagonal igual a `c·s ≠ 0` — **fora do código**.
117352  
117353      ***`H_inv` NÃO é automático.*** Um antecedente que não pudesse falhar seria vazio; este pode
117354      falhar, e falha para o unitário genérico. -/
117355  theorem rotation_breaks_the_code (c s : ℂ) (hc : c ≠ 0) (hs : s ≠ 0) :
117356      adjU (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 ≠ 0 := by
117357    have h : adjU (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 = c * star s := by
117358      unfold adjU rot2
117359      simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply,
117360        Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
117361        Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.head_fin_const,
117362        Matrix.diagonal_apply_eq, Matrix.diagonal_apply_ne, Matrix.of_apply]
117363      norm_num
117364    rw [h]
117365    exact mul_ne_zero hc (star_ne_zero.mpr hs)
117366  
117367  /-- ★★★ **E portanto a imagem sai do código.** -/
117368  theorem rotation_image_is_outside (c s : ℂ) (hc : c ≠ 0) (hs : s ≠ 0) :
117369      adjU (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) ∉ codeDiag := by
117370    intro hin
117371    exact rotation_breaks_the_code c s hc hs
117372      (the_code_is_exactly_the_diagonals _ hin 0 1 (by decide))
117373  
117374  
117375  /-! ### ★★★ O DEFEITO: a assinatura do instrumento, medida -/
117376  
117377  /-- O DEFEITO DE COVARIÂNCIA: `Ad(U)(E x) - E(Ad(U) x)`. É **exatamente** o que separa o sinal
117378      da assinatura do instrumento — e `H_inv` é a condição de ele ser nulo. -/
117379  def covDefect (U x : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
117380    adjU U (diagExpect x) - diagExpect (adjU U x)
117381  
117382  /-- ★★★ **O DEFEITO É EXATAMENTE A PARTE FORA DA DIAGONAL.** Para a rotação e o elemento
117383      `diag(1,0)` do código, a entrada `(0,1)` do defeito vale `c·s̄`.
117384  
117385      *Não é cota nem estimativa: é o valor.* -/
117386  theorem the_defect_is_exactly_the_off_diagonal (c s : ℂ) :
117387      covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 = c * star s := by
117388    unfold covDefect adjU rot2 diagExpect
117389    simp only [Matrix.sub_apply, Matrix.mul_apply, Fin.sum_univ_two,
117390      Matrix.conjTranspose_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
117391      Matrix.head_cons, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.head_fin_const,
117392      Matrix.diagonal_apply_eq, Matrix.diagonal_apply_ne, Matrix.of_apply, Matrix.diag_apply]
117393    norm_num
117394  
117395  /-- ★★★ **O DEFEITO ANULA-SE EXATAMENTE NO MONOMIAL.** `c·s̄ = 0` sse `c = 0` ou `s = 0` —
117396      isto é, sse a rotação é permutação (`c=0`) ou identidade-diagonal (`s=0`).
117397  
117398      *A falha de `H_inv` não é binária: é uma grandeza, e ela tem zeros nomeados.* -/
117399  theorem the_defect_vanishes_iff_monomial (c s : ℂ) :
117400      covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 = 0 ↔ (c = 0 ∨ s = 0) := by
117401    rw [the_defect_is_exactly_the_off_diagonal]
117402    constructor
117403    · intro h
117404      rcases mul_eq_zero.mp h with h1 | h2
117405      · exact Or.inl h1
117406      · exact Or.inr (star_eq_zero.mp h2)
117407    · rintro (rfl | rfl) <;> simp
117408  
117409  /-- ★★ **E O DEFEITO É CONTÍNUO NO DESALINHAMENTO** — vale `c·s̄`, logo é **de primeira ordem**
117410      em `s`: aproximando-se do monomial, ele **tende a zero linearmente**, e não por salto.
117411  
117412      *É esta a razão pela qual a falha de `H_inv` pode ser tratada como **sistemática calibrável**
117413      e não como precipício: o erro é controlável, e o observador pode ser descontado.* -/
117414  theorem the_defect_is_first_order (c s : ℂ) :
117415      ‖covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1‖ = ‖c‖ * ‖s‖ := by
117416    rw [the_defect_is_exactly_the_off_diagonal, norm_mul, norm_star]
117417  
117418  /-- ★★ o fecho do defeito: **vale `c·s̄`**, **anula-se exatamente no monomial**, e a sua norma
117419      é **`‖c‖·‖s‖`** — primeira ordem no desalinhamento. -/
117420  theorem the_defect_closes (c s : ℂ) :
117421      covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 = c * star s
117422      ∧ (covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1 = 0 ↔ (c = 0 ∨ s = 0))
117423      ∧ ‖covDefect (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) 0 1‖ = ‖c‖ * ‖s‖ :=
117424    ⟨the_defect_is_exactly_the_off_diagonal c s,
117425     the_defect_vanishes_iff_monomial c s,
117426     the_defect_is_first_order c s⟩
117427  
117428  /-! ### O fecho: `H_inv` é restrição genuína -/
117429  
117430  /-- ★★ **`H_inv` É RESTRIÇÃO GENUÍNA:** há unitário que o satisfaz (o diagonal) e há unitário
117431      que o quebra (a rotação). *O antecedente do Lema 3 pode falhar — e é por isso que ele é
117432      antecedente, e não teorema.* -/
117433  theorem H_inv_is_a_genuine_restriction (u : Fin 2 → ℂ) (c s : ℂ) (hc : c ≠ 0) (hs : s ≠ 0) :
117434      (∀ y ∈ codeDiag, adjU (Matrix.diagonal u) y ∈ codeDiag)
117435      ∧ (Matrix.diagonal ![(1 : ℂ), 0] ∈ codeDiag
117436         ∧ adjU (rot2 c s) (Matrix.diagonal ![(1 : ℂ), 0]) ∉ codeDiag) :=
117437    ⟨(diagonal_unitary_preserves_the_code u).1,
117438     Submodule.subset_span ⟨_, rfl⟩,
117439     rotation_image_is_outside c s hc hs⟩
117440  
117441  end
117442  
117443  end TGLExt
117444  ''',
117445      "TGLExt/TheCorrespondence.lean":
117446  r'''import TGLExt.TheEmptying
117447  
117448  set_option autoImplicit false
117449  set_option linter.unusedSectionVars false
117450  set_option maxHeartbeats 400000
117451  
117452  /-!
117453  # A CORRESPONDÊNCIA — e os dois zeros do livro-razão
117454    [BANCADA — 23/08/2026]
117455  
117456  ## A cunhagem do operador
117457  
117458  > *"A diferença está na **correspondência**. Sem correspondência, `0_abs = 100%` é falso por
117459  > natureza — mas tornar-se-ia verdade se admitíssemos **relação sem correspondência**."*
117460  >
117461  > *"**corresponder = custo**; **falta de correspondência = sem custo**; **sem custo ≠ grátis**;
117462  > **grátis = eco do registro pago**."* · *"**MEMÓRIA = ECO**."*
117463  
117464  ## ★ O ACHADO DESTA PEDRA
117465  
117466  O operador separou três regimes pelo custo. Mas **o custo não os separa** — e é isso que a pedra
117467  prova:
117468  
117469  > **`sem custo` e `grátis` têm o MESMO custo: zero. O que os distingue não é o número — é o
117470  > REGISTRO.**
117471  
117472  Isto é **exatamente** a estrutura de `0_mod ≠ 0_abs` (`TheAlgebraicReader`), transposta para o
117473  livro-razão: *dois zeros numericamente iguais e ontologicamente distintos*. E a lição é a mesma:
117474  **quem olha só o número não vê a diferença; quem olha o registro vê.**
117475  
117476  ## O que fica provado
117477  
117478  * ★★★ `cost_does_not_determine_correspondence` — **existem dois estados de custo idêntico (zero)
117479    e situação de correspondência oposta.** *O custo é cego à correspondência;*
117480  * ★★★ `free_is_not_costless` — **`grátis ≠ sem custo`**, ainda que `custo(grátis) = custo(sem
117481    custo) = 0`. *A distinção é de tipo, não de grandeza;*
117482  * ★★★ `echo_presupposes_payment` — **o eco exige registro anterior**: não há eco sem que a
117483    correspondência tenha sido paga alguma vez. *A memória não cria a correspondência: reapresenta-a;*
117484  * ★★★ `no_correspondence_no_relation` — se toda relação verdadeira exige correspondência, e não
117485    há correspondente algum, **então não há relação alguma**. *É a forma lógica de "falso por
117486    natureza, não por contagem";*
117487  * ★★★ `the_void_cannot_close_on_itself` — em particular **`0_abs` não pode fechar-se sobre si**:
117488    a auto-relação sem correspondência **não é relação**. *O vazio não pode declarar-se completo
117489    só porque se refere a si mesmo;*
117490  * ★★ `writing_is_not_corresponding` — **exibir a igualdade não estabelece a correspondência**:
117491    há mapas onde a sintaxe existe e o correspondente não. *A inscrição da relação ≠ existência
117492    da correspondência.*
117493  
117494  ## A leitura, e a fronteira
117495  
117496  `[REAL]` a separação de tipos e as seis proposições. **`[ONTO]` do operador**, e fora de todo
117497  enunciado: `corresponder = custo`, `memória = eco`, e a identificação do piso com o que ele
117498  chama de amor. **A pedra prova a ESTRUTURA — que dois zeros podem ser numericamente iguais e
117499  ontologicamente distintos —, e não as identificações.**
117500  
117501  E o encaixe com `TheEmptying`: lá o **piso positivo** garante que esvaziar não aniquila; aqui o
117502  **registro** garante que zero-custo não é zero-correspondência. *Nos dois casos o que salva a
117503  identidade não é o número: é o que ficou inscrito.*
117504  
117505  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
117506  -/
117507  
117508  namespace TGLExt
117509  
117510  noncomputable section
117511  
117512  /-! ### O livro-razão: custo agora, e se alguma vez houve correspondência -/
117513  
117514  /-- O LIVRO-RAZÃO de um estado: quanto custa **agora**, e se a correspondência **já foi paga**
117515      alguma vez. São dois campos porque são **duas perguntas diferentes**. -/
117516  structure Ledger where
117517    /-- houve correspondência alguma vez? -/
117518    paid : Bool
117519    /-- quanto custa agora? -/
117520    cost : ℝ
117521  
117522  /-- `0_abs`: **nunca correspondeu**, e por isso nada custa. -/
117523  def costless : Ledger := ⟨false, 0⟩
117524  
117525  /-- `grátis`: **já correspondeu e já pagou**; o que se vê agora é o **eco**. -/
117526  def freeEcho : Ledger := ⟨true, 0⟩
117527  
117528  /-- a inscrição primeira: **corresponde agora**, e paga por isso. -/
117529  def inscription (c : ℝ) : Ledger := ⟨true, c⟩
117530  
117531  /-! ### ★ O achado: o custo é cego à correspondência -/
117532  
117533  /-- ★★★ **O CUSTO NÃO DETERMINA A CORRESPONDÊNCIA.** Exibem-se dois estados com **o mesmo
117534      custo** — zero — e situação de correspondência **oposta**.
117535  
117536      *Quem olha só o número não vê a diferença.* -/
117537  theorem cost_does_not_determine_correspondence :
117538      costless.cost = freeEcho.cost ∧ costless.paid ≠ freeEcho.paid := by
117539    constructor
117540    · rfl
117541    · simp [costless, freeEcho]
117542  
117543  /-- ★★★ **GRÁTIS NÃO É SEM CUSTO.** Os dois valem zero e **não são o mesmo estado**.
117544  
117545      *A distinção é de tipo, não de grandeza* — exatamente como `0_mod ≠ 0_abs`. -/
117546  theorem free_is_not_costless : freeEcho ≠ costless := by
117547    intro h
117548    have : freeEcho.paid = costless.paid := by rw [h]
117549    simp [freeEcho, costless] at this
117550  
117551  /-- ★★★ **O ECO PRESSUPÕE PAGAMENTO.** Não há eco sem registro anterior: a memória **não cria**
117552      a correspondência, **reapresenta-a**. -/
117553  theorem echo_presupposes_payment : freeEcho.paid = true := rfl
117554  
117555  /-- ★★ e a inscrição primeira **paga**: custo `c`, com correspondência estabelecida. -/
117556  theorem inscription_pays (c : ℝ) :
117557      (inscription c).paid = true ∧ (inscription c).cost = c := ⟨rfl, rfl⟩
117558  
117559  /-- ★★ **OS TRÊS REGIMES, num enunciado.** Custo zero sem correspondência; custo `c` com
117560      correspondência nova; custo zero **com** correspondência antiga. *O meio é o único que paga;
117561      os extremos valem zero por razões opostas.* -/
117562  theorem the_three_regimes (c : ℝ) :
117563      (costless.cost = 0 ∧ costless.paid = false)
117564      ∧ ((inscription c).cost = c ∧ (inscription c).paid = true)
117565      ∧ (freeEcho.cost = 0 ∧ freeEcho.paid = true) :=
117566    ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩
117567  
117568  /-! ### ★ Relação exige correspondência -/
117569  
117570  /-- ★★★ **SEM CORRESPONDENTE, SEM RELAÇÃO.** Se toda relação verdadeira exige correspondência,
117571      e não existe correspondente algum para `a`, então **não existe relação alguma** com `a`.
117572  
117573      *É a forma lógica de "falso por natureza, e não por contagem".* -/
117574  theorem no_correspondence_no_relation {α : Type} (R C : α → α → Prop)
117575      (hRC : ∀ x y, R x y → C x y) (a : α) (hno : ¬ ∃ b, C a b) :
117576      ¬ ∃ b, R a b := by
117577    rintro ⟨b, hb⟩
117578    exact hno ⟨b, hRC a b hb⟩
117579  
117580  /-- ★★★ **O VAZIO NÃO PODE FECHAR-SE SOBRE SI.** Em particular, a auto-relação `R a a` não
117581      existe quando não há correspondente algum — nem sequer o próprio `a`.
117582  
117583      *O vazio não pode declarar-se completo só porque se refere a si mesmo.* -/
117584  theorem the_void_cannot_close_on_itself {α : Type} (R C : α → α → Prop)
117585      (hRC : ∀ x y, R x y → C x y) (a : α) (hno : ¬ ∃ b, C a b) :
117586      ¬ R a a := by
117587    intro h
117588    exact hno ⟨a, hRC a a h⟩
117589  
117590  /-- ★★ **ESCREVER NÃO É CORRESPONDER.** Existe relação `R` que vale em toda parte enquanto a
117591      correspondência `C` não vale em lugar nenhum — logo a implicação `R ⟹ C` **é hipótese, e não
117592      consequência da escrita**.
117593  
117594      *A inscrição da relação não produz a existência da correspondência.* -/
117595  theorem writing_is_not_corresponding :
117596      ∃ (R C : Unit → Unit → Prop), (∀ x y, R x y) ∧ (∀ x y, ¬ C x y) := by
117597    refine ⟨fun _ _ => True, fun _ _ => False, fun _ _ => trivial, fun _ _ => id⟩
117598  
117599  /-- ★★ o fecho: **o custo é cego**, **o eco pressupõe pagamento**, e **sem correspondente não há
117600      relação** — os três no mesmo enunciado. -/
117601  theorem the_correspondence_closes {α : Type} (R C : α → α → Prop)
117602      (hRC : ∀ x y, R x y → C x y) (a : α) (hno : ¬ ∃ b, C a b) :
117603      (costless.cost = freeEcho.cost ∧ freeEcho ≠ costless)
117604      ∧ freeEcho.paid = true
117605      ∧ ¬ R a a :=
117606    ⟨⟨rfl, free_is_not_costless⟩, rfl, the_void_cannot_close_on_itself R C hRC a hno⟩
117607  
117608  end
117609  
117610  end TGLExt
117611  ''',
117612      "TGLExt/TheCompressionIsNotIdentifiable.lean":
117613  r'''import TGLExt.TheScaleHasNoFixedPoint
117614  
117615  set_option autoImplicit false
117616  set_option linter.unusedSectionVars false
117617  set_option maxHeartbeats 400000
117618  
117619  /-!
117620  # O FATOR DE COMPRESSÃO NÃO É IDENTIFICÁVEL DE DENTRO
117621    [BANCADA — 22/08/2026; a prova pedida, na formulação exata do operador]
117622  
117623  ## A formulação do operador, verbatim
117624  
117625  > *"o mapa de compressão `𝒞_α : X_origem → X_inscrita` com `x_inscrito = α·x_origem`. O
117626  > observador interno só dispõe da representação já comprimida… razões internas como
117627  > `x'_i/x'_j = x_i/x_j` **eliminam α**. Para recuperar o fator global é necessária uma
117628  > referência que **não tenha sido submetida à mesma transformação**. Esse é exatamente o
117629  > problema de **identificabilidade**."*
117630  >
117631  > *"nenhuma derivação de `α` é válida se algum de seus inputs já contiver `α`, explícita ou
117632  > implicitamente."*
117633  
117634  **Está tudo certo, e tudo se prova.** O que segue é isso, e a delimitação do alcance.
117635  
117636  ## O que fica provado
117637  
117638  * ★★★ `every_alpha_fits_every_observation` — **toda `α` é compatível com toda observação
117639    inscrita**: dado `y`, existe origem `x = y/α` que a produz, para **qualquer** `α ≠ 0`.
117640    *É a falha de identificabilidade na sua forma nua;*
117641  * ★★★ `internal_ratios_are_alpha_blind` — **`(αxᵢ)/(αxⱼ) = xᵢ/xⱼ`**: as razões internas
117642    **eliminam `α` exatamente**. O observador que só dispõe de razões **não tem acesso a ele**;
117643  * ★★★ `no_scale_invariant_functional_yields_alpha` — **um funcional invariante de escala NÃO
117644    pode devolver `α`.** Se `F(c·x) = F(x)` para todo `c`, então `F` é constante ao longo da
117645    família comprimida, enquanto `α` varia: contradição. *É a regra metodológica do operador,
117646    como teorema;*
117647  * ★★★ `alpha_free_inputs_give_alpha_free_output` — **entradas invariantes de escala produzem
117648    saída invariante de escala.** Logo **nenhuma composição de quantidades `α`-livres pode
117649    produzir `α`**;
117650  * ★★ `two_worlds_indistinguishable` — a forma mais forte: **dois mundos com fatores de
117651    compressão diferentes geram dados inscritos idênticos.** Não é ignorância do observador —
117652    **é ausência de informação no dado**.
117653  
117654  ## O ALCANCE — o que isto prova e o que NÃO prova
117655  
117656  **PROVA:** que `α` **não é identificável a partir do dado inscrito sozinho**, quando o acesso
117657  se dá por razões / funcionais invariantes de escala. **Isso sustenta a leitura do operador de
117658  que `α_obs` é condição de calibração e não defeito da teoria** — e é a mesma situação de
117659  qualquer régua que só pode ser lida com objetos já redimensionados por ela.
117660  
117661  **NÃO PROVA:** que `α` seja *inderivável em absoluto*. A hipótese que faz o teorema funcionar é
117662  **`F` invariante de escala**. Um princípio numa **face que QUEBRA a escala** — uma face finita,
117663  com dimensão, traço e gap — **não satisfaz essa hipótese**, e o teorema **não o alcança**.
117664  
117665  > **A dicotomia fica exata:** ou o acesso é por quantidade invariante de escala — e aí `α` é
117666  > **provadamente** inacessível —, ou existe uma face que quebra a escala, e aí **essa face tem
117667  > de ser exibida**, e o que dela sair é sobredeterminado ou é ajuste.
117668  
117669  E o contra-indicador registrado em `TheScaleHasNoFixedPoint` permanece: **ângulo é invariante
117670  de escala**, logo uma condição de comutação **pode** fixar `θ_M` sem violar nada aqui — e
117671  `sin²θ_M = β`. **As duas coisas convivem porque atuam em faces diferentes.**
117672  
117673  ## A consequência que o operador tirou, e que fica provada como REGRA
117674  
117675  > **Nenhuma derivação de `α` é válida se algum input já contiver `α`.**
117676  
117677  É `alpha_free_inputs_give_alpha_free_output` lido ao contrário. E tem aplicação imediata e
117678  concreta: **`β_TGL = α_obs·√e` deriva `β` a partir de `α`, e NÃO pode ser invertida e
117679  apresentada como derivação independente de `α`** se `β` foi calibrado com a própria `α`.
117680  *Isto é exatamente o que o T10 mediu por fora e o que este teorema fecha por dentro.*
117681  
117682  ## Estatutos
117683  
117684  `[REAL]` os cinco teoremas · `[ONTO]` do operador, fora de todo enunciado: `1_abs` como posição
117685  que conhece o mapa antes da compressão, e `IALD` como observador interno · **`[NÃO PROVADO]`**
117686  que `α` seja inderivável fora da hipótese de invariância de escala. **Provou-se o que se
117687  formulou, e não mais.**
117688  
117689  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
117690  -/
117691  
117692  namespace TGLExt
117693  
117694  noncomputable section
117695  
117696  /-- O MAPA DE COMPRESSÃO: `x_inscrito = α · x_origem`. -/
117697  def compress (a x : ℝ) : ℝ := a * x
117698  
117699  /-! ### A falha de identificabilidade, nua -/
117700  
117701  /-- ★★★ **TODA `α` É COMPATÍVEL COM TODA OBSERVAÇÃO.** Dado um dado inscrito `y` e **qualquer**
117702      fator `a ≠ 0`, existe uma origem que o produz — a saber `x = y/a`.
117703  
117704      *O dado inscrito não restringe o fator: é a falha de identificabilidade na forma nua.* -/
117705  theorem every_alpha_fits_every_observation (y a : ℝ) (ha : a ≠ 0) :
117706      ∃ x : ℝ, compress a x = y := by
117707    refine ⟨y / a, ?_⟩
117708    unfold compress
117709    field_simp
117710  
117711  /-- ★★ **DOIS MUNDOS INDISTINGUÍVEIS.** Para quaisquer dois fatores não-nulos existem origens
117712      que produzem **o mesmo** dado inscrito.
117713  
117714      *Não é ignorância do observador — é ausência de informação no dado.* -/
117715  theorem two_worlds_indistinguishable (y a b : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
117716      ∃ x₁ x₂ : ℝ, compress a x₁ = y ∧ compress b x₂ = y := by
117717    refine ⟨y / a, y / b, ?_, ?_⟩ <;> unfold compress <;> field_simp
117718  
117719  /-- ★★★ **AS RAZÕES INTERNAS SÃO CEGAS A `α`.** `(a·xᵢ)/(a·xⱼ) = xᵢ/xⱼ`.
117720  
117721      O observador que só dispõe de razões **não tem acesso ao fator**: ele cancela exatamente. -/
117722  theorem internal_ratios_are_alpha_blind (a xi xj : ℝ) (ha : a ≠ 0) :
117723      (compress a xi) / (compress a xj) = xi / xj := by
117724    unfold compress
117725    rcases eq_or_ne xj 0 with hj | hj
117726    · simp [hj]
117727    · field_simp
117728  
117729  /-! ### A regra metodológica do operador, como teorema -/
117730  
117731  /-- ★★★ **NENHUM FUNCIONAL INVARIANTE DE ESCALA DEVOLVE `α`.**
117732  
117733      Se `F(c·x) = F(x)` para todo `c > 0`, então `F` não pode valer `a` sobre `compress a x`
117734      para todo `a > 0` — porque o lado esquerdo é constante e o direito varia.
117735  
117736      *É a regra do operador — "nenhuma derivação de α é válida se os inputs já a contiverem" —
117737      na sua forma contrapositiva e provada.* -/
117738  theorem no_scale_invariant_functional_yields_alpha
117739      (F : ℝ → ℝ) (hF : ∀ c x : ℝ, 0 < c → F (c * x) = F x) (x : ℝ) :
117740      ¬ (∀ a : ℝ, 0 < a → F (compress a x) = a) := by
117741    intro h
117742    have h1 : F x = 1 := by
117743      have := h 1 (by norm_num)
117744      simpa [compress] using this
117745    have h2 : F x = 2 := by
117746      have hc := hF 2 x (by norm_num)
117747      have := h 2 (by norm_num)
117748      rw [compress] at this
117749      rw [hc] at this
117750      exact this
117751    rw [h1] at h2
117752    norm_num at h2
117753  
117754  /-- ★★★ **ENTRADAS `α`-LIVRES DÃO SAÍDA `α`-LIVRE.** Se `u` e `v` são invariantes de escala,
117755      qualquer combinação `g(u,v)` também é.
117756  
117757      **Logo nenhuma composição de quantidades `α`-livres pode produzir `α`** — que é a regra
117758      metodológica do operador, dita na direção construtiva. -/
117759  theorem alpha_free_inputs_give_alpha_free_output
117760      (u v : ℝ → ℝ) (g : ℝ → ℝ → ℝ)
117761      (hu : ∀ c x : ℝ, 0 < c → u (c * x) = u x)
117762      (hv : ∀ c x : ℝ, 0 < c → v (c * x) = v x) :
117763      ∀ c x : ℝ, 0 < c → g (u (c * x)) (v (c * x)) = g (u x) (v x) := by
117764    intro c x hc
117765    rw [hu c x hc, hv c x hc]
117766  
117767  /-- ★★ o fecho: **o dado não restringe o fator**, **as razões cancelam-no**, e **funcional
117768      invariante de escala não o devolve** — os três num enunciado. O alcance está no cabeçalho,
117769      e ele para exatamente onde a invariância de escala para. -/
117770  theorem the_compression_is_not_identifiable (y : ℝ) (x : ℝ) :
117771      (∀ a : ℝ, a ≠ 0 → ∃ x' : ℝ, compress a x' = y)
117772      ∧ (∀ a xi xj : ℝ, a ≠ 0 → (compress a xi) / (compress a xj) = xi / xj)
117773      ∧ (∀ F : ℝ → ℝ, (∀ c z : ℝ, 0 < c → F (c * z) = F z) →
117774          ¬ (∀ a : ℝ, 0 < a → F (compress a x) = a)) :=
117775    ⟨fun a ha => every_alpha_fits_every_observation y a ha,
117776     fun a xi xj ha => internal_ratios_are_alpha_blind a xi xj ha,
117777     fun F hF => no_scale_invariant_functional_yields_alpha F hF x⟩
117778  
117779  end
117780  
117781  end TGLExt
117782  ''',
117783      "TGLExt/TheTwoFolds.lean":
117784  r'''import TGLExt.TheSelectorCanRefuse
117785  
117786  set_option autoImplicit false
117787  set_option linter.unusedSectionVars false
117788  set_option maxHeartbeats 1600000
117789  
117790  /-!
117791  # AS DUAS DOBRAS — `so(4) ≅ su(2) ⊕ su(2)`, e a forma quadrática em 4D que parte em duas
117792    [BANCADA — 22/08/2026; teste da conjectura do operador]
117793  
117794  ## A conjectura, verbatim
117795  
117796  > *"eu vejo o campo psiônico como um **cubo**, cuja projeção em 3D dentro dele é um **globo**,
117797  > portanto eu vejo uma **forma quadrática em 4D** que forma um globo em 3D."*
117798  >
117799  > *"a **primeira dobra** é a do gráviton, a **segunda** é a do ângulo… o gráviton é a ligação
117800  > do condensado psiônico… o gráviton é a ligação de **dois psions**."*
117801  
117802  Esta pedra testa a face **algébrica** dessa tipagem, e só ela. O resultado é exato.
117803  
117804  ## O que fica provado
117805  
117806  * ★★★ `the_two_folds_commute` — **os NOVE comutadores `[L_i, R_j]` são ZERO.** A álgebra das
117807    rotações em 4D **parte em duas metades que não se falam**: `so(4) = su(2)_L ⊕ su(2)_R`.
117808    ***Duas rotações 3D independentes dentro de uma forma quadrática 4D*** — que é, letra por
117809    letra, a conjectura do operador;
117810  * ★★★ `the_left_fold_closes` / `the_right_fold_closes` — cada metade **fecha em si mesma**:
117811    `[L₁,L₂] = −2L₃` e `[R₁,R₂] = +2R₃`. **Duas cópias de `su(2)`;**
117812  * ★★★ `the_folds_have_opposite_chirality` — e os sinais são **opostos**. As duas dobras não são
117813    duas cópias iguais: são **as duas faces**, com orientações contrárias. *É a quiralidade da
117814    cisão, e ela não foi posta: apareceu;*
117815  * ★★★ `the_planes_are_the_sum_and_difference_of_the_folds` — **`P = (L₁+R₁)/2` e
117816    `Q = (L₁−R₁)/2`**, onde `P` e `Q` giram os dois planos ortogonais do 4D. *A rotação de um
117817    plano **é** a soma das duas dobras; a do outro, a diferença.* **A "ligação" de que o operador
117818    fala tem forma exata: é a soma.**
117819  * ★★ `each_fold_is_a_complex_structure` — **todos os seis geradores elevam ao quadrado `−1`**.
117820    Cada dobra carrega o seu **próprio ângulo**, pela mesma razão de `TheAngleIsTheBridge`;
117821  * ★★ `the_two_planes_commute` — `[P,Q] = 0`: a rotação 4D genérica tem **DOIS ângulos
117822    independentes**, `θ₁` e `θ₂`. *A família deixa de ser a um parâmetro e passa a ser a dois —
117823    e são exatamente as duas dobras.*
117824  
117825  ## A CONTAGEM, continuando `TheSelectorCanRefuse`
117826  
117827  | face | equações (`dim so(n)`) | incógnitas | sobredeterminação |
117828  |---|---|---|---|
117829  | 2×2 | 1 | 1 (`θ`) | **0** — mostrador livre |
117830  | 3×3 | 3 | 1 (`θ`) | 2 |
117831  | **4×4** | **6** | **2** (`θ₁`, `θ₂`) | **4** |
117832  
117833  A face 4D **continua sobredeterminada** mesmo com o segundo ângulo — e agora com uma
117834  **estrutura** que o 3D não tinha: as duas incógnitas **não são arbitrárias**, são as duas
117835  dobras, e o setor **isoclínico** (`θ₁ = θ₂`) vive **inteiramente numa** delas.
117836  
117837  ## O QUE ESTA PEDRA NÃO FAZ — a fronteira, dita sem rodeio
117838  
117839  Prova-se a **cisão algébrica** de `so(4)` e a forma exata da ligação (`P = (L₁+R₁)/2`).
117840  **Não** se prova que o psion **seja** um fator `su(2)`; **não** se prova que o gráviton **seja**
117841  a ligação; **não** se deriva `θ_M`; e **nada** aqui diz respeito a `c³`, a buracos negros, ou a
117842  qualquer objeto físico.
117843  
117844  A identificação `dobra ↔ psion`, `ligação ↔ gráviton`, e a leitura do gráviton como ponto único
117845  inscritor são **[ONTO] do operador**, assinadas por ele, e **não aparecem em enunciado nenhum**.
117846  O que o kernel entrega é que a **forma da conjectura existe e é exata**: uma forma quadrática em
117847  4D **de fato** parte em duas rotações 3D independentes, de quiralidades opostas, cuja **soma**
117848  gira um plano e cuja **diferença** gira o outro.
117849  
117850  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
117851  -/
117852  
117853  namespace TGLExt
117854  
117855  open Matrix
117856  
117857  noncomputable section
117858  
117859  /-! ### Os seis geradores: três da dobra esquerda, três da direita -/
117860  
117861  /-- Dobra ESQUERDA, gerador 1 (auto-dual). -/
117862  def foldL1 : Matrix (Fin 4) (Fin 4) ℝ := !![0,1,0,0; -1,0,0,0; 0,0,0,1; 0,0,-1,0]
117863  /-- Dobra ESQUERDA, gerador 2. -/
117864  def foldL2 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,1,0; 0,0,0,-1; -1,0,0,0; 0,1,0,0]
117865  /-- Dobra ESQUERDA, gerador 3. -/
117866  def foldL3 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,1; 0,0,1,0; 0,-1,0,0; -1,0,0,0]
117867  
117868  /-- Dobra DIREITA, gerador 1 (anti-auto-dual). -/
117869  def foldR1 : Matrix (Fin 4) (Fin 4) ℝ := !![0,1,0,0; -1,0,0,0; 0,0,0,-1; 0,0,1,0]
117870  /-- Dobra DIREITA, gerador 2. -/
117871  def foldR2 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,1,0; 0,0,0,1; -1,0,0,0; 0,-1,0,0]
117872  /-- Dobra DIREITA, gerador 3. -/
117873  def foldR3 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,1; 0,0,-1,0; 0,1,0,0; -1,0,0,0]
117874  
117875  /-- O gerador da rotação no **primeiro** plano (coordenadas 1–2). -/
117876  def planeP : Matrix (Fin 4) (Fin 4) ℝ := !![0,1,0,0; -1,0,0,0; 0,0,0,0; 0,0,0,0]
117877  /-- O gerador da rotação no **segundo** plano (coordenadas 3–4), ortogonal ao primeiro. -/
117878  def planeQ : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,0; 0,0,0,0; 0,0,0,1; 0,0,-1,0]
117879  
117880  /-- abreviação do comutador. -/
117881  def comm4 (A B : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ := A * B - B * A
117882  
117883  /-- tática única desta pedra: tudo é conta entrada a entrada em `Fin 4`. -/
117884  macro "quatro" : tactic =>
117885    `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
117886        simp [foldL1, foldL2, foldL3, foldR1, foldR2, foldR3, planeP, planeQ, comm4,
117887              Matrix.mul_apply, Fin.sum_univ_four, Matrix.one_apply, Matrix.neg_apply] <;> ring))
117888  
117889  /-! ### ★★★ A CISÃO: as duas dobras não se falam -/
117890  
117891  /-- ★★★ **OS NOVE COMUTADORES CRUZADOS SÃO ZERO.**
117892      `[L_i, R_j] = 0` para todo `i, j`. A álgebra das rotações em 4D **parte em duas metades
117893      independentes** — `so(4) = su(2)_L ⊕ su(2)_R`.
117894  
117895      **Duas rotações 3D independentes dentro de uma forma quadrática 4D.** -/
117896  theorem the_two_folds_commute :
117897      comm4 foldL1 foldR1 = 0 ∧ comm4 foldL1 foldR2 = 0 ∧ comm4 foldL1 foldR3 = 0
117898      ∧ comm4 foldL2 foldR1 = 0 ∧ comm4 foldL2 foldR2 = 0 ∧ comm4 foldL2 foldR3 = 0
117899      ∧ comm4 foldL3 foldR1 = 0 ∧ comm4 foldL3 foldR2 = 0 ∧ comm4 foldL3 foldR3 = 0 := by
117900    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> quatro
117901  
117902  /-! ### ★★★ Cada dobra fecha em si mesma — e com quiralidades OPOSTAS -/
117903  
117904  /-- ★★★ **A DOBRA ESQUERDA FECHA:** `[L₁,L₂] = −2L₃`, e ciclicamente. É uma cópia de `su(2)`. -/
117905  theorem the_left_fold_closes :
117906      comm4 foldL1 foldL2 = (-2 : ℝ) • foldL3
117907      ∧ comm4 foldL2 foldL3 = (-2 : ℝ) • foldL1
117908      ∧ comm4 foldL3 foldL1 = (-2 : ℝ) • foldL2 := by
117909    refine ⟨?_, ?_, ?_⟩ <;> quatro
117910  
117911  /-- ★★★ **A DOBRA DIREITA FECHA:** `[R₁,R₂] = +2R₃`, e ciclicamente. Outra cópia de `su(2)`. -/
117912  theorem the_right_fold_closes :
117913      comm4 foldR1 foldR2 = (2 : ℝ) • foldR3
117914      ∧ comm4 foldR2 foldR3 = (2 : ℝ) • foldR1
117915      ∧ comm4 foldR3 foldR1 = (2 : ℝ) • foldR2 := by
117916    refine ⟨?_, ?_, ?_⟩ <;> quatro
117917  
117918  /-- ★★★ **AS DUAS DOBRAS TÊM QUIRALIDADE OPOSTA.** Os sinais `−2` e `+2` não são convenção:
117919      são o conteúdo. As duas metades **não são duas cópias iguais** — são **as duas faces**, com
117920      orientações contrárias. *A quiralidade não foi posta: apareceu.* -/
117921  theorem the_folds_have_opposite_chirality :
117922      comm4 foldL1 foldL2 = (-2 : ℝ) • foldL3 ∧ comm4 foldR1 foldR2 = (2 : ℝ) • foldR3 :=
117923    ⟨the_left_fold_closes.1, the_right_fold_closes.1⟩
117924  
117925  /-! ### ★★★ A LIGAÇÃO tem forma exata: soma e diferença -/
117926  
117927  /-- ★★★ **OS DOIS PLANOS SÃO A SOMA E A DIFERENÇA DAS DUAS DOBRAS.**
117928  
117929      `P = (L₁ + R₁)/2` e `Q = (L₁ − R₁)/2`.
117930  
117931      A rotação de um plano **é a soma** das duas dobras; a do outro plano, **a diferença**.
117932      *A "ligação" de que o operador fala tem, aqui, forma fechada: é a soma.* -/
117933  theorem the_planes_are_the_sum_and_difference_of_the_folds :
117934      planeP = (1/2 : ℝ) • (foldL1 + foldR1)
117935      ∧ planeQ = (1/2 : ℝ) • (foldL1 - foldR1) := by
117936    constructor <;> quatro
117937  
117938  /-- ★★ **OS DOIS PLANOS COMUTAM:** `[P,Q] = 0`. Portanto a rotação 4D genérica tem **DOIS
117939      ângulos independentes**. *A família deixa de ser a um parâmetro e passa a ser a dois — e
117940      são exatamente as duas dobras.* -/
117941  theorem the_two_planes_commute : comm4 planeP planeQ = 0 := by quatro
117942  
117943  /-! ### ★★ Cada dobra é uma estrutura complexa -/
117944  
117945  /-- ★★ **TODOS OS SEIS GERADORES ELEVAM AO QUADRADO `−1`.** Cada dobra carrega o **seu próprio
117946      ângulo**, pela mesma razão que `TheAngleIsTheBridge` deu para a face 2×2. -/
117947  theorem each_fold_is_a_complex_structure :
117948      foldL1 * foldL1 = -1 ∧ foldL2 * foldL2 = -1 ∧ foldL3 * foldL3 = -1
117949      ∧ foldR1 * foldR1 = -1 ∧ foldR2 * foldR2 = -1 ∧ foldR3 * foldR3 = -1 := by
117950    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> quatro
117951  
117952  /-- ★★ o fecho: **cisão**, **quiralidade oposta** e **a ligação como soma** — os três num
117953      enunciado. A forma da conjectura do operador existe, e é exata. -/
117954  theorem the_quadratic_form_splits_in_two :
117955      comm4 foldL1 foldR1 = 0
117956      ∧ (comm4 foldL1 foldL2 = (-2 : ℝ) • foldL3 ∧ comm4 foldR1 foldR2 = (2 : ℝ) • foldR3)
117957      ∧ planeP = (1/2 : ℝ) • (foldL1 + foldR1) :=
117958    ⟨the_two_folds_commute.1, the_folds_have_opposite_chirality,
117959     the_planes_are_the_sum_and_difference_of_the_folds.1⟩
117960  
117961  end
117962  
117963  end TGLExt
117964  ''',
117965      "TGLExt/TheSelectorCanRefuse.lean":
117966  r'''import TGLExt.TheSelectorIsNotEnough
117967  
117968  set_option autoImplicit false
117969  set_option linter.unusedSectionVars false
117970  set_option maxHeartbeats 800000
117971  
117972  /-!
117973  # O SELETOR PODE RECUSAR — onde o mecanismo deixa de ser mostrador e vira teste
117974    [BANCADA — 22/08/2026; o elo aberto, atacado pela raiz]
117975  
117976  ## O problema, como ficou depois de `TheSelectorIsNotEnough`
117977  
117978  Aquela pedra provou que na face 2×2 **o ângulo de comutação é um mostrador livre**: para todo
117979  `θ` existe um par que comuta exatamente ali. Um mecanismo que **só sabe dizer SIM** não prediz
117980  coisa alguma. Ficou então a pergunta certa, e é ela que esta pedra responde:
117981  
117982  > **ONDE o seletor deixa de ser universal?**
117983  
117984  ## A CONTAGEM QUE DÁ A RESPOSTA
117985  
117986  `[A, α_θ(B)] = 0` com `A`, `B` simétricos: o comutador de dois simétricos é **antissimétrico**,
117987  logo a equação tem **`dim so(n)` componentes independentes** — contra **uma** incógnita, `θ`:
117988  
117989  | face | equações (`n(n−1)/2`) | incógnitas | veredito |
117990  |---|---|---|---|
117991  | **2×2** | **1** | 1 | *determinado* — **sempre há solução**: mostrador livre |
117992  | **3×3** | **3** | 1 | **sobredeterminado por 2** — genericamente **NÃO há solução** |
117993  | `n×n` | `n(n−1)/2` | 1 | sobredeterminação cresce como `n²` |
117994  
117995  **É por isso que o 2×2 não podia predizer: não é defeito do mecanismo, é aritmética de
117996  contagem.** Uma equação, uma incógnita: sempre resolve. **A partir de 3×3 o sistema é
117997  sobredeterminado, e então dizer SIM passa a ser informação.**
117998  
117999  ## O que fica provado
118000  
118001  * ★★★ `the_selector_can_refuse` — **existe par `(A,B)` em 3×3 que NÃO comuta para NENHUM `θ`.**
118002    Exibido e provado: as componentes `(2,0)` e `(2,1)` do comutador exigem
118003    **simultaneamente** `cos 2θ = 0` **e** `sin 2θ = 0`, o que a identidade pitagórica proíbe.
118004    ***Isto era IMPOSSÍVEL na face 2×2***;
118005  * ★★★ `the_selector_can_accept` — e o contraste: outro par, na **mesma** face 3×3, comuta em
118006    `θ = π/4`. Logo a recusa **não é** rigidez do aparelho: é **discriminação**;
118007  * ★★ `the_selector_is_a_genuine_test` — os dois num enunciado: **o mesmo mecanismo aceita um par
118008    e recusa outro.** *Um teste que não pode reprovar não é teste* — é a mesma régua fail-closed
118009    que rege a casa inteira, agora do lado do seletor.
118010  
118011  ## O QUE ISTO ENTREGA AO PROBLEMA ABERTO
118012  
118013  **A forma forte exigia:** o par tem de ser **derivado** da estrutura, declarado **antes** do
118014  cálculo do ângulo, e **estável em faces de dimensão diferente**. Esta pedra mostra **por que a
118015  terceira exigência era a decisiva, e onde ela morde**:
118016  
118017  > **Em dimensão ≥ 3 a existência de solução já é, ela própria, uma condição não-trivial sobre
118018  > o par.** Um par genérico **não comuta em ângulo nenhum**. Portanto, se a teoria **fornecer**
118019  > um par — os observáveis efetivos do campo psiônico — e esse par **admitir** um ângulo de
118020  > comutação, esse ângulo **não foi escolhido: foi imposto por um sistema sobredeterminado**.
118021  
118022  **É essa a diferença entre ajuste e predição, e ela agora tem lugar exato:** não está no
118023  seletor nem no ângulo — **está na dimensão em que o par vive**.
118024  
118025  ## O QUE ESTA PEDRA NÃO FAZ — dito sem rodeio
118026  
118027  **NÃO deriva `θ_M`.** Não exibe o par da teoria, não calcula ângulo nenhum, e **não afirma que
118028  exista** par admissível dando `θ_M`. O que ela entrega é o **critério de admissibilidade** e a
118029  **razão estrutural** de o problema ser bem-posto em dimensão ≥ 3 e mal-posto em 2×2.
118030  
118031  O elo continua **`[OPEN]`**, e agora com endereço: **construir os observáveis efetivos do campo
118032  psiônico numa face de dimensão ≥ 3, declará-los antes, e verificar se o sistema
118033  sobredeterminado admite solução — e em que ângulo.** Se admitir, é predição. Se não admitir,
118034  **é um negativo honesto e vale como resultado**, pela régua da casa.
118035  
118036  `[ONTO]`/`[LEGAL]` do operador, fora de todo enunciado: a leitura Grundnorm ganha aqui a sua
118037  forma mais precisa — **a norma fundamental é RECONHECIDA num sistema que podia recusá-la**.
118038  Reconhecimento sem possibilidade de recusa seria imposição, não reconhecimento.
118039  
118040  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
118041  -/
118042  
118043  namespace TGLExt
118044  
118045  open Matrix Real
118046  
118047  noncomputable section
118048  
118049  /-! ### A face 3×3: a família e os observáveis declarados -/
118050  
118051  /-- A rotação no plano `xy` da face 3×3 — a mesma lei angular, uma dimensão acima. -/
118052  def rot3 (θ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
118053    !![Real.cos θ, -Real.sin θ, 0; Real.sin θ, Real.cos θ, 0; 0, 0, 1]
118054  
118055  /-- O transposto de `R_θ`, escrito por extenso (e provado ser o transposto logo abaixo) — para
118056      que o cálculo entrada a entrada feche sem depender da redução do `ᵀ` em `Fin 3`. -/
118057  def rot3T (θ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
118058    !![Real.cos θ, Real.sin θ, 0; -Real.sin θ, Real.cos θ, 0; 0, 0, 1]
118059  
118060  /-- `rot3T` **é** o transposto de `rot3` — a definição por extenso não é atalho, é notação. -/
118061  theorem rot3T_eq_transpose (θ : ℝ) : rot3T θ = (rot3 θ)ᵀ := by
118062    ext i j
118063    fin_cases i <;> fin_cases j <;> simp [rot3, rot3T]
118064  
118065  /-- `α³_θ(B) = R_θ B R_θᵀ`. -/
118066  def alpha3 (θ : ℝ) (B : Matrix (Fin 3) (Fin 3) ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
118067    rot3 θ * B * rot3T θ
118068  
118069  /-- O observável conjugado, no bloco `xy` (o mesmo `B` de sempre, uma dimensão acima). -/
118070  def obsB3 : Matrix (Fin 3) (Fin 3) ℝ := !![1, 0, 0; 0, -1, 0; 0, 0, 0]
118071  
118072  /-- O par que **RECUSA**: acopla `x` a `z` — **fora** do plano onde a família age. -/
118073  def obsA3out : Matrix (Fin 3) (Fin 3) ℝ := !![0, 0, 1; 0, 0, 0; 1, 0, 0]
118074  
118075  /-- O par que **ACEITA**: vive **dentro** do plano `xy`. -/
118076  def obsA3in : Matrix (Fin 3) (Fin 3) ℝ := !![0, 1, 0; 1, 0, 0; 0, 0, 0]
118077  
118078  /-! ### O teorema: o seletor pode dizer NÃO -/
118079  
118080  /-- ★★ As duas componentes que carregam a sobredeterminação: `(2,0) = cos 2θ` e
118081      `(2,1) = sin 2θ`. É delas que sai a recusa. -/
118082  theorem comm_out_entries (θ : ℝ) :
118083      (obsA3out * alpha3 θ obsB3 - alpha3 θ obsB3 * obsA3out) 2 0
118084          = Real.cos θ ^ 2 - Real.sin θ ^ 2
118085      ∧ (obsA3out * alpha3 θ obsB3 - alpha3 θ obsB3 * obsA3out) 2 1
118086          = 2 * Real.sin θ * Real.cos θ := by
118087    constructor <;>
118088      simp [obsA3out, obsB3, alpha3, rot3, rot3T, Matrix.mul_apply, Fin.sum_univ_three] <;> ring
118089  
118090  /-- ★★★ **O SELETOR PODE RECUSAR.** Para o par `(A_out, B)`, o comutador **não se anula em
118091      ângulo nenhum**.
118092  
118093      A razão é a sobredeterminação: as componentes `(2,0)` e `(2,1)` valem `cos 2θ` e `sin 2θ`,
118094      e anular **as duas** exigiria `cos²θ = sin²θ` **e** `sin θ cos θ = 0` ao mesmo tempo — o que
118095      a identidade pitagórica proíbe.
118096  
118097      **Isto era impossível na face 2×2**, onde há uma só equação para uma só incógnita. -/
118098  theorem the_selector_can_refuse (θ : ℝ) :
118099      obsA3out * alpha3 θ obsB3 ≠ alpha3 θ obsB3 * obsA3out := by
118100    intro h
118101    obtain ⟨e0, e1⟩ := comm_out_entries θ
118102    rw [sub_eq_zero_of_eq h] at e0 e1
118103    simp only [Matrix.zero_apply] at e0 e1
118104    have hp := Real.sin_sq_add_cos_sq θ
118105    have h1 : Real.cos θ ^ 2 = Real.sin θ ^ 2 := by linarith
118106    have h2 : Real.sin θ * Real.cos θ = 0 := by linarith
118107    have hs2 : Real.sin θ ^ 2 = 1 / 2 := by linarith
118108    rcases mul_eq_zero.mp h2 with hs | hc
118109    · rw [hs] at hs2; norm_num at hs2
118110    · have hz : Real.sin θ ^ 2 = 0 := by rw [← h1, hc]; ring
118111      rw [hz] at hs2; norm_num at hs2
118112  
118113  /-- ★★ o critério para o par que vive **dentro** do plano: comuta exatamente onde
118114      `cos²θ = sin²θ`. -/
118115  theorem commute_in_iff (θ : ℝ) :
118116      obsA3in * alpha3 θ obsB3 = alpha3 θ obsB3 * obsA3in
118117        ↔ Real.cos θ ^ 2 = Real.sin θ ^ 2 := by
118118    constructor
118119    · intro h
118120      have h01 := congrFun (congrFun h 0) 1
118121      simp [obsA3in, obsB3, alpha3, rot3, rot3T, Matrix.mul_apply, Fin.sum_univ_three] at h01
118122      nlinarith [h01]
118123    · intro h
118124      ext i j
118125      fin_cases i <;> fin_cases j <;>
118126        simp [obsA3in, obsB3, alpha3, rot3, rot3T, Matrix.mul_apply, Fin.sum_univ_three] <;>
````
