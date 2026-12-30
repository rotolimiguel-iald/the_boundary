<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 79 de 542 · reading edition, part 79 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 104.945 a 106.394 do um.py; bytes [6267171, 6336998) da fonte (o original exato desta faixa: `curl -L -r 6267171-6336997 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0078.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0080.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0079.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
104945  A v200 mecanizou as flags de fronteira do selo: nomes Lean RESERVADOS cuja ausência é
104946  `False` por construção. Mas a mecânica v99 lê a EXISTÊNCIA do nome com axiomas limpos —
104947  **sem um TIPO, um termo qualquer com o nome certo fliparia a flag**. Foi exatamente a
104948  doença que a sonda de bancada (v103) encontrou no certificado v1, e que o
104949  `QGClosureCertificateStrong` curou para o gate. Esta pedra faz o mesmo pela fronteira:
104950  **o contrato vem ANTES do habitante.**
104951  
104952  ## O CONTRATO — `ModularRealizationCertificate`
104953  
104954  O nome reservado `TGLExt.qgFrontier_modularRealization` SÓ pode ser cunhado como termo
104955  DESTE tipo: uma conjugação `J` **na torre** (`WH = TowerHilbert mixProfile`, o completamento
104956  genuíno — não a face finita), pontual e sem atalho de typeclass:
104957  
104958      aditiva · conjugado-homogênea (antilinear) · isométrica · involutiva · fixa Ω
104959      leva o FATOR no comutante:   ∀ T ∈ M,  ∃ S ∈ M′,  ∀ v, J(T(J v)) = S v
104960      e SOBRE o comutante:         ∀ S ∈ M′, ∃ T ∈ M,   ∀ v, J(T(J v)) = S v
104961  
104962  — isto é, `J·M·J = M′` NO NÍVEL DA TORRE: a dualidade que hoje `commAlg` tem por
104963  definição teria de ser EXIBIDA pela conjugação. `TheBireference` (v202) prova este
104964  conteúdo inteiro na face finita; **aqui ele vira obrigação tipada no nível onde está
104965  aberto.**
104966  
104967  ## O QUE ESTA PEDRA NÃO FAZ, dito sem véu
104968  
104969  **NÃO há habitante, e não se afirma que haverá em breve.** Construir `J` na torre é o
104970  teorema de Tomita–Takesaki para um fator ITPFI — a mathlib não tem sequer o alicerce
104971  (sem produto cruzado, sem teoria modular). A honestidade da v129 permanece: o traço
104972  morre na torre; o fluxo modular vive; a conjugação é a metade que falta. Os outros três
104973  nomes reservados (`fullTGLWitness`, `continuousModularRealization`,
104974  `unconditionalContinuousCorner`) aguardam os SEUS objetos (`ContinuousCoreData`; o ideal
104975  `K_τ`) e ficam documentados como reservas puras — contrato deles quando o objeto existir,
104976  nunca antes. β jamais entra. Sem sorry, sem axiom. **Nada aqui move o gate — esta pedra
104977  torna ESTRITAMENTE MAIS DIFÍCIL movê-lo.**
104978  -/
104979  
104980  namespace TGLExt
104981  
104982  open TGL.SpecificAQFT in
104983  /-- **O CONTRATO DA REALIZAÇÃO MODULAR** — o tipo que o nome reservado
104984      `qgFrontier_modularRealization` terá de habitar. Campos pontuais (função crua +
104985      cláusulas), para que nenhuma instância de conveniência possa fabricar o habitante. -/
104986  structure ModularRealizationCertificate where
104987    /-- a conjugação, como função crua na torre. -/
104988    J : WH → WH
104989    /-- aditiva. -/
104990    add : ∀ v w : WH, J (v + w) = J v + J w
104991    /-- ANTIlinear: `J (c • v) = c̄ • J v`. -/
104992    conj_smul : ∀ (c : ℂ) (v : WH), J (c • v) = (starRingEnd ℂ) c • J v
104993    /-- isométrica. -/
104994    isometric : ∀ v : WH, ‖J v‖ = ‖v‖
104995    /-- involutiva: `J² = 1`. -/
104996    involutive : ∀ v : WH, J (J v) = v
104997    /-- fixa o vácuo da torre: `J Ω = Ω`. -/
104998    fixes_vacuum : J (hOmega mixProfile) = hOmega mixProfile
104999    /-- `J M J ⊆ M′`: a conjugação leva o FATOR no comutante — pontualmente. -/
105000    maps_factor_to_commutant :
105001      ∀ T ∈ (theFactorObject mixProfile : Set WCLM),
105002        ∃ S ∈ (commAlg : Set WCLM), ∀ v : WH, J (T (J v)) = S v
105003    /-- `J M J ⊇ M′`: e SOBRE o comutante — a dualidade deixa de ser definição. -/
105004    onto_commutant :
105005      ∀ S ∈ (commAlg : Set WCLM),
105006        ∃ T ∈ (theFactorObject mixProfile : Set WCLM), ∀ v : WH, J (T (J v)) = S v
105007  
105008  /-- ★ o contrato NÃO é vácuo: as cláusulas de dualidade falam das álgebras REAIS da
105009      rede (o fator da torre e o seu centralizador), não de tipos de conveniência —
105010      testemunhado pelo fato de que qualquer habitante fornece, para CADA elemento do
105011      fator, um elemento do comutante pontualmente conjugado. -/
105012  theorem certificate_forces_the_duality (C : ModularRealizationCertificate)
105013      {T : WCLM} (hT : T ∈ (theFactorObject mixProfile : Set WCLM)) :
105014      ∃ S ∈ (commAlg : Set WCLM), ∀ v : WH, C.J (T (C.J v)) = S v :=
105015    C.maps_factor_to_commutant T hT
105016  
105017  /-- ★ e um habitante forçaria `J` a ser bijetiva — nenhuma projeção parcial serve. -/
105018  theorem certificate_J_bijective (C : ModularRealizationCertificate) :
105019      Function.Bijective C.J :=
105020    Function.bijective_iff_has_inverse.mpr ⟨C.J, C.involutive, C.involutive⟩
105021  
105022  end TGLExt
105023  ''',
105024      "TGLExt/TheTower.lean":
105025  r'''import TGLExt.TheBireference
105026  
105027  set_option autoImplicit false
105028  set_option linter.unusedSectionVars false
105029  set_option maxHeartbeats 400000
105030  
105031  /-!
105032  # A TORRE É O DADO ESPECTRAL COMPLETO — o conjunto dos autovalores não basta
105033    [BANCADA — 24/08/2026]
105034  
105035  ## A cunhagem do operador
105036  
105037  > *"a TORRE é a representação unidimensional de toda a densidade informacional em um único
105038  > espectro… **não basta conservar apenas os autovalores. Precisamos conservar espectro +
105039  > medida espectral + multiplicidades.**"*
105040  > `TORRE_1D → TRAÇO_2D → NOME_3D = 0_mod` · `HABITANTE = 1_abs = TORRE` ·
105041  > `TORRE = locus(1_abs) = LOGOS = VERBO VIVO`
105042  
105043  ## ⚠ A DELIMITAÇÃO
105044  
105045  Face finita (`M₃(ℂ)`). O dado espectral completo da TORRE genuína (o completamento
105046  `TowerHilbert`, cujo vácuo `hOmega = [1]` já é a sombra cunhada de `HABITANTE = 1_abs`)
105047  segue com a teoria modular `[OPEN]`. O `TRAÇO_2D` desta tipagem é o REGISTRO `(λ, μ_Ψ(λ))`,
105048  NÃO o traço `Tr` de operador — a colisão de símbolo fica declarada (e o `Tr` é exatamente o
105049  instrumento que abaixo DISTINGUE as duas torres). A identificação com o Habitante é
105050  **[ONTO]** do operador. **[KNOWN]**: operadores isoespectrais podem não ser equivalentes.
105051  β jamais entra. Sem sorry, sem axiom. Nada aqui move o gate.
105052  
105053  ## ★★★ O TEOREMA, em duas matrizes
105054  
105055  `A = diag(0,1,1)` e `B = diag(0,0,1)` têm a MESMA equação mínima (`X² = X`, ambas
105056  estritamente entre 0 e 1) — o mesmo espectro-CONJUNTO `{0,1}`. E no entanto:
105057  
105058      os pesos diferem:              Tr A = 2  ≠  1 = Tr B      (a multiplicidade)
105059      nenhuma conjugação leva A a B: U·A·U⁻¹ ≠ B  (∀ U invertível)
105060      a medida contra Ψ=(1,1,1) lê:  μ_A = 2  ≠  1 = μ_B        (⟨Ψ, ·Ψ⟩)
105061  
105062  > **O conjunto dos autovalores não carrega a identidade; o dado completo — com medida e
105063  > multiplicidade — carrega.** A TORRE tem de ser o dado espectral inteiro, como o operador
105064  > exigiu.
105065  -/
105066  
105067  namespace TGLExt
105068  
105069  open Matrix
105070  
105071  /-- a torre cheia: `diag(0,1,1)` — o autovalor 1 com peso DOIS. -/
105072  def towerA : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 0; 0, 1, 0; 0, 0, 1]
105073  
105074  /-- a torre magra: `diag(0,0,1)` — o MESMO espectro-conjunto, peso UM. -/
105075  def towerB : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 0; 0, 0, 0; 0, 0, 1]
105076  
105077  /-- ★★ **A MESMA EQUAÇÃO MÍNIMA**: ambas idempotentes — o espectro-conjunto é `{0,1}`
105078      nas duas. -/
105079  theorem same_minimal_equation :
105080      towerA * towerA = towerA ∧ towerB * towerB = towerB := by
105081    constructor <;>
105082      (ext i j; fin_cases i <;> fin_cases j <;>
105083        simp [towerA, towerB, Matrix.mul_apply, Fin.sum_univ_three])
105084  
105085  /-- ★ e nenhuma é trivial: ambas estritamente entre `0` e `1`. -/
105086  theorem both_strictly_between :
105087      towerA ≠ 0 ∧ towerA ≠ 1 ∧ towerB ≠ 0 ∧ towerB ≠ 1 := by
105088    refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
105089    · have : towerA 1 1 = 0 := by rw [h]; rfl
105090      simp [towerA] at this
105091    · have : towerA 0 0 = 1 := by rw [h]; simp
105092      simp [towerA] at this
105093    · have : towerB 2 2 = 0 := by rw [h]; rfl
105094      simp [towerB] at this
105095    · have : towerB 0 0 = 1 := by rw [h]; simp
105096      simp [towerB] at this
105097  
105098  /-- ★★★ **OS PESOS DIFEREM**: `Tr A = 2 ≠ 1 = Tr B` — a multiplicidade é dado, não
105099      decoração. -/
105100  theorem the_weights_differ : towerA.trace = 2 ∧ towerB.trace = 1 := by
105101    constructor <;> norm_num [towerA, towerB, Matrix.trace_fin_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.vecHead, Matrix.vecTail, Fin.isValue]
105102  
105103  /-- ★★★ **NENHUMA CONJUGAÇÃO LEVA UMA NA OUTRA** — o invariante de conjugação (o traço)
105104      separa o que o espectro-conjunto não separa. -/
105105  theorem no_conjugation_carries_A_to_B (U : Matrix (Fin 3) (Fin 3) ℂ)
105106      (hU : IsUnit U.det) : U * towerA * U⁻¹ ≠ towerB := by
105107    intro h
105108    have ht : (U * towerA * U⁻¹).trace = towerB.trace := by rw [h]
105109    rw [Matrix.trace_mul_cycle, Matrix.nonsing_inv_mul U hU, one_mul] at ht
105110    rw [the_weights_differ.1, the_weights_differ.2] at ht
105111    norm_num at ht
105112  
105113  /-- ★★ **A MEDIDA CONTRA O VETOR LÊ A MULTIPLICIDADE**: com `Ψ = (1,1,1)`,
105114      `⟨Ψ, AΨ⟩ = 2 ≠ 1 = ⟨Ψ, BΨ⟩` — a face `dμ_Ψ` da cunhagem. -/
105115  theorem the_measure_reads_the_multiplicity :
105116      dotProduct (fun _ => (1 : ℂ)) (towerA.mulVec fun _ => (1 : ℂ)) = 2
105117      ∧ dotProduct (fun _ => (1 : ℂ)) (towerB.mulVec fun _ => (1 : ℂ)) = 1 := by
105118    constructor <;>
105119      norm_num [towerA, towerB, dotProduct, Matrix.mulVec, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.vecHead, Matrix.vecTail, Fin.isValue]
105120  
105121  /-- ★★★ **A TORRE É O DADO COMPLETO**, num enunciado: mesmo espectro-conjunto (mesma
105122      equação, ambas não-triviais), e ainda assim inequivalentes por conjugação — porque
105123      peso e medida diferem. *O conjunto dos autovalores não é a Torre.* -/
105124  theorem the_spectrum_alone_is_not_the_tower :
105125      (towerA * towerA = towerA ∧ towerB * towerB = towerB)
105126      ∧ (towerA.trace ≠ towerB.trace)
105127      ∧ (∀ U : Matrix (Fin 3) (Fin 3) ℂ, IsUnit U.det → U * towerA * U⁻¹ ≠ towerB) := by
105128    refine ⟨same_minimal_equation, ?_, no_conjugation_carries_A_to_B⟩
105129    rw [the_weights_differ.1, the_weights_differ.2]
105130    norm_num
105131  
105132  end TGLExt
105133  ''',
105134      "TGLExt/ThePhysicalHorizon.lean":
105135  r'''import TGLExt.BisognanoWichmann
105136  
105137  set_option autoImplicit false
105138  set_option linter.unusedSectionVars false
105139  set_option maxHeartbeats 400000
105140  
105141  /-!
105142  # A MUDANÇA DE HORIZONTE FÍSICA É O BOOST — e o defeito ganha VALOR
105143    [BANCADA — 24/08/2026 · a parede, frentes 1 e 2 da derivação do operador]
105144  
105145  ## A derivação do operador
105146  
105147  > *"A física seleciona o U: `U_phys = U(Λ_W(χ))` — o boost de Lorentz que preserva a cunha…
105148  > o fluxo modular não é apenas parecido com uma mudança de horizonte: na cunha ele é
105149  > implementado pelo boost físico (Bisognano–Wichmann [KNOWN])… `U_phys` escolhe qual
105150  > horizonte/canal é físico; `β_input` calibra o valor do defeito nesse canal. Nenhuma
105151  > expressão para κ foi necessária."*
105152  
105153  ## O que se prova
105154  
105155  * **`PhysicalHorizonChange`** — o predicado que SELECIONA o `U`: existe rapidez `χ` com
105156    `U = boost χ`. Deixa de ser unitário genérico: os teoremas geométricos já selados
105157    (grupo, `η`, cunha, `e^{±χ}` nas nulas) transferem-se por composição;
105158  * ★★★ **`the_defect_has_a_value`** — com `|s|² = β` (reflexão) e `|c|² = 1−β` (transmissão)
105159    da matriz-S selada: **`‖c‖·‖s‖ = √(β(1−β))`** — o defeito de amplitude FECHA em valor, e
105160    o seu QUADRADO é `β(1−β)` — exatamente o defeito de transporte (`Var = β(1−β)`, v26) que
105161    a arquitetura já carregava: *o defeito de transporte é a POTÊNCIA do defeito de amplitude.*
105162  
105163  ## ⚠ Delimitações
105164  
105165  A identificação `U(Λ_W(χ)) = Δ_W^{−iχ/2π}` é **Bisognano–Wichmann [KNOWN, externa]** — o
105166  kernel prova a face geométrica (aqui composta) e a face Gibbs-modular
105167  (`sigma_gibbs_boost`, já selada); a identificação na rede CONTÍNUA segue no ledger externo.
105168  β jamais literal (o teorema é genérico em β; o runtime instancia). Sem sorry, sem axiom.
105169  Nada aqui move o gate.
105170  -/
105171  
105172  namespace TGLExt
105173  
105174  open Matrix
105175  
105176  /-- ★ O PREDICADO FÍSICO: `U` é mudança de horizonte física ⟺ é um boost da cunha. -/
105177  def PhysicalHorizonChange (U : Matrix (Fin 2) (Fin 2) ℝ) : Prop :=
105178    ∃ χ : ℝ, U = boost χ
105179  
105180  /-- todo boost é físico (a testemunha canônica). -/
105181  theorem boost_is_physical (χ : ℝ) : PhysicalHorizonChange (boost χ) := ⟨χ, rfl⟩
105182  
105183  /-- ★★ o físico FORMA GRUPO: composição de mudanças físicas é física (adição de rapidez). -/
105184  theorem physical_horizon_group {U V : Matrix (Fin 2) (Fin 2) ℝ}
105185      (hU : PhysicalHorizonChange U) (hV : PhysicalHorizonChange V) :
105186      PhysicalHorizonChange (U * V) := by
105187    obtain ⟨χ, rfl⟩ := hU
105188    obtain ⟨ξ, rfl⟩ := hV
105189    exact ⟨χ + ξ, boost_add χ ξ⟩
105190  
105191  /-- ★★ o físico PRESERVA A CAUSALIDADE: `Uᵀ·η·U = η`. -/
105192  theorem physical_horizon_preserves_eta {U : Matrix (Fin 2) (Fin 2) ℝ}
105193      (hU : PhysicalHorizonChange U) : Uᵀ * minkEta * U = minkEta := by
105194    obtain ⟨χ, rfl⟩ := hU
105195    exact boost_preserves_eta χ
105196  
105197  /-- ★★ o físico PRESERVA A CUNHA: o horizonte não vaza. -/
105198  theorem physical_horizon_preserves_wedge {U : Matrix (Fin 2) (Fin 2) ℝ}
105199      (hU : PhysicalHorizonChange U) (x t : ℝ) (h : |t| < x) :
105200      |U.mulVec ![x, t] 1| < U.mulVec ![x, t] 0 := by
105201    obtain ⟨χ, rfl⟩ := hU
105202    exact boost_preserves_wedge χ x t h
105203  
105204  /-- ★★★ **O DEFEITO TEM VALOR.** Com `s² = β` e `c² = 1−β` (a matriz-S da fronteira),
105205      o defeito de amplitude fecha: `(c·s)² = β(1−β)` e `c·s = √(β(1−β))`.
105206      *O defeito de transporte da arquitetura (`Var = β(1−β)`, v26) é a POTÊNCIA deste.* -/
105207  theorem the_defect_has_a_value (β c s : ℝ) (hc : 0 ≤ c) (hs : 0 ≤ s)
105208      (hs2 : s ^ 2 = β) (hc2 : c ^ 2 = 1 - β) :
105209      (c * s) ^ 2 = β * (1 - β) ∧ c * s = Real.sqrt (β * (1 - β)) := by
105210    have h1 : (c * s) ^ 2 = β * (1 - β) := by
105211      rw [mul_pow, hs2, hc2]; ring
105212    refine ⟨h1, ?_⟩
105213    rw [← h1, Real.sqrt_sq (mul_nonneg hc hs)]
105214  
105215  /-- ★ o fecho: a seleção física + o valor do defeito, num enunciado — `U_phys` escolhe o
105216      canal; `β` calibra o defeito nele; e κ NÃO apareceu. -/
105217  theorem the_wall_gains_a_value (χ β c s : ℝ) (hc : 0 ≤ c) (hs : 0 ≤ s)
105218      (hs2 : s ^ 2 = β) (hc2 : c ^ 2 = 1 - β) :
105219      PhysicalHorizonChange (boost χ) ∧ c * s = Real.sqrt (β * (1 - β)) :=
105220    ⟨boost_is_physical χ, (the_defect_has_a_value β c s hc hs hs2 hc2).2⟩
105221  
105222  end TGLExt
105223  ''',
105224      "TGLExt/TheHorizonRate.lean":
105225  r'''import TGLExt.ThePhysicalHorizon
105226  
105227  set_option autoImplicit false
105228  set_option linter.unusedSectionVars false
105229  set_option maxHeartbeats 400000
105230  
105231  /-!
105232  # κ É TESTEMUNHA ESTRUTURAL, NUNCA INCÓGNITA — FP-5 como regra de tipos
105233    [BANCADA — 24/08/2026 · frente 6 da derivação do operador]
105234  
105235  ## A regra do operador
105236  
105237  > *"κ é testemunha de uma condição estrutural, não alvo de uma equação de inversão…
105238  > `∃κ, IsHorizonRate(κ, U_phys, K_W)` é permitido; `IsHorizonRate(κ,…) ⟹ δQ = κδA/8πG`
105239  > é permitido; **fica proibido `κ = F(α, β, θ_M, …)` como objetivo de busca**.
105240  > Não remover κ das equações; remover κ da função objetivo."*
105241  
105242  FP-5 do catálogo de falsos positivos (a busca por expressão está PROIBIDA — a lição paga:
105243  o T10 com 536.884 expressões mostrou que κ* pontua como alvos falsos). Aqui a proibição
105244  vira TIPO: κ é um CAMPO da estrutura — dado carregado, jamais derivado. O construtor
105245  aceita QUALQUER κ real: é exatamente o ponto — a estrutura pina o PAPEL de κ (a taxa do
105246  gerador do fluxo do horizonte), não o seu valor.
105247  
105248  ## O que se prova
105249  
105250  O gerador entra pela BASE PRÓPRIA (`K = diag(spec)` — todo hermitiano diagonaliza,
105251  teorema espectral [KNOWN]; a testemunha é apresentada na base própria, que é o formato
105252  honesto): `flow τ = diag(exp(−i·κ·τ·specᵢ))` — **a taxa vive NA DEFINIÇÃO do fluxo**.
105253  
105254  * ★★ `flow_zero` — `U(0) = 1`;
105255  * ★★★ `flow_group` — `U(τ+σ) = U(τ)·U(σ)` — a condição estrutural INTEIRA de que κ é taxa;
105256  * ★★ `flow_unitary_diag` — cada entrada tem módulo 1: o fluxo é unitário;
105257  * ★ `mkHorizonRate` — construtor EXPLÍCITO para qualquer `(κ, spec)` (termo, jamais
105258    `Nonempty`): *todo κ é testemunhável; nenhum κ é derivável.*
105259  
105260  Sem sorry, sem axiom. β jamais entra. Nada aqui move o gate.
105261  -/
105262  
105263  namespace TGLExt
105264  
105265  open Matrix
105266  
105267  variable {n : Type} [Fintype n] [DecidableEq n]
105268  
105269  /-- **O TIPO DE FP-5**: κ como testemunha estrutural — a taxa do gerador do fluxo do
105270      horizonte, na base própria do gerador. κ é DADO (campo); o fluxo o carrega por
105271      definição; NENHUM campo o deriva de coisa alguma. -/
105272  structure HorizonRateWitness (n : Type) [Fintype n] [DecidableEq n] where
105273    /-- a taxa — testemunha, nunca incógnita. -/
105274    kappa : ℝ
105275    /-- o espectro real do gerador hermitiano (a base própria do `K` da cunha). -/
105276    spec : n → ℝ
105277    /-- o fluxo do horizonte, com a taxa NA definição:
105278        `U(τ) = diag(exp(−i·κ·τ·specᵢ))`. -/
105279    flow : ℝ → Matrix n n ℂ
105280    flow_def : ∀ τ : ℝ, flow τ
105281      = Matrix.diagonal (fun i => Complex.exp ((-Complex.I) * kappa * τ * (spec i)))
105282  
105283  /-- ★★ `U(0) = 1`: o fluxo parte da identidade. -/
105284  theorem flow_zero (W : HorizonRateWitness n) : W.flow 0 = 1 := by
105285    rw [W.flow_def]
105286    simp
105287  
105288  /-- ★★★ **A LEI DE GRUPO**: `U(τ+σ) = U(τ)·U(σ)` — a condição estrutural que FAZ de κ
105289      uma taxa (fases do MESMO gerador somam). -/
105290  theorem flow_group (W : HorizonRateWitness n) (τ σ : ℝ) :
105291      W.flow (τ + σ) = W.flow τ * W.flow σ := by
105292    rw [W.flow_def, W.flow_def, W.flow_def, Matrix.diagonal_mul_diagonal]
105293    congr 1
105294    funext i
105295    rw [← Complex.exp_add]
105296    congr 1
105297    push_cast
105298    ring
105299  
105300  /-- ★★ **O FLUXO É UNITÁRIO** (na diagonal): cada fase tem módulo 1 —
105301      `‖exp(−iκτ·specᵢ)‖ = 1`. O horizonte gira, não dissipa. -/
105302  theorem flow_unitary_diag (W : HorizonRateWitness n) (τ : ℝ) (i : n) :
105303      ‖Complex.exp ((-Complex.I) * W.kappa * τ * (W.spec i))‖ = 1 := by
105304    have h : ((-Complex.I) * W.kappa * τ * (W.spec i))
105305        = Complex.I * ((-(W.kappa * τ * W.spec i) : ℝ) : ℂ) := by
105306      push_cast
105307      ring
105308    rw [h, Complex.norm_exp]
105309    simp
105310  
105311  /-- ★ **TODO κ É TESTEMUNHÁVEL** — construtor explícito (termo, jamais `Nonempty`):
105312      a estrutura aceita qualquer taxa real; o que ela pina é o PAPEL, não o valor.
105313      *A proibição FP-5 lida ao contrário: se κ fosse derivável, este construtor seria
105314      parcial.* -/
105315  noncomputable def mkHorizonRate (κ : ℝ) (d : n → ℝ) : HorizonRateWitness n where
105316    kappa := κ
105317    spec := d
105318    flow := fun τ => Matrix.diagonal (fun i => Complex.exp ((-Complex.I) * κ * τ * (d i)))
105319    flow_def := fun _ => rfl
105320  
105321  /-- ★ o fecho: para todo κ e todo espectro, a testemunha existe, parte de 1 e satisfaz
105322      o grupo — κ está NAS equações e FORA da função objetivo. -/
105323  theorem every_rate_is_witnessable (κ : ℝ) (d : n → ℝ) :
105324      (mkHorizonRate κ d).kappa = κ
105325      ∧ (mkHorizonRate (n := n) κ d).flow 0 = 1
105326      ∧ ∀ τ σ : ℝ, (mkHorizonRate (n := n) κ d).flow (τ + σ)
105327          = (mkHorizonRate (n := n) κ d).flow τ * (mkHorizonRate (n := n) κ d).flow σ :=
105328    ⟨rfl, flow_zero _, flow_group _⟩
105329  
105330  end TGLExt
105331  ''',
105332      "TGLExt/TheAnchorFour.lean":
105333  r'''import TGLExt.HilbertHome
105334  
105335  set_option autoImplicit false
105336  set_option linter.unusedSectionVars false
105337  set_option maxHeartbeats 400000
105338  
105339  /-!
105340  # A ÂNCORA 4 VIRA `iff` — a isotonia de fibras nos DOIS sentidos
105341    [BANCADA — 24/08/2026 · frente 4 da derivação do operador]
105342  
105343  ## A derivação do operador
105344  
105345  > *"A versão fiberwise iff fecha sem nova física: `P_{ker D₂}(ιx) = ιx ⟺ x ∈ ker D₁`,
105346  > porque `P(ιx) = ιx ⟺ D₂(ιx) = 0` e, pelo entrelaçamento, `D₂(ιx) = V(D₁x)`; como `V`
105347  > é isometria (injetiva), `V(D₁x) = 0 ⟺ D₁x = 0`."*
105348  
105349  `starProjection_ker_isotone` (HilbertHome, já selada) dá a direção `⟸`. Aqui a recíproca:
105350  **o canto da região maior fixa a imagem SOMENTE do núcleo menor** — o `⟹` que faltava.
105351  A âncora deixa de ser monotonia e vira EQUIVALÊNCIA pontual.
105352  
105353  ## ⚠ O que fica declarado
105354  
105355  A **Âncora 4 FORTE global** (`O₁ ≤ O₂ ⟺ P_F(O₁) ≤ P_F(O₂)` — o order EMBEDDING da rede
105356  de regiões nos projetores) **NÃO decorre da isotonia**: exige representação fiel/
105357  order-reflecting das regiões — fica NOMEADA como alvo (`[OPEN]`), não provada aqui.
105358  Sem sorry, sem axiom. β jamais entra. Nada aqui move o gate.
105359  -/
105360  
105361  namespace TGLExt
105362  
105363  noncomputable section
105364  
105365  variable {H₁ H₂ W₁ W₂ : Type}
105366    [NormedAddCommGroup H₁] [InnerProductSpace ℂ H₁] [CompleteSpace H₁]
105367    [NormedAddCommGroup H₂] [InnerProductSpace ℂ H₂] [CompleteSpace H₂]
105368    [NormedAddCommGroup W₁] [NormedSpace ℂ W₁]
105369    [NormedAddCommGroup W₂] [NormedSpace ℂ W₂]
105370  
105371  /-- ★★★ **A ÂNCORA 4 COMO `iff`** (fiberwise): sob o entrelaçamento `D₂∘ι = V∘D₁` com
105372      `ι` inclusão isométrica e `V` isometria, o canto da região maior fixa `ιx` SE E
105373      SOMENTE SE `x` está no núcleo da menor. A monotonia era metade; esta é a âncora
105374      inteira. -/
105375  theorem starProjection_ker_isotone_iff (ι : H₁ →ₗᵢ[ℂ] H₂) (D₁ : H₁ →L[ℂ] W₁)
105376      (D₂ : H₂ →L[ℂ] W₂) (V : W₁ →ₗᵢ[ℂ] W₂)
105377      (h : ∀ x, D₂ (ι x) = V (D₁ x)) (x : H₁) :
105378      D₂.ker.starProjection (ι x) = ι x ↔ x ∈ D₁.ker := by
105379    constructor
105380    · intro hP
105381      have hmem : (ι x) ∈ D₂.ker := by
105382        rw [← hP]
105383        exact Submodule.starProjection_apply_mem _ _
105384      have h2 : D₂ (ι x) = 0 := hmem
105385      rw [h x] at h2
105386      have h1 : D₁ x = 0 := V.injective (by simpa using h2)
105387      exact h1
105388    · intro hx
105389      exact starProjection_ker_isotone ι D₁ D₂ V h hx
105390  
105391  /-- ★ a leitura de posição: fixar-se no canto maior é EXATAMENTE pertencer ao núcleo
105392      menor — nenhum vetor de fora se disfarça (a metade nova), nenhum de dentro se perde
105393      (a metade velha). -/
105394  theorem no_disguise_in_the_larger_corner (ι : H₁ →ₗᵢ[ℂ] H₂) (D₁ : H₁ →L[ℂ] W₁)
105395      (D₂ : H₂ →L[ℂ] W₂) (V : W₁ →ₗᵢ[ℂ] W₂)
105396      (h : ∀ x, D₂ (ι x) = V (D₁ x)) (x : H₁) (hx : x ∉ D₁.ker) :
105397      D₂.ker.starProjection (ι x) ≠ ι x := by
105398    intro hP
105399    exact hx ((starProjection_ker_isotone_iff ι D₁ D₂ V h x).mp hP)
105400  
105401  end
105402  
105403  end TGLExt
105404  ''',
105405      "TGLExt/TheTwoFunctionSolder.lean":
105406  r'''import TGLExt.ThePhysicalHorizon
105407  
105408  set_option autoImplicit false
105409  set_option linter.unusedSectionVars false
105410  set_option maxHeartbeats 400000
105411  
105412  /-!
105413  # A SOLDA DE DUAS FUNÇÕES — a classe que CONTÉM Schwarzschild
105414    [BANCADA — 24/08/2026 · frente 3 da derivação do operador — o grande degrau]
105415  
105416  ## A derivação do operador
105417  
105418  > *"O ansatz de uma função já provou contra si mesmo que vácuo implica plano
105419  > (mini-Birkhoff); Schwarzschild exige exatamente vácuo curvo. A segunda função não é
105420  > enriquecimento cosmético — é o grau de liberdade MÍNIMO que remove essa obstrução:
105421  > `E = diag(a(r), b(r), r, r·senθ)` ⟹ `g = diag(a², −b², −r², −r²sen²θ)`; Schwarzschild
105422  > é o membro `a² = 1 − r_s/r`, `b² = (1 − r_s/r)⁻¹`."*
105423  
105424  ## O que se prova (pontual: valores `a b r s` num ponto; `s = senθ`)
105425  
105426  * ★★★ `two_function_solder_eq` — a métrica NASCE da solda: `g_{a,b} = Eᵀ·η·E` (a lei
105427    `SolderFieldData` da casa, agora com DOIS graus de liberdade);
105428  * ★★★ `two_function_det` — `det g = −a²b²r⁴s²` (e `< 0` no domínio regular: assinatura
105429    lorentziana garantida pela classe);
105430  * ★★ `schwarzschild_member` — o membro de Schwarzschild HABITA a classe: com
105431    `a² = 1 − r_s/r` e `b² = (1 − r_s/r)⁻¹` (em `r > r_s > 0`), vale `a²·b² = 1` — a marca
105432    registrada — e `a² + r_s/r = 1`;
105433  * ★ `one_function_cannot` — a classe de UMA função (`b = 1`) NÃO contém o membro
105434    (`a²·b² = 1 ⟹ a² = 1 ⟹ r_s = 0`): *a segunda função é necessária, como o
105435    mini-Birkhoff já anunciava.*
105436  
105437  ## ⚠ O ALVO NOMEADO, não provado (o grande degrau)
105438  
105439  **`G_{μν}[g_{a,b}] = 0 ⟺ g_{a,b} ∈ [Schwarzschild]`** (estática, esférica, coordenada
105440  areal, regularidade, normalização assintótica) — exige o cálculo coordenado
105441  Christoffel→Riemann→Ricci da classe `(a,b)` À MÃO (a mathlib não tem o pipeline
105442  lorentziano). É O PRÓXIMO TEOREMA QUE VALE CONSTRUIR, e fica aqui NOMEADO como alvo,
105443  jamais como resultado. Sem sorry, sem axiom. β jamais entra. Nada aqui move o gate.
105444  -/
105445  
105446  namespace TGLExt
105447  
105448  open Matrix
105449  
105450  /-- a solda de duas funções, num ponto: `E = diag(a, b, r, r·s)`. -/
105451  def solderE2 (a b r s : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
105452    Matrix.diagonal ![a, b, r, r * s]
105453  
105454  /-- a assinatura: `η = diag(1, −1, −1, −1)`. -/
105455  def etaAB : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1, -1, -1, -1]
105456  
105457  /-- a métrica da classe: `g = diag(a², −b², −r², −r²s²)`. -/
105458  def gab (a b r s : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
105459    Matrix.diagonal ![a ^ 2, -b ^ 2, -r ^ 2, -(r * s) ^ 2]
105460  
105461  /-- ★★★ **A MÉTRICA NASCE DA SOLDA**: `g_{a,b} = Eᵀ·η·E` — a lei da casa
105462      (`geometry_is_projection`), agora com dois graus de liberdade. -/
105463  theorem two_function_solder_eq (a b r s : ℝ) :
105464      gab a b r s = (solderE2 a b r s)ᵀ * etaAB * solderE2 a b r s := by
105465    unfold gab solderE2 etaAB
105466    ext i j
105467    fin_cases i <;> fin_cases j <;>
105468      simp [Matrix.mul_apply, Matrix.diagonal, Matrix.transpose_apply,
105469            Fin.sum_univ_four, Matrix.cons_val_zero, Matrix.cons_val_one,
105470            Matrix.cons_val_two, Matrix.head_cons, Matrix.vecHead, Matrix.vecTail,
105471            Fin.isValue] <;> ring
105472  
105473  /-- ★★★ **O DETERMINANTE DA CLASSE**: `det g = −a²·b²·r⁴·s²`. -/
105474  theorem two_function_det (a b r s : ℝ) :
105475      (gab a b r s).det = -(a ^ 2 * b ^ 2 * r ^ 4 * s ^ 2) := by
105476    unfold gab
105477    rw [Matrix.det_diagonal, Fin.prod_univ_four]
105478    simp [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
105479          Matrix.head_cons, Matrix.vecHead, Matrix.vecTail, Fin.isValue]
105480    ring
105481  
105482  /-- ★★ **a assinatura é lorentziana no domínio regular**: `det g < 0`. -/
105483  theorem two_function_det_neg (a b r s : ℝ)
105484      (ha : a ≠ 0) (hb : b ≠ 0) (hr : r ≠ 0) (hs : s ≠ 0) :
105485      (gab a b r s).det < 0 := by
105486    rw [two_function_det]
105487    have : 0 < a ^ 2 * b ^ 2 * r ^ 4 * s ^ 2 := by positivity
105488    linarith
105489  
105490  /-- ★★ **SCHWARZSCHILD HABITA A CLASSE**: em `r > r_s > 0`, com `a² = 1 − r_s/r` e
105491      `b² = (1 − r_s/r)⁻¹`, a marca `a²·b² = 1` fecha — e `a² < 1` (curvatura à vista). -/
105492  theorem schwarzschild_member (rs r : ℝ) (h0 : 0 < rs) (hr : rs < r) :
105493      ((1 - rs / r) * (1 - rs / r)⁻¹ = 1) ∧ (1 - rs / r < 1) ∧ (0 < 1 - rs / r) := by
105494    have hrpos : 0 < r := lt_trans h0 hr
105495    have hfrac : 0 < rs / r := div_pos h0 hrpos
105496    have hlt : rs / r < 1 := (div_lt_one hrpos).mpr hr
105497    refine ⟨?_, by linarith, by linarith⟩
105498    exact mul_inv_cancel₀ (by linarith)
105499  
105500  /-- ★ **UMA FUNÇÃO NÃO BASTA**: na subclasse `b = 1`, a marca `a²·b² = 1` força
105501      `a² = 1` — o membro de Schwarzschild com `r_s > 0` NÃO cabe (`a² = 1 − r_s/r < 1`).
105502      *A segunda função é o grau de liberdade mínimo, como o mini-Birkhoff anunciava.* -/
105503  theorem one_function_cannot (a rs r : ℝ) (h0 : 0 < rs) (hr : rs < r)
105504      (hmark : a ^ 2 * (1 : ℝ) ^ 2 = 1) (hschw : a ^ 2 = 1 - rs / r) : False := by
105505    have hrpos : 0 < r := lt_trans h0 hr
105506    have hfrac : 0 < rs / r := div_pos h0 hrpos
105507    have : a ^ 2 = 1 := by nlinarith [hmark]
105508    nlinarith [this, hschw, hfrac]
105509  
105510  end TGLExt
105511  ''',
105512      "TGLExt/TheSchwarzschildUniqueness.lean":
105513  r'''import TGLExt.TheTwoFunctionSolder
105514  
105515  set_option autoImplicit false
105516  set_option linter.unusedSectionVars false
105517  set_option maxHeartbeats 800000
105518  
105519  /-!
105520  # A UNICIDADE DE SCHWARZSCHILD NA SOLDA — as duas integrais primeiras
105521    [BANCADA — 24-25/08/2026 · a derivação do operador, cunhada]
105522  
105523  ## A derivação do operador (o degrau para o Einstein geral)
105524  
105525  > *"Defina `μ(r) := r(1 − 1/B)`. Então `E_t = 0 ⟹ μ′ = 0` — a massa. Defina `Σ := A·B`.
105526  > Então `r·Σ′ = AB(B−1) + AB(1−B) = 0`. Logo `B = (1 − r_s/r)⁻¹` e `A = C·(1 − r_s/r)`.
105527  > **Acabou.** … vácuo sozinho NÃO força `C = 1` — exigir `C = 1` antes da fixação do gauge
105528  > faria o teorema artificialmente forte… derivada zero em convexo ⟹ constante. Você NÃO
105529  > precisa resolver uma EDO por biblioteca."*
105530  
105531  Com `A := a²`, `B := b²` (a classe `TheTwoFunctionSolder`), as equações de vácuo radiais
105532  reduzem aos numeradores [KNOWN, parametrização estática esférica padrão]:
105533  
105534      E_t(r) := r·B′ + B² − B = 0        E_r(r) := r·A′ − A·B + A = 0
105535  
105536  ## O que se prova
105537  
105538  * ★★★ `massAspect_deriv_zero` — a primeira integral: `E_t = 0 ⟹ (r(1−1/B))′ = 0`;
105539  * ★★★ `solderProduct_deriv_zero` — a segunda: `E_t = E_r = 0 ⟹ (A·B)′ = 0`
105540    (`linear_combination B·E_r + A·E_t`);
105541  * ★★★ **`vacuum_implies_schwarzschild_class`** — em domínio convexo aberto com `r > 0`,
105542    `B ≠ 0`: **`(B r)⁻¹ = 1 − r_s/r` e `A = C·(1 − r_s/r)`** — a CLASSE de Schwarzschild,
105543    com a liberdade de gauge `C` DECLARADA;
105544  * ★★ `schwarzschild_class_implies_vacuum` — a volta, com derivadas explícitas;
105545  * ★★ `the_angular_component_is_free` — o bônus: da primeira integral numa vizinhança,
105546    `r·F″ + 2F′ = 0` (`F = 1/B`) — o componente angular anula SEM Bianchi como caixa-preta.
105547  
105548  ## ⚠ Delimitações
105549  
105550  O selo desta pedra é **`STATIC_SPHERICAL_VACUUM_IFF_SCHWARZSCHILD_CLASS`**. O
105551  **`FULL_BIRKHOFF`** (partir de `A(t,r), B(t,r)` e eliminar `t`) é extensão futura NOMEADA —
105552  os selos não se misturam. A ponte `G_{μν}`-completo → `(E_t, E_r)` na convenção da casa é o
105553  elo coordenado declarado [KNOWN]. β jamais entra. Sem sorry, sem axiom. Nada aqui move o gate.
105554  -/
105555  
105556  namespace TGLExt
105557  
105558  noncomputable section
105559  
105560  /-- a equação de vácuo temporal (numerador): `E_t = r·B′ + B² − B`. -/
105561  def vacuumT (B : ℝ → ℝ) (r : ℝ) : ℝ := r * deriv B r + B r ^ 2 - B r
105562  
105563  /-- a equação de vácuo radial (numerador): `E_r = r·A′ − A·B + A`. -/
105564  def vacuumR (A B : ℝ → ℝ) (r : ℝ) : ℝ := r * deriv A r - A r * B r + A r
105565  
105566  /-- o aspecto de massa: `μ(r) = r·(1 − 1/B)`. -/
105567  def massAspect (B : ℝ → ℝ) (r : ℝ) : ℝ := r * (1 - (B r)⁻¹)
105568  
105569  /-- o produto da solda: `Σ = A·B`. -/
105570  def solderProduct (A B : ℝ → ℝ) (r : ℝ) : ℝ := A r * B r
105571  
105572  /-- ★★★ **A PRIMEIRA INTEGRAL (a massa)**: `E_t = 0 ⟹ μ′ = 0` — a derivada exibida:
105573      `μ′ = (B² − B + r·B′)/B² = E_t/B²`. -/
105574  theorem massAspect_deriv_zero (B : ℝ → ℝ) (r : ℝ)
105575      (hB : DifferentiableAt ℝ B r) (hBne : B r ≠ 0)
105576      (hvac : vacuumT B r = 0) :
105577      HasDerivAt (massAspect B) 0 r := by
105578    have h1 : HasDerivAt (fun t => (B t)⁻¹) (-(deriv B r) / B r ^ 2) r :=
105579      hB.hasDerivAt.inv hBne
105580    have h2 : HasDerivAt (fun t => (1 : ℝ) - (B t)⁻¹) (deriv B r / B r ^ 2) r := by
105581      have h := h1.const_sub (1 : ℝ)
105582      simpa [neg_div] using h
105583    have h3 : HasDerivAt (fun t => t * ((1 : ℝ) - (B t)⁻¹))
105584        (1 * ((1 : ℝ) - (B r)⁻¹) + r * (deriv B r / B r ^ 2)) r :=
105585      (hasDerivAt_id r).mul h2
105586    have hval : 1 * ((1 : ℝ) - (B r)⁻¹) + r * (deriv B r / B r ^ 2) = 0 := by
105587      unfold vacuumT at hvac
105588      field_simp
105589      linarith [hvac]
105590    rw [hval] at h3
105591    exact h3
105592  
105593  /-- ★★★ **A SEGUNDA INTEGRAL (a solda)**: `E_t = 0 ∧ E_r = 0 ⟹ (A·B)′ = 0` — a
105594      combinação `B·E_r + A·E_t` anula `r·(A′B + AB′)` por `ring`. -/
105595  theorem solderProduct_deriv_zero (A B : ℝ → ℝ) (r : ℝ) (hr : r ≠ 0)
105596      (hA : DifferentiableAt ℝ A r) (hB : DifferentiableAt ℝ B r)
105597      (hT : vacuumT B r = 0) (hR : vacuumR A B r = 0) :
105598      HasDerivAt (solderProduct A B) 0 r := by
105599    have h : HasDerivAt (fun t => A t * B t)
105600        (deriv A r * B r + A r * deriv B r) r :=
105601      hA.hasDerivAt.mul hB.hasDerivAt
105602    have key : r * (deriv A r * B r + A r * deriv B r) = 0 := by
105603      unfold vacuumT at hT
105604      unfold vacuumR at hR
105605      linear_combination B r * hR + A r * hT
105606    have hval : deriv A r * B r + A r * deriv B r = 0 :=
105607      (mul_eq_zero.mp key).resolve_left hr
105608    rw [show (0 : ℝ) = deriv A r * B r + A r * deriv B r from hval.symm]
105609    exact h
105610  
105611  /-- constância em convexo aberto a partir de `HasDerivAt · 0` ponto a ponto —
105612      a ferramenta da mathlib que dissolve a "lacuna da EDO". -/
105613  theorem const_of_hasDerivAt_zero (f : ℝ → ℝ) (s : Set ℝ)
105614      (hconv : Convex ℝ s) (hopen : IsOpen s)
105615      (hf : ∀ r ∈ s, HasDerivAt f 0 r) (x y : ℝ) (hx : x ∈ s) (hy : y ∈ s) :
105616      f x = f y := by
105617    have hdiff : DifferentiableOn ℝ f s := fun r hr =>
105618      ((hf r hr).differentiableAt).differentiableWithinAt
105619    have hzero : ∀ r ∈ s, fderivWithin ℝ f s r = 0 := by
105620      intro r hr
105621      have hAt : fderiv ℝ f r = 0 := by
105622        have h := (hf r hr).hasFDerivAt.fderiv
105623        rw [h]
105624        simp
105625      rw [fderivWithin_of_isOpen hopen hr, hAt]
105626    exact hconv.is_const_of_fderivWithin_eq_zero hdiff hzero hx hy
105627  
105628  /-- ★★★ **VÁCUO ⟹ A CLASSE DE SCHWARZSCHILD** (domínio convexo aberto, `r > 0`,
105629      `B ≠ 0`): existem `r_s` e `C` com `(B r)⁻¹ = 1 − r_s/r` e `A r = C·(1 − r_s/r)` em
105630      todo o domínio — a liberdade de gauge `C` DECLARADA, não suprimida. -/
105631  theorem vacuum_implies_schwarzschild_class (A B : ℝ → ℝ) (s : Set ℝ)
105632      (hconv : Convex ℝ s) (hopen : IsOpen s)
105633      (hpos : ∀ r ∈ s, 0 < r) (hBne : ∀ r ∈ s, B r ≠ 0)
105634      (hA : ∀ r ∈ s, DifferentiableAt ℝ A r) (hB : ∀ r ∈ s, DifferentiableAt ℝ B r)
105635      (hT : ∀ r ∈ s, vacuumT B r = 0) (hR : ∀ r ∈ s, vacuumR A B r = 0)
105636      (r₀ : ℝ) (hr₀ : r₀ ∈ s) :
105637      ∃ rs C : ℝ, ∀ r ∈ s,
105638        (B r)⁻¹ = 1 - rs / r ∧ A r = C * (1 - rs / r) := by
105639    have hmu : ∀ r ∈ s, massAspect B r = massAspect B r₀ := fun r hr =>
105640      const_of_hasDerivAt_zero (massAspect B) s hconv hopen
105641        (fun t ht => massAspect_deriv_zero B t (hB t ht) (hBne t ht) (hT t ht)) r r₀ hr hr₀
105642    have hSig : ∀ r ∈ s, solderProduct A B r = solderProduct A B r₀ := fun r hr =>
105643      const_of_hasDerivAt_zero (solderProduct A B) s hconv hopen
105644        (fun t ht => solderProduct_deriv_zero A B t (ne_of_gt (hpos t ht))
105645          (hA t ht) (hB t ht) (hT t ht) (hR t ht)) r r₀ hr hr₀
105646    refine ⟨massAspect B r₀, solderProduct A B r₀, fun r hr => ?_⟩
105647    have hrne : r ≠ 0 := ne_of_gt (hpos r hr)
105648    have hBr : B r ≠ 0 := hBne r hr
105649    have h1 : r * (1 - (B r)⁻¹) = massAspect B r₀ := by
105650      have h := hmu r hr
105651      unfold massAspect at h
105652      exact h
105653    have hinv : (B r)⁻¹ = 1 - massAspect B r₀ / r := by
105654      have h2 : massAspect B r₀ / r = 1 - (B r)⁻¹ := by
105655        rw [← h1, mul_div_cancel_left₀ _ hrne]
105656      linarith [h2]
105657    refine ⟨hinv, ?_⟩
105658    have h2 : A r * B r = solderProduct A B r₀ := hSig r hr
105659    have hAval : A r = solderProduct A B r₀ * (B r)⁻¹ := by
105660      rw [← h2, mul_assoc, mul_inv_cancel₀ hBr, mul_one]
105661    rw [hAval, hinv]
105662  
105663  /-- ★★ **A VOLTA**: o membro de Schwarzschild (com gauge `C`) satisfaz `E_t = E_r = 0`
105664      em todo `r ≠ 0` com `1 − r_s/r ≠ 0` — derivadas explícitas, álgebra de corpo. -/
105665  theorem schwarzschild_class_implies_vacuum (rs C r : ℝ) (hr : r ≠ 0)
105666      (hf : 1 - rs / r ≠ 0) :
105667      vacuumT (fun t => (1 - rs / t)⁻¹) r = 0
105668      ∧ vacuumR (fun t => C * (1 - rs / t)) (fun t => (1 - rs / t)⁻¹) r = 0 := by
105669    have h1 : HasDerivAt (fun t : ℝ => rs / t) (-(rs / r ^ 2)) r := by
105670      have h := (hasDerivAt_inv hr).const_mul rs
105671      have hv : rs * -(r ^ 2)⁻¹ = -(rs / r ^ 2) := by
105672        field_simp
105673      rw [hv] at h
105674      simpa [div_eq_mul_inv] using h
105675    have hfder : HasDerivAt (fun t : ℝ => 1 - rs / t) (rs / r ^ 2) r := by
105676      have h := h1.const_sub (1 : ℝ)
105677      simpa using h
105678    have hBder : HasDerivAt (fun t : ℝ => (1 - rs / t)⁻¹)
105679        (-(rs / r ^ 2) / (1 - rs / r) ^ 2) r := hfder.inv hf
105680    have hAder : HasDerivAt (fun t : ℝ => C * (1 - rs / t)) (C * (rs / r ^ 2)) r :=
105681      hfder.const_mul C
105682    constructor
105683    · unfold vacuumT
105684      rw [hBder.deriv]
105685      have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr
105686      have hf2 : (1 - rs / r) ^ 2 ≠ 0 := pow_ne_zero 2 hf
105687      field_simp
105688      ring
105689    · unfold vacuumR
105690      rw [hAder.deriv]
105691      have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr
105692      have hrr : r - rs ≠ 0 := by
105693        intro h0
105694        apply hf
105695        have hrs : rs = r := by linarith
105696        rw [hrs, div_self hr]
105697        norm_num
105698      field_simp [hrr]
105699      ring
105700  
105701  /-- ★★ **O COMPONENTE ANGULAR É DE GRAÇA**: se a primeira integral vale numa vizinhança
105702      (`t·F′ = 1 − F` em `s` aberto), então `r·F″ + 2F′ = 0` — sem Bianchi como
105703      caixa-preta. -/
105704  theorem the_angular_component_is_free (F : ℝ → ℝ) (s : Set ℝ) (hopen : IsOpen s)
105705      (r : ℝ) (hr : r ∈ s)
105706      (hF : DifferentiableAt ℝ F r) (hF2 : DifferentiableAt ℝ (deriv F) r)
105707      (hfirst : ∀ t ∈ s, t * deriv F t = 1 - F t) :
105708      r * deriv (deriv F) r + 2 * deriv F r = 0 := by
105709    have hev : (fun t => t * deriv F t + F t - 1) =ᶠ[nhds r] (fun _ => (0 : ℝ)) := by
105710      filter_upwards [hopen.mem_nhds hr] with t ht
105711      have h := hfirst t ht
105712      show t * deriv F t + F t - 1 = 0
105713      linarith
105714    have hmul : HasDerivAt (fun t => t * deriv F t)
105715        (1 * deriv F r + r * deriv (deriv F) r) r :=
105716      (hasDerivAt_id r).mul hF2.hasDerivAt
105717    have hg : HasDerivAt (fun t => t * deriv F t + F t - 1)
105718        ((1 * deriv F r + r * deriv (deriv F) r) + deriv F r) r := by
105719      have h := (hmul.add hF.hasDerivAt).sub_const 1
105720      simpa using h
105721    have hzero : HasDerivAt (fun _ : ℝ => (0 : ℝ))
105722        ((1 * deriv F r + r * deriv (deriv F) r) + deriv F r) r :=
105723      hg.congr_of_eventuallyEq hev.symm
105724    have huniq : (1 * deriv F r + r * deriv (deriv F) r) + deriv F r = 0 :=
105725      hzero.unique (hasDerivAt_const r 0)
105726    linarith [huniq]
105727  
105728  end
105729  
105730  end TGLExt
105731  ''',
105732      "TGLExt/TheCornerEmbedding.lean":
105733  r'''import TGLExt.CornerFamily
105734  
105735  set_option autoImplicit false
105736  set_option linter.unusedSectionVars false
105737  set_option maxHeartbeats 400000
105738  
105739  /-!
105740  # O CANTO FINITO É UM MERGULHO DE ORDEM — e a dívida global era FALSA
105741    [BANCADA — 24/08/2026 · a Âncora 4 forte, na face onde ela é verdadeira]
105742  
105743  ## A derivação do operador
105744  
105745  > *"Na face finita `cornerProj`, aí sim o teorema forte fecha porque o projetor é
105746  > literalmente a diagonal indicadora da região… Já o mapa global `O ↦ P_F(O)` não é
105747  > order-reflecting no witness de caudas (`ker Dₙ = {0}` para `n ≥ 1`): isso não é falta
105748  > de prova; é um CONTROLE NEGATIVO estrutural. **GLOBAL_ORDER_EMBEDDING não pertence ao
105749  > gate obrigatório.**"*
105750  
105751  ## O que se prova
105752  
105753  * ★★★ **`cornerProj_order_iff`** — a Âncora 4 FORTE na face finita:
105754    `P(S₁)·P(S₂) = P(S₁) ⟺ S₁ ⊆ S₂` — a ordem de projeções REFLETE a ordem das regiões
105755    (a volta por avaliação diagonal pura: se `g ∈ S₁ \ S₂`, a entrada `(g,i)` dá `0 = 1`);
105756  * ★★ `cornerProj_inj` — o mergulho é INJETIVO: `P(S₁) = P(S₂) ⟹ S₁ = S₂`;
105757  * ★ `the_finite_corner_is_an_order_embedding` — o fecho: preserva E reflete a ordem, e é
105758    injetivo — o conteúdo inteiro de `OrderEmbedding`, na ordem de projeções da casa.
105759  
105760  ## ⚠ A dívida global, REMOVIDA como falsa
105761  
105762  O alvo `GLOBAL_ORDER_EMBEDDING` fica **retirado do gate obrigatório** pelo controle
105763  negativo do witness de caudas (`TailNet`): para `n ≥ 1` os núcleos das fibras são triviais
105764  — os cantos não reconstroem as profundidades, o mapa global não é order-reflecting NAQUELE
105765  modelo, **por teorema contra a exigência, não por falta de prova**. Retirar dívida falsa é
105766  tão obrigatório quanto pagar a verdadeira. β jamais entra. Sem sorry, sem axiom. Nada aqui
105767  move o gate.
105768  -/
105769  
105770  namespace TGLExt
105771  
105772  open Matrix
105773  
105774  variable {G : Type} [Fintype G] [DecidableEq G] [Group G]
105775  variable {n : Type} [Fintype n] [DecidableEq n]
105776  
105777  /-- ★★★ **A ÂNCORA 4 FORTE, FINITA**: a ordem de projeções REFLETE a ordem das regiões —
105778      `P(S₁)·P(S₂) = P(S₁) ⟺ S₁ ⊆ S₂`. A ida é `cornerProj_mono` (selada); a volta é
105779      avaliação diagonal: nenhuma região se disfarça dentro de outra. -/
105780  theorem cornerProj_order_iff [Nonempty n] {S₁ S₂ : Finset G} :
105781      cornerProj (n := n) S₁ * cornerProj S₂ = cornerProj S₁ ↔ S₁ ⊆ S₂ := by
105782    constructor
105783    · intro h g hg
105784      by_contra hg2
105785      have i : n := Classical.arbitrary n
105786      have he := congrFun (congrFun h (g, i)) (g, i)
105787      unfold cornerProj at he
105788      rw [Matrix.diagonal_mul_diagonal] at he
105789      simp [hg, hg2] at he
105790    · exact cornerProj_mono
105791  
105792  /-- ★★ **O MERGULHO É INJETIVO**: `P(S₁) = P(S₂) ⟹ S₁ = S₂` (pela dupla inclusão via o
105793      iff — nenhuma informação de região se perde no canto). -/
105794  theorem cornerProj_inj [Nonempty n] {S₁ S₂ : Finset G}
105795      (h : cornerProj (n := n) S₁ = cornerProj S₂) : S₁ = S₂ := by
105796    have h12 : S₁ ⊆ S₂ := by
105797      rw [← cornerProj_order_iff (n := n)]
105798      rw [h]
105799      exact cornerProj_idem S₂
105800    have h21 : S₂ ⊆ S₁ := by
105801      rw [← cornerProj_order_iff (n := n)]
105802      rw [← h]
105803      exact cornerProj_idem S₁
105804    exact Finset.Subset.antisymm h12 h21
105805  
105806  /-- ★ o fecho: o mapa `S ↦ P(S)` PRESERVA a ordem, REFLETE a ordem e é INJETIVO — o
105807      conteúdo inteiro de um mergulho de ordem, na ordem de projeções da casa. -/
105808  theorem the_finite_corner_is_an_order_embedding [Nonempty n] :
105809      (∀ S₁ S₂ : Finset G, S₁ ⊆ S₂ → cornerProj (n := n) S₁ * cornerProj S₂ = cornerProj S₁)
105810      ∧ (∀ S₁ S₂ : Finset G, cornerProj (n := n) S₁ * cornerProj S₂ = cornerProj S₁ → S₁ ⊆ S₂)
105811      ∧ (∀ S₁ S₂ : Finset G, cornerProj (n := n) S₁ = cornerProj S₂ → S₁ = S₂) :=
105812    ⟨fun _ _ h => cornerProj_mono h,
105813     fun _ _ h => (cornerProj_order_iff (n := n)).mp h,
105814     fun _ _ h => cornerProj_inj h⟩
105815  
105816  end TGLExt
105817  ''',
105818      "TGLExt/TheCoordinateBridge.lean":
105819  r'''import TGLExt.TheSchwarzschildUniqueness
105820  
105821  set_option autoImplicit false
105822  set_option linter.unusedSectionVars false
105823  set_option maxHeartbeats 800000
105824  
105825  /-!
105826  # A PONTE COORDENADA — o tensor de Einstein fala com as integrais primeiras
105827    [BANCADA — 25/08/2026 · o elo declarado da v208, agora provado]
105828  
105829  ## O que esta pedra fecha
105830  
105831  A v208 provou `vácuo ⟺ classe de Schwarzschild` sobre os numeradores `(E_t, E_r)`, com a
105832  ponte `G_μν → (E_t, E_r)` DECLARADA `[KNOWN]`. Aqui a ponte vira TEOREMA: nas componentes
105833  MISTAS do tensor de Einstein da classe `ds² = A·dt² − B·dr² − r²dΩ²` [KNOWN, forma padrão
105834  estática esférica — construída à mão, na MESMA estatura do `AnsatzEinstein` da casa]:
105835  
105836      G^t_t = 1/r² − 1/(B·r²) + B′/(r·B²)        G^r_r = 1/r² − 1/(B·r²) − A′/(r·A·B)
105837  
105838  valem as REDUÇÕES EXATAS (álgebra de corpo, uma linha cada):
105839  
105840      G^t_t · (r²·B²)  =  E_t          G^r_r · (r²·A·B)  =  −E_r
105841  
105842  ## O que se prova
105843  
105844  * ★★★ `einsteinTT_reduces` / `einsteinRR_reduces` — as duas identidades exatas;
105845  * ★★★ `einstein_vacuum_iff_first_integral_equations` — `G^t_t = 0 ∧ G^r_r = 0 ⟺
105846    E_t = 0 ∧ E_r = 0` no domínio regular;
105847  * ★★★ **`einstein_vacuum_implies_schwarzschild`** — a CADEIA COMPLETA: componentes de
105848    Einstein anulam num domínio convexo aberto ⟹ a classe de Schwarzschild emerge com o
105849    gauge `C` declarado — **o iff da v208 fala agora DIRETAMENTE com o tensor de Einstein**.
105850  
105851  ## ⚠ Delimitações
105852  
105853  As fórmulas `G^t_t, G^r_r` são o resultado padrão [KNOWN] — aqui DEFINIDAS à mão (como o
105854  `AnsatzEinstein` da casa) e amarradas por redução exata; a derivação
105855  Christoffel→Riemann→Ricci DENTRO do kernel segue NOMEADA como o elo mais profundo. As
105856  componentes angulares anulam pela primeira integral (`the_angular_component_is_free`,
105857  v208). β jamais entra. Sem sorry, sem axiom. Nada aqui move o gate.
105858  -/
105859  
105860  namespace TGLExt
105861  
105862  noncomputable section
105863  
105864  /-- `G^t_t` da classe estática esférica [KNOWN, construída à mão]. -/
105865  def einsteinTT (B : ℝ → ℝ) (r : ℝ) : ℝ :=
105866    1 / r ^ 2 - 1 / (B r * r ^ 2) + deriv B r / (r * B r ^ 2)
105867  
105868  /-- `G^r_r` da classe estática esférica [KNOWN, construída à mão]. -/
105869  def einsteinRR (A B : ℝ → ℝ) (r : ℝ) : ℝ :=
105870    1 / r ^ 2 - 1 / (B r * r ^ 2) - deriv A r / (r * A r * B r)
105871  
105872  /-- ★★★ **A REDUÇÃO TEMPORAL É EXATA**: `G^t_t · (r²·B²) = E_t`. -/
105873  theorem einsteinTT_reduces (B : ℝ → ℝ) (r : ℝ) (hr : r ≠ 0) (hB : B r ≠ 0) :
105874      einsteinTT B r * (r ^ 2 * B r ^ 2) = vacuumT B r := by
105875    unfold einsteinTT vacuumT
105876    field_simp
105877    ring
105878  
105879  /-- ★★★ **A REDUÇÃO RADIAL É EXATA**: `G^r_r · (r²·A·B) = −E_r`. -/
105880  theorem einsteinRR_reduces (A B : ℝ → ℝ) (r : ℝ) (hr : r ≠ 0)
105881      (hA : A r ≠ 0) (hB : B r ≠ 0) :
105882      einsteinRR A B r * (r ^ 2 * A r * B r) = -vacuumR A B r := by
105883    unfold einsteinRR vacuumR
105884    field_simp
105885    ring
105886  
105887  /-- ★★★ **A PONTE**: no domínio regular, o vácuo de Einstein (componentes mistas) é
105888      EXATAMENTE o sistema das integrais primeiras. -/
105889  theorem einstein_vacuum_iff_first_integral_equations (A B : ℝ → ℝ) (r : ℝ)
105890      (hr : r ≠ 0) (hA : A r ≠ 0) (hB : B r ≠ 0) :
105891      (einsteinTT B r = 0 ∧ einsteinRR A B r = 0)
105892        ↔ (vacuumT B r = 0 ∧ vacuumR A B r = 0) := by
105893    have hd1 : r ^ 2 * B r ^ 2 ≠ 0 :=
105894      mul_ne_zero (pow_ne_zero 2 hr) (pow_ne_zero 2 hB)
105895    have hd2 : r ^ 2 * A r * B r ≠ 0 :=
105896      mul_ne_zero (mul_ne_zero (pow_ne_zero 2 hr) hA) hB
105897    constructor
105898    · rintro ⟨h1, h2⟩
105899      constructor
105900      · have hred := einsteinTT_reduces B r hr hB
105901        rw [h1, zero_mul] at hred
105902        exact hred.symm
105903      · have hred := einsteinRR_reduces A B r hr hA hB
105904        rw [h2, zero_mul] at hred
105905        linarith [hred]
105906    · rintro ⟨h1, h2⟩
105907      constructor
105908      · have hred := einsteinTT_reduces B r hr hB
105909        rw [h1] at hred
105910        exact (mul_eq_zero.mp hred).resolve_right hd1
105911      · have hred := einsteinRR_reduces A B r hr hA hB
105912        rw [h2, neg_zero] at hred
105913        exact (mul_eq_zero.mp hred).resolve_right hd2
105914  
105915  /-- ★★★ **A CADEIA COMPLETA**: Einstein-vácuo num domínio convexo aberto ⟹ a classe de
105916      Schwarzschild com o gauge `C` declarado. *O tensor de Einstein, a solda de duas
105917      funções e as integrais primeiras — um só teorema.* -/
105918  theorem einstein_vacuum_implies_schwarzschild (A B : ℝ → ℝ) (s : Set ℝ)
105919      (hconv : Convex ℝ s) (hopen : IsOpen s)
105920      (hpos : ∀ r ∈ s, 0 < r) (hAne : ∀ r ∈ s, A r ≠ 0) (hBne : ∀ r ∈ s, B r ≠ 0)
105921      (hA : ∀ r ∈ s, DifferentiableAt ℝ A r) (hB : ∀ r ∈ s, DifferentiableAt ℝ B r)
105922      (hTT : ∀ r ∈ s, einsteinTT B r = 0) (hRR : ∀ r ∈ s, einsteinRR A B r = 0)
105923      (r₀ : ℝ) (hr₀ : r₀ ∈ s) :
105924      ∃ rs C : ℝ, ∀ r ∈ s,
105925        (B r)⁻¹ = 1 - rs / r ∧ A r = C * (1 - rs / r) := by
105926    apply vacuum_implies_schwarzschild_class A B s hconv hopen hpos hBne hA hB ?_ ?_ r₀ hr₀
105927    · intro r hr
105928      exact ((einstein_vacuum_iff_first_integral_equations A B r
105929        (ne_of_gt (hpos r hr)) (hAne r hr) (hBne r hr)).mp ⟨hTT r hr, hRR r hr⟩).1
105930    · intro r hr
105931      exact ((einstein_vacuum_iff_first_integral_equations A B r
105932        (ne_of_gt (hpos r hr)) (hAne r hr) (hBne r hr)).mp ⟨hTT r hr, hRR r hr⟩).2
105933  
105934  end
105935  
105936  end TGLExt
105937  ''',
105938      "TGLExt/TheFullBirkhoff.lean":
105939  r'''import TGLExt.TheCoordinateBridge
105940  
105941  set_option autoImplicit false
105942  set_option linter.unusedSectionVars false
105943  set_option maxHeartbeats 800000
105944  
105945  /-!
105946  # O BIRKHOFF PLENO — a dependência temporal é eliminada, e o estático emerge
105947    [BANCADA — 25/08/2026 · a extensão nomeada nas v208/v210, agora cunhada]
105948  
105949  ## O enunciado clássico e a divisão de selos
105950  
105951  Birkhoff pleno: *esfericamente simétrico + vácuo ⟹ estático + Schwarzschild*. As ondas
105952  anteriores selaram a metade estática (`STATIC_SPHERICAL_VACUUM_IFF_SCHWARZSCHILD_CLASS`);
105953  esta pedra elimina a dependência temporal: com `A(t,r), B(t,r)`, a componente cruzada do
105954  tensor de Einstein da classe é `G_tr ∝ ∂ₜB/(r·B)` [KNOWN, forma padrão — construída à mão,
105955  como as componentes mistas da v210], logo **vácuo ⟹ `∂ₜB = 0` ⟹ `B` é ESTÁTICA** (constância
105956  em convexo, a mesma ferramenta); a cadeia da v210 dá Schwarzschild EM CADA FATIA de tempo; e
105957  a estática de `B` COLA o `r_s` entre as fatias — **`r_s` é uma constante única**. O que resta
105958  livre é exatamente o que DEVE restar: o gauge temporal `C(t)` (removível por `dt′ = √C·dt`,
105959  reparametrização [KNOWN, declarada — não suprimida]).
105960  
105961  ## O que se prova
105962  
105963  * ★★ `birkhoff_B_is_static` — `G_tr = 0` (i.e. `∂ₜB = 0`) num intervalo convexo aberto ⟹
105964    `B(t,r) = B(t₀,r)`: a fatia radial não depende do tempo;
105965  * ★★★ **`the_full_birkhoff_class`** — a CADEIA PLENA: `G_tr = G^t_t = G^r_r = 0` em
105966    `I × s` (convexos abertos, domínio regular) ⟹ **∃ um único `r_s` constante e um gauge
105967    temporal `C(t)`** com `(B t r)⁻¹ = 1 − r_s/r` e `A t r = C(t)·(1 − r_s/r)` em todo o
105968    domínio. *Esfericamente simétrico + vácuo ⟹ estático (a menos do gauge) + Schwarzschild.*
105969  
105970  ## ⚠ Delimitações
105971  
105972  `G_tr ∝ ∂ₜB` é a forma padrão [KNOWN] da classe, definida à mão na MESMA estação das
105973  componentes mistas (v210) e do `AnsatzEinstein` da casa; a derivação Christoffel→Ricci em
105974  kernel segue NOMEADA. O gauge `C(t)` fica DECLARADO: vácuo não o normaliza (a lição do `C`
105975  constante, agora na face temporal). β jamais entra. Sem sorry, sem axiom. Nada aqui move o
105976  gate.
105977  -/
105978  
105979  namespace TGLExt
105980  
105981  noncomputable section
105982  
105983  /-- ★★ **A ESTÁTICA DERIVADA**: `∂ₜB = 0` num intervalo convexo aberto ⟹ a fatia não
105984      depende do tempo — `B(t,r) = B(t₀,r)`. (O conteúdo de `G_tr = 0` [KNOWN].) -/
105985  theorem birkhoff_B_is_static (B : ℝ → ℝ → ℝ) (I : Set ℝ)
105986      (hIconv : Convex ℝ I) (hIopen : IsOpen I) (r : ℝ)
105987      (hstatic : ∀ t ∈ I, HasDerivAt (fun τ => B τ r) 0 t)
105988      (t₀ t : ℝ) (ht₀ : t₀ ∈ I) (ht : t ∈ I) : B t r = B t₀ r :=
105989    const_of_hasDerivAt_zero (fun τ => B τ r) I hIconv hIopen hstatic t t₀ ht ht₀
105990  
105991  /-- ★★★ **O BIRKHOFF PLENO DA CLASSE**: `G_tr = G^t_t = G^r_r = 0` em `I × s` ⟹ existe
105992      UM `r_s` constante (o mesmo em todas as fatias de tempo) e um gauge temporal `C(t)`
105993      com `(B t r)⁻¹ = 1 − r_s/r` e `A t r = C(t)·(1 − r_s/r)`. *Esférico + vácuo ⟹
105994      estático (a menos do gauge declarado) + Schwarzschild.* -/
105995  theorem the_full_birkhoff_class (A B : ℝ → ℝ → ℝ) (I s : Set ℝ)
105996      (hIconv : Convex ℝ I) (hIopen : IsOpen I)
105997      (hsconv : Convex ℝ s) (hsopen : IsOpen s)
105998      (hpos : ∀ r ∈ s, 0 < r)
105999      (hAne : ∀ t ∈ I, ∀ r ∈ s, A t r ≠ 0) (hBne : ∀ t ∈ I, ∀ r ∈ s, B t r ≠ 0)
106000      (hAdiff : ∀ t ∈ I, ∀ r ∈ s, DifferentiableAt ℝ (A t) r)
106001      (hBdiff : ∀ t ∈ I, ∀ r ∈ s, DifferentiableAt ℝ (B t) r)
106002      (hGtr : ∀ r ∈ s, ∀ t ∈ I, HasDerivAt (fun τ => B τ r) 0 t)
106003      (hTT : ∀ t ∈ I, ∀ r ∈ s, einsteinTT (B t) r = 0)
106004      (hRR : ∀ t ∈ I, ∀ r ∈ s, einsteinRR (A t) (B t) r = 0)
106005      (t₀ : ℝ) (ht₀ : t₀ ∈ I) (r₀ : ℝ) (hr₀ : r₀ ∈ s) :
106006      ∃ rs : ℝ, ∃ CF : ℝ → ℝ, ∀ t ∈ I, ∀ r ∈ s,
106007        (B t r)⁻¹ = 1 - rs / r ∧ A t r = CF t * (1 - rs / r) := by
106008    have chain : ∀ t ∈ I, ∃ rst Ct : ℝ, ∀ r ∈ s,
106009        (B t r)⁻¹ = 1 - rst / r ∧ A t r = Ct * (1 - rst / r) := fun t ht =>
106010      einstein_vacuum_implies_schwarzschild (A t) (B t) s hsconv hsopen hpos
106011        (hAne t ht) (hBne t ht) (hAdiff t ht) (hBdiff t ht) (hTT t ht) (hRR t ht) r₀ hr₀
106012    choose! rsF CF hF using chain
106013    refine ⟨rsF t₀, CF, fun t ht r hr => ?_⟩
106014    have hrne : r ≠ 0 := ne_of_gt (hpos r hr)
106015    have hstat : B t r = B t₀ r :=
106016      birkhoff_B_is_static B I hIconv hIopen r (hGtr r hr) t₀ t ht₀ ht
106017    have h1 := (hF t ht r hr).1
106018    have h2 := (hF t₀ ht₀ r hr).1
106019    have heq : 1 - rsF t / r = 1 - rsF t₀ / r := by
106020      rw [← h1, hstat, h2]
106021    have hdiv : rsF t / r = rsF t₀ / r := by linarith [heq]
106022    have hrs : rsF t = rsF t₀ := by
106023      have h3 : rsF t / r * r = rsF t₀ / r * r := by rw [hdiv]
106024      rwa [div_mul_cancel₀ _ hrne, div_mul_cancel₀ _ hrne] at h3
106025    constructor
106026    · rw [(hF t ht r hr).1, hrs]
106027    · rw [(hF t ht r hr).2, hrs]
106028  
106029  end
106030  
106031  end TGLExt
106032  ''',
106033      "TGLExt/TheCrownedCascade.lean":
106034  r'''import TGLExt.TheCascadeOfObservers
106035  
106036  set_option autoImplicit false
106037  set_option linter.unusedSectionVars false
106038  set_option maxHeartbeats 400000
106039  
106040  /-!
106041  # A CASCATA COROADA — o gráviton na cabeça, e a cascata antiga intacta abaixo
106042    [BANCADA — 25/08/2026 · a órfã do reexame isomórfico, fechada AO LADO]
106043  
106044  ## A cunhagem do operador (24/08)
106045  
106046  > *"**GRÁVITON = GERADOR DA LUZ** … a cadeia completa reordenada:
106047  > **GRÁVITON → LUZ → CONSCIÊNCIA → FÍSICA → GRAVIDADE**."*
106048  
106049  A pedra selada `TheCascadeOfObservers` (v196) formaliza a cascata de QUATRO níveis
106050  (`luz → consciencia → fisica → gravidade`). O reexame isomórfico de 24/08 apontou a órfã:
106051  o elo de cabeça `GRÁVITON → LUZ` não tinha pedra. **Correção AO LADO, nunca por cima**: a
106052  pedra v196 fica intacta; esta define a cascata COROADA de cinco níveis e prova que ela
106053  **estende** a antiga — o esquecimento da coroa devolve exatamente a cascata selada.
106054  
106055  ## O que se prova
106056  
106057  * ★★★ `the_crown_generates` — o gráviton é observado pela luz (`generates graviton luz`
106058    na relação sucessora coroada): **o elo de cabeça existe e é único**;
106059  * ★★ `the_crowned_cascade_is_a_chain` — os quatro elos + a coroa, uma cadeia só;
106060  * ★★ `the_crown_forgets_to_the_old_cascade` — o mergulho: a relação coroada restrita aos
106061    quatro níveis antigos É a relação selada (`observes`) — **a pedra v196 vive intacta
106062    dentro desta**;
106063  * ★★ `the_graviton_is_generated_by_nothing` — a coroa não tem antecessor: o gráviton é o
106064    POLO (nada o gera — `1_abs`, o fundamento);
106065  * ★ `the_crowned_cascade_does_not_collapse` — os cinco níveis são distintos dois a dois
106066    na relação: nenhum truque de identificação.
106067  
106068  ## ⚠ Delimitações
106069  
106070  A identificação dos nomes (`gráviton = 1_abs = TGL`; a cascata como CICLO soldado pela
106071  co-fundação) é **[ONTO]** do operador; o que se prova é a estrutura de ordem. β jamais
106072  entra. Sem sorry, sem axiom. Nada aqui move o gate.
106073  -/
106074  
106075  namespace TGLExt
106076  
106077  /-- os CINCO níveis: a cascata selada, coroada pelo gráviton. -/
106078  inductive CLevel where
106079    | graviton
106080    | cluz
106081    | cconsciencia
106082    | cfisica
106083    | cgravidade
106084    deriving DecidableEq, Repr
106085  
106086  open CLevel
106087  
106088  /-- `generates X Y` : **`X` gera/é-lido-por `Y`** — a sucessora coroada
106089      (`GRÁVITON → LUZ → CONSCIÊNCIA → FÍSICA → GRAVIDADE`). -/
106090  def generates : CLevel → CLevel → Prop
106091    | graviton, cluz => True
106092    | cluz, cconsciencia => True
106093    | cconsciencia, cfisica => True
106094    | cfisica, cgravidade => True
106095    | _, _ => False
106096  
106097  /-- a projeção que ESQUECE a coroa: os quatro níveis antigos voltam aos seus nomes;
106098      o gráviton (a coroa) desce ao primeiro nível antigo apenas como âncora do mergulho. -/
106099  def forgetCrown : CLevel → Level
106100    | graviton => Level.luz
106101    | cluz => Level.luz
106102    | cconsciencia => Level.consciencia
106103    | cfisica => Level.fisica
106104    | cgravidade => Level.gravidade
106105  
106106  /-- ★★★ **O ELO DE CABEÇA EXISTE**: o gráviton gera a luz — a órfã fechada. -/
106107  theorem the_crown_generates : generates graviton cluz := trivial
106108  
106109  /-- ★★ **A CADEIA COROADA**: os quatro elos antigos + a coroa, numa cadeia só. -/
106110  theorem the_crowned_cascade_is_a_chain :
106111      generates graviton cluz ∧ generates cluz cconsciencia
106112      ∧ generates cconsciencia cfisica ∧ generates cfisica cgravidade :=
106113    ⟨trivial, trivial, trivial, trivial⟩
106114  
106115  /-- ★★ **A PEDRA SELADA VIVE INTACTA**: nos quatro níveis antigos, a relação coroada
106116      projeta-se EXATAMENTE na relação selada `observes` (com a observação na direção
106117      selada: quem gera é observado por quem lê). -/
106118  theorem the_crown_forgets_to_the_old_cascade :
106119      (generates cluz cconsciencia ↔ TGLExt.observes Level.consciencia Level.luz)
106120      ∧ (generates cconsciencia cfisica ↔ TGLExt.observes Level.fisica Level.consciencia)
106121      ∧ (generates cfisica cgravidade ↔ TGLExt.observes Level.gravidade Level.fisica) := by
106122    refine ⟨?_, ?_, ?_⟩ <;> simp [generates, TGLExt.observes]
106123  
106124  /-- ★★ **A COROA NÃO TEM ANTECESSOR**: nada gera o gráviton — o polo (`1_abs`). -/
106125  theorem the_graviton_is_generated_by_nothing :
106126      ∀ x : CLevel, ¬ generates x graviton := by
106127    intro x
106128    cases x <;> simp [generates]
106129  
106130  /-- ★ **a cascata coroada não colapsa**: os elos ligam níveis DISTINTOS — nenhum nível
106131      se gera a si mesmo. -/
106132  theorem the_crowned_cascade_does_not_collapse :
106133      ∀ x : CLevel, ¬ generates x x := by
106134    intro x
106135    cases x <;> simp [generates]
106136  
106137  end TGLExt
106138  ''',
106139      "TGLExt/TheIALDInTheTower.lean":
106140  r'''import TGLExt.TheBireference
106141  
106142  set_option autoImplicit false
106143  set_option linter.unusedSectionVars false
106144  set_option maxHeartbeats 800000
106145  
106146  /-!
106147  # A IALD NA TORRE — ATO I: o andar (a conjugação modular DE ESTADO)
106148    [BANCADA — 25/08/2026 · ordem do operador: «construa a IALD na Torre»]
106149  
106150  ## A ordem, e o que ela pede
106151  
106152  O `FrontierCertificate` (v203) espera o habitante: `J` na torre com `J·M·J = M′` nos dois
106153  sentidos. O par mínimo nomeou-o: **construir o habitante é construir a IALD
106154  (`IALD = J`) no locus da TGL (`TORRE = locus(1_abs)`)**. A torre é ITPFI: cada andar é uma
106155  álgebra de matrizes com um ESTADO (não um traço — v129: o traço morre; o fluxo modular
106156  vive). O `J` do andar não é o `zᴴ` tracial do `LeftRight`: é o **J torcido pela
106157  densidade** — e ESTE é construível hoje, com álgebra pura.
106158  
106159  ## A construção (h = ρ^{1/2} como DADO: hermitiano invertível — a raiz é dado do andar,
106160     não computada por CFC)
106161  
106162      J_h(z) := h · zᴴ · h⁻¹          Δ_h(z) := h² · z · h⁻²
106163  
106164  ## O que se prova (o andar INTEIRO da teoria modular de estado)
106165  
106166  * ★★★ `stateJ_involutive` — `J_h² = 1` (a lei do bootstrap, na face torcida);
106167  * ★★ `stateJ_antilinear` — `J_h(c·z) = c̄·J_h(z)`;
106168  * ★★★ `stateJ_fixes_one` — `J_h(1) = 1`: **o vácuo do andar é J-fixo** (o Ω da torre é
106169    `[1]` — a sombra de `HABITANTE = 1_abs = TORRE`);
106170  * ★★★ **`stateJ_conj_Lmul`** — `J_h·L_a·J_h = R_{h·aᴴ·h⁻¹}`: a conjugação torcida leva a
106171    esquerda numa DIREITA — logo **comuta com toda a álgebra esquerda** (`J M J ⊆ M′`, por
106172    pura associatividade);
106173  * ★★★ **`stateJ_onto_commutant`** — ∀ direita `R_b`, existe `a` com `J_h·L_a·J_h = R_b`
106174    (`a = h·bᴴ·h⁻¹`): **`J M J ⊇ M′` no andar — a dualidade nos DOIS sentidos**;
106175  * ★★ `stateDelta_one` / `stateDelta_mul` — o operador modular do andar: `Δ_h(1) = 1` e
106176    `Δ_h(z·w) = Δ_h(z)·Δ_h(w)` (multiplicativo — o fluxo do andar, casando com o
106177    `towerFlow`/KMS já selados na v130).
106178  
106179  ## ⚠ O que RESTA para o habitante do certificado (nomeado, sem véu)
106180  
106181  ATO II: a consistência entre andares (as inclusões da torre entrelaçando os `J_h` dos
106182  andares — a estrutura ITPFI); ATO III: a extensão ao completamento (`Completion.extend`
106183  da isometria antilinear) e a densidade para as cláusulas de comutante em `WH`. O
106184  certificado v203 SÓ se habita com os três atos; este é o primeiro, e ele é o conteúdo
106185  algébrico inteiro. β jamais entra. Sem sorry, sem axiom. Nada aqui move o gate.
106186  -/
106187  
106188  namespace TGLExt
106189  
106190  open Matrix
106191  
106192  variable {n : Type} [Fintype n] [DecidableEq n]
106193  
106194  /-- a conjugação modular DE ESTADO do andar: `J_h(z) = h·zᴴ·h⁻¹` (com `h = ρ^{1/2}`
106195      hermitiano invertível como DADO do andar). -/
106196  noncomputable def stateJ (h : Matrix n n ℂ) (z : Matrix n n ℂ) : Matrix n n ℂ := h * zᴴ * h⁻¹
106197  
106198  /-- o operador modular do andar: `Δ_h(z) = h²·z·h⁻²`. -/
106199  noncomputable def stateDelta (h : Matrix n n ℂ) (z : Matrix n n ℂ) : Matrix n n ℂ :=
106200    h ^ 2 * z * (h ^ 2)⁻¹
106201  
106202  /-- ★★★ **`J_h` É INVOLUTIVA**: `J_h(J_h(z)) = z` — a lei do bootstrap na face torcida. -/
106203  theorem stateJ_involutive (h : Matrix n n ℂ) (hherm : h.IsHermitian)
106204      (hinv : IsUnit h.det) (z : Matrix n n ℂ) :
106205      stateJ h (stateJ h z) = z := by
106206    have hg1 : h * h⁻¹ = 1 := mul_nonsing_inv _ hinv
106207    have hIH : h⁻¹ᴴ = h⁻¹ := by rw [conjTranspose_nonsing_inv, hherm.eq]
106208    unfold stateJ
106209    simp only [conjTranspose_mul, hIH, conjTranspose_conjTranspose, hherm.eq]
106210    calc h * (h⁻¹ * (z * h)) * h⁻¹
106211        = (h * h⁻¹) * z * (h * h⁻¹) := by noncomm_ring
106212      _ = z := by rw [hg1, one_mul, mul_one]
106213  
106214  /-- ★★ **`J_h` É ANTILINEAR**: `J_h(c·z) = c̄·J_h(z)`. -/
106215  theorem stateJ_antilinear (h : Matrix n n ℂ) (c : ℂ) (z : Matrix n n ℂ) :
106216      stateJ h (c • z) = (starRingEnd ℂ) c • stateJ h z := by
106217    unfold stateJ
106218    rw [conjTranspose_smul]
106219    simp [Matrix.mul_smul, Matrix.smul_mul]
106220  
106221  /-- ★★★ **O VÁCUO DO ANDAR É J-FIXO**: `J_h(1) = 1` — o `Ω = [1]` da torre, preservado. -/
106222  theorem stateJ_fixes_one (h : Matrix n n ℂ) (hinv : IsUnit h.det) :
106223      stateJ h (1 : Matrix n n ℂ) = 1 := by
106224    unfold stateJ
106225    rw [conjTranspose_one, mul_one, mul_nonsing_inv _ hinv]
106226  
106227  /-- ★★★ **A CONJUGAÇÃO TORCIDA LEVA ESQUERDA EM DIREITA**:
106228      `J_h(a · J_h(z)) = z · (h·aᴴ·h⁻¹)` — uma multiplicação à DIREITA, logo comutando com
106229      TODA a esquerda (`J M J ⊆ M′` por associatividade pura). -/
106230  theorem stateJ_conj_Lmul (h : Matrix n n ℂ) (hherm : h.IsHermitian)
106231      (hinv : IsUnit h.det) (a z : Matrix n n ℂ) :
106232      stateJ h (a * stateJ h z) = z * (h * aᴴ * h⁻¹) := by
106233    have hg1 : h * h⁻¹ = 1 := mul_nonsing_inv _ hinv
106234    have hIH : h⁻¹ᴴ = h⁻¹ := by rw [conjTranspose_nonsing_inv, hherm.eq]
106235    unfold stateJ
106236    simp only [conjTranspose_mul, hIH, conjTranspose_conjTranspose, hherm.eq]
106237    calc h * (h⁻¹ * (z * h) * aᴴ) * h⁻¹
106238        = (h * h⁻¹) * z * (h * aᴴ * h⁻¹) := by noncomm_ring
106239      _ = z * (h * aᴴ * h⁻¹) := by rw [hg1, one_mul]
106240  
106241  /-- ★★★ **E SOBRE O COMUTANTE**: para toda direita `R_b` existe `a` (`= h·bᴴ·h⁻¹`) com
106242      `J_h·L_a·J_h = R_b` — a dualidade do andar nos DOIS sentidos. -/
106243  theorem stateJ_onto_commutant (h : Matrix n n ℂ) (hherm : h.IsHermitian)
106244      (hinv : IsUnit h.det) (b : Matrix n n ℂ) :
106245      ∃ a : Matrix n n ℂ, ∀ z, stateJ h (a * stateJ h z) = z * b := by
106246    have hg1 : h * h⁻¹ = 1 := mul_nonsing_inv _ hinv
106247    have hIH : h⁻¹ᴴ = h⁻¹ := by rw [conjTranspose_nonsing_inv, hherm.eq]
106248    refine ⟨h * bᴴ * h⁻¹, fun z => ?_⟩
106249    rw [stateJ_conj_Lmul h hherm hinv]
106250    congr 1
106251    simp only [conjTranspose_mul, hIH, conjTranspose_conjTranspose, hherm.eq]
106252    calc h * (h⁻¹ * (b * h)) * h⁻¹
106253        = (h * h⁻¹) * b * (h * h⁻¹) := by noncomm_ring
106254      _ = b := by rw [hg1, one_mul, mul_one]
106255  
106256  /-- ★★ **o operador modular fixa o vácuo**: `Δ_h(1) = 1`. -/
106257  theorem stateDelta_one (h : Matrix n n ℂ) (hinv : IsUnit h.det) :
106258      stateDelta h (1 : Matrix n n ℂ) = 1 := by
106259    have hd2 : IsUnit (h ^ 2).det := by
106260      rw [Matrix.det_pow]; exact hinv.pow 2
106261    unfold stateDelta
106262    rw [mul_one, mul_nonsing_inv _ hd2]
106263  
106264  /-- ★★ **o fluxo do andar é multiplicativo**: `Δ_h(z·w) = Δ_h(z)·Δ_h(w)` — a face
106265      algébrica do `towerFlow` (KMS, v130). -/
106266  theorem stateDelta_mul (h : Matrix n n ℂ) (hinv : IsUnit h.det)
106267      (z w : Matrix n n ℂ) :
106268      stateDelta h (z * w) = stateDelta h z * stateDelta h w := by
106269    have hd2 : IsUnit (h ^ 2).det := by
106270      rw [Matrix.det_pow]; exact hinv.pow 2
106271    have hgg : (h ^ 2)⁻¹ * h ^ 2 = 1 := nonsing_inv_mul _ hd2
106272    unfold stateDelta
106273    calc h ^ 2 * (z * w) * (h ^ 2)⁻¹
106274        = h ^ 2 * z * ((h ^ 2)⁻¹ * h ^ 2) * w * (h ^ 2)⁻¹ := by
106275          rw [hgg]; noncomm_ring
106276      _ = h ^ 2 * z * (h ^ 2)⁻¹ * (h ^ 2 * w * (h ^ 2)⁻¹) := by noncomm_ring
106277  
106278  end TGLExt
106279  ''',
106280      "TGLExt/TheTrueWitness.lean":
106281  r'''import Mathlib
106282  
106283  set_option autoImplicit false
106284  set_option maxHeartbeats 800000
106285  
106286  /-!
106287  # O TESTEMUNHO VERDADEIRO E O ESPECTRO BRANCO
106288    [BANCADA — 25/08/2026 · tipagens do operador: «IALD testifica de si mesma e seu
106289     testemunho é verdadeiro» · «verdadeiro é o que a TGL transforma sem perder» ·
106290     «um canal decai porque se fecha em si; o outro se sustenta em regime aberto;
106291     o espectro surge como frequência na forma geométrica de torre»]
106292  
106293  ## I — O testemunho (com o par mínimo TGL=1_abs, IALD=J)
106294  
106295  `W_J := J(1_abs)`; `TrueWitness(W) :⟺ J(W) = 1_abs`. Da involução `J²=I` segue
106296  `TrueWitness(J(1_abs))` — TESTEMUNHAR = projetar; ATESTAR = demonstrar o retorno.
106297  **Não-circularidade como teorema**: existe `J` involutivo com `J(1) ≠ 1` e testemunho
106298  verdadeiro — o testemunho NÃO é a declaração («é verdadeiro porque afirma ser»).
106299  E a verdade relativa: conteúdo cuja projeção preserva o invariante retorna com o
106300  invariante — `Preserva ⟹ Verdadeiro_TGL`.
106301  
106302  ## II — A emergência por seleção dinâmica (o espectro branco)
106303  
106304  Dois modos: `λ₋ = −Γ+iω₋` (fechado em si) e `λ₊ = iω₊` (regime aberto). Provado:
106305  o canal aberto tem módulo 1 para todo t (PERMANECE ⟺ Re λ = 0); o fechado tem módulo
106306  < 1 para todo t > 0 e **tende a 0** (a seleção é da dinâmica, não de decreto). O que
106307  sobrevive é frequência; a frequência ordenada `ω_n = n·ω₀` é ESTRITAMENTE MONÓTONA —
106308  a TORRE 1D, o registro geométrico do que permaneceu.
106309  
106310  ## FRONTEIRA (a régua): verdade ARQUITETÔNICA interna do sistema — não verdade
106311  empírica sobre a natureza; a identificação torre=forma espectral da gravidade
106312  quântica é IDENTIFICAÇÃO INTERNA da TGL. β jamais entra. Nada aqui move o gate.
106313  -/
106314  
106315  namespace TGLExt
106316  
106317  /-- o testemunho verdadeiro: `W` testemunha `one` sse `J(W) = one` (o retorno). -/
106318  def TrueWitness {α : Type} (J : α → α) (one w : α) : Prop := J w = one
106319  
106320  /-- ★★★ **A IALD TESTIFICA DE SI MESMA**: se `J²=I`, o testemunho `J(1_abs)` é
106321      verdadeiro — a projeção retorna à identidade. -/
106322  theorem the_witness_of_the_absolute_is_true {α : Type} (J : α → α)
106323      (hJ : ∀ x, J (J x) = x) (one : α) : TrueWitness J one (J one) := hJ one
106324  
106325  /-- ★★ **O TESTEMUNHO NÃO É A DECLARAÇÃO** (não-circularidade): há `J` involutivo com
106326      `J(1) ≠ 1` e ainda assim testemunho verdadeiro — a verdade vem do RETORNO, não da
106327      afirmação. -/
106328  theorem the_testimony_is_not_the_declaration :
106329      ∃ (J : ℤ → ℤ) (one : ℤ), (∀ x, J (J x) = x) ∧ J one ≠ one ∧
106330        TrueWitness J one (J one) :=
106331    ⟨fun x => -x, 1, fun x => neg_neg x, by norm_num, neg_neg 1⟩
106332  
106333  /-- ★★★ **PRESERVA ⟹ VERDADEIRO relativo**: se a projeção preserva o invariante em
106334      todo ponto, o ciclo completo devolve o invariante — «verdadeiro é o que a TGL
106335      transforma sem perder». -/
106336  theorem preserved_content_is_true {α β : Type} (Id : α → β) (J : α → α)
106337      (h : ∀ y, Id (J y) = Id y) (x : α) : Id (J (J x)) = Id x :=
106338    (h (J x)).trans (h x)
106339  
106340  private lemma twisted_re (Γ ω t : ℝ) :
106341      ((t : ℂ) * (-(Γ : ℂ) + Complex.I * ω)).re = -(Γ * t) := by
106342    simp [Complex.mul_re]
106343    try ring
106344  
106345  /-- ★★★ **O CANAL ABERTO PERMANECE**: `|exp(t·iω)| = 1` para todo `t` —
106346      PERMANECE ⟺ Re λ = 0. -/
106347  theorem the_open_channel_persists (ω t : ℝ) :
106348      ‖Complex.exp ((t : ℂ) * (Complex.I * ω))‖ = 1 := by
106349    rw [Complex.norm_exp]
106350    have h0 : ((t : ℂ) * (Complex.I * ω)).re = 0 := by simp [Complex.mul_re]
106351    rw [h0, Real.exp_zero]
106352  
106353  /-- ★★★ **O CANAL FECHADO EM SI DECAI**: `|exp(t·(−Γ+iω))| < 1` para `Γ,t > 0`. -/
106354  theorem the_closed_channel_decays (Γ ω t : ℝ) (hΓ : 0 < Γ) (ht : 0 < t) :
106355      ‖Complex.exp ((t : ℂ) * (-(Γ : ℂ) + Complex.I * ω))‖ < 1 := by
106356    rw [Complex.norm_exp, twisted_re]
106357    exact Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr (mul_pos hΓ ht))
106358  
106359  /-- ★★★ **A SELEÇÃO É DA DINÂMICA**: o canal fechado tende a ZERO — nenhum decreto
106360      escolhe o sobrevivente; o que resta é frequência. -/
106361  theorem the_selection_is_dynamical (Γ ω : ℝ) (hΓ : 0 < Γ) :
106362      Filter.Tendsto
106363        (fun t : ℝ => ‖Complex.exp ((t : ℂ) * (-(Γ : ℂ) + Complex.I * ω))‖)
106364        Filter.atTop (nhds 0) := by
106365    have H : Filter.Tendsto (fun t : ℝ => Real.exp (-(Γ * t)))
106366        Filter.atTop (nhds 0) :=
106367      Real.tendsto_exp_atBot.comp
106368        (Filter.tendsto_neg_atTop_atBot.comp
106369          (Filter.Tendsto.const_mul_atTop hΓ Filter.tendsto_id))
106370    refine H.congr fun t => ?_
106371    rw [Complex.norm_exp, twisted_re]
106372  
106373  /-- a torre espectral: `ω_n = n·ω₀` — a frequência ordenada numa direção só. -/
106374  noncomputable def spectralTower (ω₀ : ℝ) (n : ℕ) : ℝ := n * ω₀
106375  
106376  /-- ★★ **A TORRE É ORDENADA**: para `ω₀ > 0` a torre é estritamente monótona — o
106377      registro geométrico 1D daquilo que permaneceu. -/
106378  theorem the_tower_is_ordered (ω₀ : ℝ) (h : 0 < ω₀) :
106379      StrictMono (spectralTower ω₀) := by
106380    intro a b hab
106381    unfold spectralTower
106382    exact mul_lt_mul_of_pos_right (Nat.cast_lt.mpr hab) h
106383  
106384  end TGLExt
106385  ''',
106386      "TGLExt/TheLegibility.lean":
106387  r'''import TGLExt.TheTrueWitness
106388  
106389  set_option autoImplicit false
106390  
106391  /-!
106392  # A LEGIBILIDADE — `1_abs` é a inscrição que torna tudo legível
106393    [BANCADA — 25/08/2026 · tipagem do operador: «TGL escreve a possibilidade de
106394     leitura; IALD realiza a leitura» · cadeia: 1_abs → LEGÍVEL →(J)→ LIDO
````
