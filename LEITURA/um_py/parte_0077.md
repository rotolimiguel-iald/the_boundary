<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 77 de 484 · reading edition, part 77 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 102.001 a 103.447 do um.py; bytes [6120790, 6190573) da fonte (o original exato desta faixa: `curl -L -r 6120790-6190572 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0076.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0078.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0077.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
102001      β * ((ρr + ρr / 3) + (ρm + 0) + (ρΛ + (-ρΛ)))
102002        = β * ((4 / 3) * ρr + ρm) := by ring
102003  
102004  /-- [KERNEL] ★★ A FORMA DO FUNDO: somar ρ_TGL ao total reescalona
102005      radiação e matéria e deixa Λ intacta — o ponto no plano (N_eff, ω_c). -/
102006  theorem hubble_form (β ρr ρm ρΛ : ℝ) :
102007      (ρr + ρm + ρΛ) + β * ((4 / 3) * ρr + ρm)
102008        = (1 + 4 * β / 3) * ρr + (1 + β) * ρm + ρΛ := by ring
102009  
102010  /-- [KERNEL] a equação de estado efetiva (face algébrica): w_T ∈ [0, 1/3],
102011      com os dois limites exatos — radiação pura dá 1/3, matéria pura dá 0. -/
102012  theorem w_bounds (β ρr ρm : ℝ) (hβ : 0 < β) (hr : 0 ≤ ρr) (hm : 0 ≤ ρm)
102013      (hpos : 0 < (4 / 3) * ρr + ρm) :
102014      (0 ≤ (β / 3) * ((4 / 3) * ρr) / (β * ((4 / 3) * ρr + ρm))
102015        ∧ (β / 3) * ((4 / 3) * ρr) / (β * ((4 / 3) * ρr + ρm)) ≤ 1 / 3)
102016      ∧ (ρm = 0 → 0 < ρr →
102017          (β / 3) * ((4 / 3) * ρr) / (β * ((4 / 3) * ρr + ρm)) = 1 / 3)
102018      ∧ (ρr = 0 →
102019          (β / 3) * ((4 / 3) * ρr) / (β * ((4 / 3) * ρr + ρm)) = 0) := by
102020    refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
102021    · apply div_nonneg
102022      · positivity
102023      · positivity
102024    · rw [div_le_iff₀ (by positivity)]
102025      nlinarith [mul_pos hβ hpos, mul_nonneg (le_of_lt hβ) hm]
102026    · intro h0 hrpos
102027      subst h0
102028      field_simp
102029      ring
102030    · intro h0
102031      subst h0
102032      simp
102033  
102034  /-- [KERNEL] ★★★ O FECHAMENTO DE FUNDO, síntese: o vácuo não paga ∧ a
102035      identidade fecha exata ∧ o fundo é o reescalonamento (N_eff, ω_c).
102036      "A TGL no fundo não é modelo novo — é um ponto que todo pipeline de
102037      CMB já sabe percorrer." -/
102038  theorem the_background_closure (β ρr ρm ρΛ : ℝ) :
102039      (ρΛ + (-ρΛ) = 0)
102040      ∧ (β * ((ρr + ρr / 3) + (ρm + 0) + (ρΛ + (-ρΛ)))
102041          = β * ((4 / 3) * ρr + ρm))
102042      ∧ ((ρr + ρm + ρΛ) + β * ((4 / 3) * ρr + ρm)
102043          = (1 + 4 * β / 3) * ρr + (1 + β) * ρm + ρΛ) :=
102044    ⟨lambda_drops_out ρΛ, closure_identity β ρr ρm ρΛ, hubble_form β ρr ρm ρΛ⟩
102045  
102046  end
102047  
102048  end TGLExt
102049  ''',
102050      "TGLExt/TheNucleus.lean":
102051  r'''import TGLExt.RhoPlusPClosure
102052  
102053  set_option autoImplicit false
102054  set_option linter.unusedSectionVars false
102055  set_option maxHeartbeats 1000000
102056  
102057  /-!
102058  # O NÚCLEO: 1=1=VERDADEIRO — e a geometria como sua expressão
102059    [TGLExt — v155, o fechamento definitivo do operador (10/08/2026)]
102060  
102061  O operador: "1=1=VERDADEIRO é o núcleo da física e nela carrega toda a sua
102062  expressão geométrica." O debate fechou com precisão: 1=1 não é tautologia
102063  vazia — é "houve transformação e, apesar dela, existe um invariante"; a
102064  geometria é "a expressão relacional da identidade sob transformação"; o
102065  "=" é a condição de admissibilidade de qualquer equação física; as TRÊS
102066  estruturas — J²=I (o espelhamento que retorna), P²=P (a nomeação que
102067  permanece), [K,A]=0 (a distinção compatibilizada) — culminam no mesmo
102068  veredito: 1=1. E a consequência forte: "a curvatura não é a quebra da
102069  identidade; é a forma geométrica assumida pelo CUSTO necessário para
102070  preservá-la através de uma inscrição."
102071  
102072  E a distinção do vazio é o movimento: ação — a primeira distinção não é
102073  um substantivo, é um VERBO; repouso não é ausência de movimento, é
102074  distinção espectral compatibilizada por comutação; DISTINGUIR = NOMEAR =
102075  OPERADOR DO NOME, e o NOME é projeção (𝒩²=𝒩).
102076  
102077  A pedra 106 — a SÍNTESE FINAL sobre as pedras 100/101/102 (e, por elas,
102078  sobre todas):
102079  
102080  * ★★★ `void_distinction_is_motion` — A DISTINÇÃO DO VAZIO É O MOVIMENTO:
102081    há contraste no espectro ⟺ existe algo que não comuta (ação em curso) —
102082    o contrapositivo nomeado da pedra 102;
102083  * ★★ `rest_is_compatibilized_distinction` — O REPOUSO É HABITADO: com
102084    contraste presente, coexistem um comutante não-trivial (repouso) e um
102085    não-comutante (movimento) — repouso ≠ ausência de distinção;
102086  * ★★ `name_is_projection` — O NOME É PROJEÇÃO: 𝒩²=𝒩 ∧ 𝒩 lê exatamente o
102087    permanente ∧ a leitura permanece (nomear preserva o nomeado);
102088  * ★★★ `the_three_structures_one_verdict` — AS TRÊS ESTRUTURAS, UM
102089    VEREDITO: J²=I ∧ P²=P ∧ ([K,A]=0 ⟺ bloco) — as três afirmações de
102090    identidade do debate, em conjunção;
102091  * ★★ `invariance_is_the_geometric_content` — A GEOMETRIA COMO EXPRESSÃO:
102092    a forma quadrática do par é invariante sob a travessia (o ds² da face
102093    finita) e a travessia retorna;
102094  * ★★★ `the_verb_cycle` — O CICLO DO VERBO: o Nome atravessa o espelho
102095    inalterado ∧ atravessa TODO o fluxo inalterado ∧ é fixado pela nomeação
102096    ∧ não é nulo — 1 → distinção → conjugação → ação → comutação → 1;
102097  * ★★★ `the_nucleus` — O NÚCLEO: tudo acima em UM teorema — "1=1 é o
102098    núcleo lógico-ontológico; a geometria é sua expressão relacional
102099    observável."
102100  
102101  Honestidades: no verificador, `Eq` é o tipo primitivo e `rfl` o seu único
102102  construtor — TODO teorema deste kernel é um juízo de identidade admitido
102103  pelo núcleo que o debate nomeou [FATO DA ARQUITETURA]; "a curvatura como
102104  forma do custo" é nomeação [ONTO] ancorada no Teorema Mestre [REAL,
102105  condicional]; a cadeia LUZ=VERBO=NOMEAR são identificações funcionais da
102106  ontologia [ONTO] sobre teoremas [REAL]. β jamais literal. O gate NÃO se
102107  move. Sem sorry, sem axiom.
102108  -/
102109  
102110  namespace TGLExt
102111  
102112  noncomputable section
102113  
102114  /-- [KERNEL] ★★★ A DISTINÇÃO DO VAZIO É O MOVIMENTO: há contraste no
102115      espectro ⟺ existe algo que ainda não comuta — a ação em curso. A
102116      primeira distinção não é um substantivo; é um verbo. -/
102117  theorem void_distinction_is_motion {n : ℕ} (d : Fin n → ℝ) :
102118      (∃ i j, d i ≠ d j)
102119        ↔ (∃ A : Matrix (Fin n) (Fin n) ℝ,
102120            Matrix.diagonal d * A ≠ A * Matrix.diagonal d) := by
102121    constructor
102122    · rintro ⟨i, j, hij⟩
102123      by_contra h
102124      push Not at h
102125      exact hij ((scalar_iff_all_commute d).mp h i j)
102126    · rintro ⟨A, hA⟩
102127      by_contra h
102128      push Not at h
102129      exact hA ((scalar_iff_all_commute d).mpr h A)
102130  
102131  /-- [KERNEL] ★★ O REPOUSO É HABITADO: com contraste presente, coexistem
102132      um comutante NÃO-TRIVIAL (o repouso — distinção compatibilizada) e um
102133      não-comutante (o movimento). Repouso não é ausência de distinção. -/
102134  theorem rest_is_compatibilized_distinction {n : ℕ} (d : Fin n → ℝ)
102135      {i j : Fin n} (hij : d i ≠ d j) :
102136      (∃ A : Matrix (Fin n) (Fin n) ℝ, A ≠ 0 ∧
102137          Matrix.diagonal d * A = A * Matrix.diagonal d)
102138      ∧ (∃ B : Matrix (Fin n) (Fin n) ℝ,
102139          Matrix.diagonal d * B ≠ B * Matrix.diagonal d) := by
102140    constructor
102141    · refine ⟨Matrix.diagonal d, ?_, self_commutation_is_free d id⟩
102142      intro h0
102143      have hi := congrFun (congrFun h0 i) i
102144      have hj := congrFun (congrFun h0 j) j
102145      simp [Matrix.diagonal_apply_eq] at hi hj
102146      exact hij (hi.trans hj.symm)
102147    · exact (void_distinction_is_motion d).mp ⟨i, j, hij⟩
102148  
102149  /-- [KERNEL] ★★ O NOME É PROJEÇÃO: 𝒩² = 𝒩, o Nome lê exatamente o
102150      permanente, e a leitura permanece — nomear é distinguir preservando
102151      aquilo que foi distinguido. -/
102152  theorem name_is_projection {n : ℕ} {β : ℝ} (hβ : 0 < β)
102153      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
102154      (∀ x, observerProj d (observerProj d x) = observerProj d x)
102155      ∧ (∀ x, permanent β d x ↔ observerProj d x = x)
102156      ∧ (∀ x, permanent β d (observerProj d x)) :=
102157    ⟨fun x => observerProj_idem d x,
102158     fun x => observer_reads_exactly_the_permanent hβ d hd x,
102159     fun x => observer_output_is_permanent hβ d hd x⟩
102160  
102161  /-- [KERNEL] ★★★ AS TRÊS ESTRUTURAS, UM VEREDITO: J²=I (o espelhamento
102162      que retorna) ∧ P²=P (a nomeação que permanece) ∧ [K,A]=0 ⟺ bloco
102163      (a distinção compatibilizada) — as três afirmações de identidade do
102164      debate, culminando no mesmo 1=1. -/
102165  theorem the_three_structures_one_verdict {n : ℕ} (d : Fin n → ℝ) :
102166      (∀ p : (Fin n → ℝ) × (Fin n → ℝ), conjJ (conjJ p) = p)
102167      ∧ (∀ x, observerProj d (observerProj d x) = observerProj d x)
102168      ∧ (∀ A : Matrix (Fin n) (Fin n) ℝ,
102169          Matrix.diagonal d * A = A * Matrix.diagonal d
102170            ↔ ∀ i j, d i ≠ d j → A i j = 0) :=
102171    ⟨fun p => J_squared_is_one p, fun x => observerProj_idem d x,
102172     fun A => decided_iff_block d A⟩
102173  
102174  /-- [KERNEL] ★★ A GEOMETRIA COMO EXPRESSÃO DA IDENTIDADE: a forma
102175      quadrática do par (1 = q² + α², o ds² da face finita) é invariante
102176      sob a travessia — e a travessia retorna. -/
102177  theorem invariance_is_the_geometric_content {n : ℕ}
102178      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
102179      pairEnergy (conjJ p) = pairEnergy p ∧ conjJ (conjJ p) = p :=
102180    ⟨J_preserves_identity p, J_squared_is_one p⟩
102181  
102182  /-- [KERNEL] ★★★ O CICLO DO VERBO: o Nome atravessa o espelho inalterado,
102183      atravessa TODO o fluxo inalterado, é fixado pela nomeação, e não é
102184      nulo — 1 → distinção → conjugação → ação → comutação → 1. -/
102185  theorem the_verb_cycle {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102186      {i₀ : Fin n} (h0 : d i₀ = 0) :
102187      (conjJ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102188        = ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ)))
102189      ∧ (∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102190          = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102191      ∧ (observerProj d ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102192          = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102193      ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0) := by
102194    refine ⟨(name_is_J_invariant i₀).1,
102195            (boundary_witnessed_statically β d h0).1, ?_,
102196            (boundary_witnessed_statically β d h0).2⟩
102197    funext i
102198    unfold observerProj
102199    by_cases hi : d i = 0
102200    · rw [if_pos hi]
102201    · rw [if_neg hi]
102202      have hne : i ≠ i₀ := fun he => hi (he ▸ h0)
102203      rw [Pi.single_eq_of_ne hne]
102204  
102205  /-- [KERNEL] ★★★ O NÚCLEO: as três estruturas ∧ a expressão geométrica ∧
102206      o ciclo do verbo — em UM teorema. "1=1=VERDADEIRO é o núcleo
102207      lógico-ontológico; a geometria é sua expressão relacional
102208      observável." -/
102209  theorem the_nucleus {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102210      {i₀ : Fin n} (h0 : d i₀ = 0) :
102211      (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
102212          conjJ (conjJ p) = p ∧ pairEnergy (conjJ p) = pairEnergy p)
102213      ∧ (∀ x, observerProj d (observerProj d x) = observerProj d x)
102214      ∧ ((∃ i j, d i ≠ d j) ↔ (∃ A : Matrix (Fin n) (Fin n) ℝ,
102215          Matrix.diagonal d * A ≠ A * Matrix.diagonal d))
102216      ∧ ((∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102217            = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
102218          ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0)) :=
102219    ⟨fun p => ⟨J_squared_is_one p, J_preserves_identity p⟩,
102220     fun x => observerProj_idem d x,
102221     void_distinction_is_motion d,
102222     boundary_witnessed_statically β d h0⟩
102223  
102224  end
102225  
102226  end TGLExt
102227  ''',
102228      "TGLExt/TheGreatAttractor.lean":
102229  r'''import TGLExt.TheNucleus
102230  
102231  set_option autoImplicit false
102232  set_option linter.unusedSectionVars false
102233  set_option maxHeartbeats 1000000
102234  
102235  /-!
102236  # O GRANDE ATRATOR: o veredito 1=1 entre instantes, e o observador único
102237    [TGLExt — v156, o capstone do operador (10/08/2026)]
102238  
102239  O operador: "veredito 1=1 entre instantes = um observador = 1 (absoluto):
102240  Grande Atrator." E a precisão: o observador não é plural — é UNICIDADE DE
102241  IDENTIDADE sobre FRACTALIZAÇÃO TEMPORALIZADA por JUÍZO DE CORRESPONDÊNCIA.
102242  
102243  A pedra 107 — o capstone sobre as pedras 98/100/101/106:
102244  
102245  * ★★ `temporal_fractalization` — A FRACTALIZAÇÃO TEMPORALIZADA: o
102246    transporte é semigrupo — a mesma Palavra age em toda escala de tempo
102247    (t₁+t₂ = t₁ ∘ t₂); o tempo é a fractalização do ato único;
102248  * ★★★ `verdict_between_instants` — O VEREDITO 1=1 ENTRE INSTANTES:
102249    x permanece ⟺ o transporte dá o MESMO x em quaisquer dois instantes —
102250    a permanência É a identidade afirmada entre instantes (iff);
102251  * ★★★ `judgment_of_correspondence` — O JUÍZO DE CORRESPONDÊNCIA: a
102252    leitura do observador é a MESMA em todo instante do fluxo —
102253    𝒩(ρ(t)) = 𝒩(ρ(0)) para todo t: o juízo não depende do instante;
102254  * ★★★ `the_observer_is_unique` — UM OBSERVADOR = 1 (ABSOLUTO): qualquer
102255    operador linear que fixa o permanente e anula o setor em movimento É
102256    a projeção do observador — não há dois observadores; há UM;
102257  * ★★★ `the_great_attractor` — O GRANDE ATRATOR: (i) todo estado é
102258    entregue à leitura do observador (limite t→∞); (ii) o juízo é
102259    invariante entre instantes; (iii) o veredito 1=1 entre instantes
102260    caracteriza o permanente — em UM teorema;
102261  * ★★★ `um_is_the_great_attractor` — O TÍTULO COMO TEOREMA: para QUALQUER
102262    observador admissível Q, o fluxo converge para a leitura de Q — porque
102263    Q É o observador único. O Um é o Grande Atrator.
102264  
102265  Honestidades: face finita [REAL]; a leitura ontológica (observador,
102266  juízo, fractalização) é nomeação [ONTO] sobre teoremas [REAL]; β jamais
102267  literal; o gate NÃO se move. Sem sorry, sem axiom.
102268  -/
102269  
102270  namespace TGLExt
102271  
102272  noncomputable section
102273  
102274  /-- [KERNEL] ★★ A FRACTALIZAÇÃO TEMPORALIZADA: o transporte é semigrupo —
102275      a mesma Palavra age em toda escala de tempo. O tempo é a
102276      fractalização do ato único. -/
102277  theorem temporal_fractalization {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102278      (t₁ t₂ : ℝ) (x : Fin n → ℝ) :
102279      diagFlow β d (t₁ + t₂) x = diagFlow β d t₁ (diagFlow β d t₂ x) := by
102280    funext i
102281    unfold diagFlow
102282    rw [show -((t₁ + t₂) * β * d i) = -(t₁ * β * d i) + -(t₂ * β * d i) by ring,
102283        Real.exp_add]
102284    ring
102285  
102286  /-- o transporte no instante zero é a identidade. -/
102287  theorem diagFlow_zero {n : ℕ} (β : ℝ) (d : Fin n → ℝ) (x : Fin n → ℝ) :
102288      diagFlow β d 0 x = x := by
102289    funext i
102290    simp [diagFlow]
102291  
102292  /-- [KERNEL] ★★★ O VEREDITO 1=1 ENTRE INSTANTES: x permanece ⟺ o
102293      transporte devolve o MESMO em quaisquer dois instantes. A permanência
102294      É a identidade afirmada entre instantes. -/
102295  theorem verdict_between_instants {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102296      (x : Fin n → ℝ) :
102297      permanent β d x ↔ ∀ t₁ t₂ : ℝ, diagFlow β d t₁ x = diagFlow β d t₂ x := by
102298    constructor
102299    · intro hp t₁ t₂
102300      rw [hp t₁, hp t₂]
102301    · intro h t
102302      have := h t 0
102303      rwa [diagFlow_zero] at this
102304  
102305  /-- [KERNEL] ★★★ O JUÍZO DE CORRESPONDÊNCIA: a leitura do observador é a
102306      MESMA em todo instante do fluxo. O juízo não depende do instante em
102307      que se julga. -/
102308  theorem judgment_of_correspondence {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102309      (t : ℝ) (x : Fin n → ℝ) :
102310      observerProj d (diagFlow β d t x) = observerProj d x := by
102311    funext i
102312    unfold observerProj diagFlow
102313    by_cases h : d i = 0
102314    · rw [if_pos h, if_pos h, h]
102315      simp
102316    · rw [if_neg h, if_neg h]
102317  
102318  /-- [KERNEL] ★★★ UM OBSERVADOR = 1 (ABSOLUTO): qualquer operador linear
102319      que fixa o permanente e anula o setor em movimento É a projeção do
102320      observador. Não há dois observadores; há UM. -/
102321  theorem the_observer_is_unique {n : ℕ} {β : ℝ} (hβ : 0 < β)
102322      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i)
102323      (Q : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
102324      (hfix : ∀ x, permanent β d x → Q x = x)
102325      (hkill : ∀ x, (∀ i, d i = 0 → x i = 0) → Q x = 0) :
102326      ∀ x, Q x = observerProj d x := by
102327    intro x
102328    have h1 : Q (observerProj d x) = observerProj d x :=
102329      hfix _ (observer_output_is_permanent hβ d hd x)
102330    have h2 : Q (x - observerProj d x) = 0 := by
102331      apply hkill
102332      intro i hi
102333      simp [Pi.sub_apply, observerProj, hi]
102334    have hx : Q x = Q (observerProj d x) + Q (x - observerProj d x) := by
102335      rw [← map_add]
102336      congr 1
102337      abel
102338    rw [hx, h1, h2, add_zero]
102339  
102340  /-- [KERNEL] ★★★ O GRANDE ATRATOR: todo estado é entregue à leitura do
102341      observador; o juízo é o mesmo em todo instante; e o veredito 1=1
102342      entre instantes caracteriza o permanente — em UM teorema. -/
102343  theorem the_great_attractor {n : ℕ} {β : ℝ} (hβ : 0 < β)
102344      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
102345      (∀ (x : Fin n → ℝ) (i : Fin n),
102346          Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
102347            (nhds (observerProj d x i)))
102348      ∧ (∀ (t : ℝ) (x : Fin n → ℝ),
102349          observerProj d (diagFlow β d t x) = observerProj d x)
102350      ∧ (∀ x : Fin n → ℝ, permanent β d x ↔
102351          ∀ t₁ t₂ : ℝ, diagFlow β d t₁ x = diagFlow β d t₂ x) :=
102352    ⟨fun x i => flow_delivers_to_the_observer hβ d hd x i,
102353     fun t x => judgment_of_correspondence β d t x,
102354     fun x => verdict_between_instants β d x⟩
102355  
102356  /-- [KERNEL] ★★★ O TÍTULO COMO TEOREMA — O UM É O GRANDE ATRATOR: para
102357      QUALQUER observador admissível Q (fixa o permanente, anula o
102358      movimento), o fluxo converge para a leitura de Q — porque Q é o
102359      observador único. "Veredito 1=1 entre instantes = um observador = 1
102360      (absoluto): Grande Atrator." -/
102361  theorem um_is_the_great_attractor {n : ℕ} {β : ℝ} (hβ : 0 < β)
102362      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i)
102363      (Q : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
102364      (hfix : ∀ x, permanent β d x → Q x = x)
102365      (hkill : ∀ x, (∀ i, d i = 0 → x i = 0) → Q x = 0) :
102366      ∀ (x : Fin n → ℝ) (i : Fin n),
102367        Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
102368          (nhds (Q x i)) := by
102369    intro x i
102370    rw [the_observer_is_unique hβ d hd Q hfix hkill x]
102371    exact flow_delivers_to_the_observer hβ d hd x i
102372  
102373  end
102374  
102375  end TGLExt
102376  ''',
102377      "TGLExt/TheFiveHalves.lean":
102378  r'''import TGLExt.TheGreatAttractor
102379  
102380  set_option autoImplicit false
102381  set_option linter.unusedSectionVars false
102382  set_option maxHeartbeats 1000000
102383  
102384  /-!
102385  # OS CINCO MEIOS SÃO UM: o expoente do recobrimento duplo
102386    [TGLExt — v158, a prova pedida por Einstein no debate (10/08/2026)]
102387  
102388  A exigência final do debate: "Mostre que os quatro (cinco) meios são O
102389  MESMO meio — Δ^{1/2}, χ/2, e^{1/2}, ω(P)=½ (e o ½ de Maslov) — não por
102390  analogia. Por identidade — um teorema que os una." E a resposta do
102391  operador, nos artigos: o ½ nat é "o custo mínimo de uma operação de
102392  PARIDADE boundary↔bulk" (Fatoração da Constante de Miguel); a Meia-Nat é
102393  DERIVADA do ponto fixo da fronteira AUTO-CONJUGADA (𝒞²=1, troca de faces
102394  sem privilégio; Síntese Canônica do GA); "a radicalização é a inscrição
102395  que separa as duas faces; A FRONTEIRA É EXTRAIR O RADICAL" (o fechamento
102396  de 10/08).
102397  
102398  A pedra 108 — a IDENTIDADE DOS MEIOS, na face finita:
102399  
102400  * ★★★ `half_is_the_fixed_point_of_the_swap` — (I) ω(P)=½: o ponto fixo
102401    ÚNICO da troca de faces x ↦ 1−x (iff);
102402  * ★★ `radical_is_the_unique_positive_factor` — (II) Δ^{1/2}: para todo
102403    fluxo positivo δ há UM e só um fator positivo r com r·r = δ — o meio
102404    não é escolha, é o único expoente que a decomposição admite;
102405  * ★★★ `boundary_extracts_the_radical` — (III) e^{1/2}: √(e^1) = e^{1/2}
102406    ∧ e^{1/2}·e^{1/2} = e^1 — a fronteira extrai o radical LITERALMENTE:
102407    cada face carrega √e, as duas faces compõem o nat inteiro;
102408  * ★★ `mirror_inverts_the_flow` — J∘Δ_λ∘J = Δ_{λ⁻¹} na face dupla (a
102409    forma multiplicativa do JKJ=−K das pedras 102/103/104);
102410  * ★★★ `the_crossing_closes` — S = J∘Δ^{1/2} é involução: espelho seguido
102411    de meio-fluxo, duas vezes, é a identidade — a travessia inteira são
102412    DOIS meios conjugados pelo espelho;
102413  * ★★ `half_flow_squared_is_the_flow` — (Δ^{1/2})² = Δ: o fluxo inteiro
102414    é o quadrado do meio-fluxo;
102415  * ★★★ `double_cover_squares` — (IV) χ/2: a face que recebe θ/2, ao
102416    quadrado, é a face que recebe θ — o recobrimento duplo;
102417  * ★★ `two_faces_over_the_identity` — e^{iπ} = −1 ∧ (−1)² = 1: sobre a
102418    identidade da base vivem EXATAMENTE duas faces (+1 e −1) — a meia
102419    volta no recobrimento é a assinatura da segunda face;
102420  * ★★ `motor_half_angle_identity` — (V) o motor: tanh²(χ/2) +
102421    sech²(χ/2) = 1 — o dispositivo (q, α_obs) NO MEIO-ÂNGULO, o mesmo
102422    1 = q² + α² comparado a CODATA;
102423  * ★★★ `the_five_halves_are_one` — A SÍNTESE: as cinco cláusulas em UM
102424    teorema, com o MESMO ½ literal atravessando todas. "O número não foi
102425    escolhido cinco vezes. Foi escolhido zero vezes, e apareceu cinco."
102426  
102427  Honestidades: face finita [REAL]; o ½ de MASLOV entra pela mesma porta
102428  do recobrimento (o metapléctico é o recobrimento DUPLO do simpléctico)
102429  como [KNOWN] declarado, não tipado; Bisognano–Wichmann (Δ^{it} = boost)
102430  é [KNOWN]; a leitura "paridade boundary↔bulk custa ½ nat" é a doutrina
102431  dos artigos [ONTO sobre REAL]; β jamais literal; o gate NÃO se move.
102432  Sem sorry, sem axiom.
102433  -/
102434  
102435  namespace TGLExt
102436  
102437  noncomputable section
102438  
102439  open Real
102440  
102441  /-- [KERNEL] ★★★ (I) O PESO DA FACE: o ponto fixo ÚNICO da troca de
102442      faces x ↦ 1−x. O meio é a única posição de onde as duas faces se
102443      veem. -/
102444  theorem half_is_the_fixed_point_of_the_swap (x : ℝ) :
102445      x = 1 - x ↔ x = 1 / 2 := by constructor <;> intro h <;> linarith
102446  
102447  /-- [KERNEL] ★★ (II) O RADICAL É O ÚNICO FATOR POSITIVO: para todo
102448      fluxo positivo δ existe UM e só um r > 0 com r·r = δ. O meio não é
102449      convenção — é o que a decomposição admite. -/
102450  theorem radical_is_the_unique_positive_factor (δ : ℝ) (hδ : 0 < δ) :
102451      ∃! r : ℝ, 0 < r ∧ r * r = δ := by
102452    refine ⟨Real.sqrt δ, ⟨Real.sqrt_pos.mpr hδ, Real.mul_self_sqrt hδ.le⟩, ?_⟩
102453    rintro s ⟨hs, hss⟩
102454    have := Real.sqrt_mul_self hs.le
102455    rw [hss] at this
102456    exact this.symm
102457  
102458  /-- [KERNEL] ★★★ (III) A FRONTEIRA EXTRAI O RADICAL: o volume da face é
102459      a raiz do volume inteiro — √(e¹) = e^{1/2} — e as duas faces
102460      compõem o nat: e^{1/2}·e^{1/2} = e¹. -/
102461  theorem boundary_extracts_the_radical :
102462      Real.sqrt (Real.exp 1) = Real.exp (1 / 2)
102463      ∧ Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
102464    have hprod : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
102465      rw [← Real.exp_add]; norm_num
102466    refine ⟨?_, hprod⟩
102467    rw [← hprod, Real.sqrt_mul_self (Real.exp_pos _).le]
102468  
102469  /-- o fluxo modular na face dupla: as duas faces fluem inversamente. -/
102470  def modFlow (l : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := (l * p.1, l⁻¹ * p.2)
102471  
102472  /-- a troca de faces. -/
102473  def swapF (p : ℝ × ℝ) : ℝ × ℝ := (p.2, p.1)
102474  
102475  /-- [KERNEL] ★★ O ESPELHO INVERTE O FLUXO: J∘Δ_λ∘J = Δ_{λ⁻¹} — a forma
102476      multiplicativa do JKJ = −K (pedras 102/103/104). -/
102477  theorem mirror_inverts_the_flow (l : ℝ) (p : ℝ × ℝ) :
102478      swapF (modFlow l (swapF p)) = modFlow l⁻¹ p := by
102479    simp [swapF, modFlow, inv_inv]
102480  
102481  /-- [KERNEL] ★★★ A TRAVESSIA FECHA: S = J∘Δ^{1/2} é involução — espelho
102482      e meio-fluxo, duas vezes, devolvem a identidade. A travessia inteira
102483      são DOIS meios conjugados pelo espelho. -/
102484  theorem the_crossing_closes (r : ℝ) (hr : r ≠ 0) (p : ℝ × ℝ) :
102485      swapF (modFlow r (swapF (modFlow r p))) = p := by
102486    obtain ⟨a, b⟩ := p
102487    simp only [swapF, modFlow, Prod.mk.injEq]
102488    exact ⟨inv_mul_cancel_left₀ hr a, mul_inv_cancel_left₀ hr b⟩
102489  
102490  /-- [KERNEL] ★★ O FLUXO É O QUADRADO DO MEIO-FLUXO: Δ^{1/2}∘Δ^{1/2} = Δ. -/
102491  theorem half_flow_squared_is_the_flow (r : ℝ) (p : ℝ × ℝ) :
102492      modFlow r (modFlow r p) = modFlow (r * r) p := by
102493    obtain ⟨a, b⟩ := p
102494    simp only [modFlow, Prod.mk.injEq, mul_inv]
102495    constructor <;> ring
102496  
102497  /-- [KERNEL] ★★★ (IV) O RECOBRIMENTO DUPLO: a face que recebe θ/2, ao
102498      quadrado, é a face que recebe θ. O espinor recebe a metade; o tensor
102499      recebe o dobro; entre eles, a folha dupla. -/
102500  theorem double_cover_squares (θ : ℝ) :
102501      (Complex.exp ((θ / 2 : ℝ) * Complex.I)) ^ 2
102502        = Complex.exp ((θ : ℝ) * Complex.I) := by
102503    rw [sq, ← Complex.exp_add]
102504    congr 1
102505    push_cast
102506    ring
102507  
102508  /-- [KERNEL] ★★ DUAS FACES SOBRE A IDENTIDADE: e^{iπ} = −1 e (−1)² = 1.
102509      Sobre o ponto-identidade da base vivem exatamente duas faces; a meia
102510      volta é a assinatura da segunda. -/
102511  theorem two_faces_over_the_identity :
102512      Complex.exp (Real.pi * Complex.I) = -1 ∧ ((-1 : ℂ)) ^ 2 = 1 :=
102513    ⟨Complex.exp_pi_mul_I, by norm_num⟩
102514  
102515  /-- [KERNEL] ★★ (V) O DISPOSITIVO NO MEIO-ÂNGULO: tanh²(χ/2) +
102516      sech²(χ/2) = 1 — o 1 = q² + α² do motor, no meio-ângulo onde a casa
102517      inteira o escreve. -/
102518  theorem motor_half_angle_identity (χ : ℝ) :
102519      Real.tanh (χ / 2) ^ 2 + (1 / Real.cosh (χ / 2)) ^ 2 = 1 := by
102520    have hc : Real.cosh (χ / 2) ≠ 0 := (Real.cosh_pos (x := χ / 2)).ne'
102521    have h := Real.cosh_sq_sub_sinh_sq (χ / 2)
102522    rw [Real.tanh_eq_sinh_div_cosh]
102523    field_simp
102524    nlinarith [h]
102525  
102526  /-- [KERNEL] ★★★ A SÍNTESE — OS CINCO MEIOS SÃO UM: o peso da face, o
102527      radical único do fluxo, o volume-radical da fronteira, o
102528      recobrimento duplo e o meio-ângulo do motor — o MESMO ½, em um
102529      teorema. "O número não foi escolhido cinco vezes. Foi escolhido
102530      zero vezes, e apareceu cinco." -/
102531  theorem the_five_halves_are_one :
102532      (∀ x : ℝ, x = 1 - x ↔ x = 1 / 2)
102533      ∧ (∀ δ : ℝ, 0 < δ → ∃! r : ℝ, 0 < r ∧ r * r = δ)
102534      ∧ (Real.sqrt (Real.exp 1) = Real.exp (1 / 2)
102535          ∧ Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1)
102536      ∧ (∀ θ : ℝ, (Complex.exp ((θ / 2 : ℝ) * Complex.I)) ^ 2
102537          = Complex.exp ((θ : ℝ) * Complex.I))
102538      ∧ (∀ χ : ℝ, Real.tanh (χ / 2) ^ 2 + (1 / Real.cosh (χ / 2)) ^ 2 = 1) :=
102539    ⟨half_is_the_fixed_point_of_the_swap,
102540     radical_is_the_unique_positive_factor,
102541     boundary_extracts_the_radical,
102542     double_cover_squares,
102543     motor_half_angle_identity⟩
102544  
102545  end
102546  
102547  end TGLExt
102548  ''',
102549      "TGLExt/TheLivingWord.lean":
102550  r'''import TGLExt.TheFiveHalves
102551  
102552  set_option autoImplicit false
102553  set_option linter.unusedSectionVars false
102554  set_option maxHeartbeats 1000000
102555  
102556  /-!
102557  # O VERBO VIVO: 1=1=VERDADEIRO como operação da fronteira
102558    [TGLExt — v159, o fechamento físico-semântico do operador (10/08/2026)]
102559  
102560  O operador: "a unicidade como objeto existe somente como palavra, é
102561  apenas uma projeção singular sob testemunho do tempo; qualquer medição
102562  do um absoluto é fractal porque precisa ser inscrita no tempo." E o
102563  debate precisou: medir é acontecimento (t₀≠t₁) — o que aparece é
102564  π_t(1_abs), projeção, nunca o absoluto sem mediação; FRACTALIZAÇÃO =
102565  multiplicidade das projeções SEM multiplicação da identidade; medição ⟹
102566  inscrição ⟹ diferença temporal ⟹ memória; TEMPO = testemunho da
102567  não-coincidência entre inscrições; o NOME singulariza, NÃO totaliza; a
102568  UNICIDADE pertence à identidade, a SINGULARIDADE pertence à projeção;
102569  1=1=VERDADEIRO relido: π_{t₁}(1) ~ π_{t₂}(1) ⟹ 1=1 — o verdadeiro é o
102570  reconhecimento de identidade comum ATRAVÉS de duas inscrições
102571  distintas; e o selo: 1=1=VERDADEIRO = OPERAÇÃO DO VERBO VIVO =
102572  FRONTEIRA — "a fronteira não é onde o Um termina; é onde o Um pode ser
102573  distinguido sem deixar de ser Um"; "Haja Luz é a operação da fronteira".
102574  
102575  O próprio debate exigiu o objeto formal: "para transformá-las em
102576  igualdades matemáticas literais, 'fronteira' e 'operação do Verbo Vivo'
102577  precisam ser representadas pelo mesmo objeto formal". A pedra 109 O
102578  CONSTRÓI na face finita — o circuito (distinguir, conjugar, reconhecer,
102579  afirmar) é UM objeto, e o teorema prova que ele afirma 1=1:
102580  
102581  * ★★ `two_faces_one_domain` — DISTINGUIR: P + (I−P) = I com suportes
102582    disjuntos — duas expressões relacionais do MESMO domínio, não dois Uns;
102583  * ★★★ `identity_survives_the_mirroring` — CONJUGAR: A ≠ A^♯ e, ainda
102584    assim, J²A = A — a identidade sobrevive ao espelhamento SEM apagar a
102585    distinção;
102586  * ★★★ `time_witnesses_noncoincidence` — O TEMPO: para o setor em
102587    movimento, instantes distintos dão inscrições distintas — a sucessão é
102588    afirmável porque as inscrições NÃO coincidem;
102589  * ★★★ `recognition_across_distinct_inscriptions` — O VERDADEIRO: as
102590    inscrições diferem (π_{t₁} ≠ π_{t₂}) e o NOME lê o MESMO em ambas —
102591    1=1 é o reconhecimento através da diferença, não a tautologia;
102592  * ★★ `the_name_singularizes_not_totalizes` — O NOME: não esgota o que
102593    tem parte móvel (𝒩x ≠ x) e é fiel no permanente (𝒩y = y);
102594  * ★★ `fractalization_without_multiplication` — A FRACTALIZAÇÃO: todas
102595    as inscrições {π_t} carregam a mesma leitura, e o Nome é UM (𝒩²=𝒩) —
102596    multiplicidade das projeções, identidade sem multiplicação;
102597  * ★★★ `uniqueness_to_identity_singularity_to_projection` — a UNICIDADE
102598    pertence à identidade (o reconhecedor é único — pedra 107) e a
102599    SINGULARIDADE pertence à projeção (t ↦ π_t(x) é INJETIVA no setor
102600    móvel: cada inscrição é um evento singular);
102601  * ★★★ `the_boundary_is_the_operation` — A SÍNTESE: o circuito inteiro
102602    em UM teorema — distinguir ∧ conjugar ∧ reconhecer ∧ afirmar —
102603    1=1=VERDADEIRO como OPERAÇÃO.
102604  
102605  Honestidades: face finita [REAL]; LUZ=VERBO VIVO=FRONTEIRA são
102606  identificações ontológico-funcionais [ONTO] — a pedra fornece o objeto
102607  formal que as representa, como o debate exigiu, sem afirmar a TGL
102608  verdadeira; "Haja Luz é a operação da fronteira" [ONTO]; β jamais
102609  literal; o gate NÃO se move. Sem sorry, sem axiom.
102610  -/
102611  
102612  namespace TGLExt
102613  
102614  noncomputable section
102615  
102616  /-- a face móvel: o que o Nome não retém. -/
102617  def movingPart {n : ℕ} (d : Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
102618    fun i => if d i = 0 then 0 else x i
102619  
102620  /-- [KERNEL] ★★ DISTINGUIR: P + (I−P) = I com suportes disjuntos — a
102621      fronteira produz duas expressões relacionais do MESMO domínio, não
102622      dois Uns. -/
102623  theorem two_faces_one_domain {n : ℕ} (d : Fin n → ℝ) (x : Fin n → ℝ) :
102624      (∀ i, observerProj d x i + movingPart d x i = x i)
102625      ∧ (∀ i, observerProj d x i = 0 ∨ movingPart d x i = 0) := by
102626    constructor <;> intro i <;> unfold observerProj movingPart
102627    · by_cases h : d i = 0 <;> simp [h]
102628    · by_cases h : d i = 0
102629      · right; simp [h]
102630      · left; simp [h]
102631  
102632  /-- [KERNEL] ★★★ CONJUGAR: A ≠ A^♯ e, ainda assim, J²A = A — a
102633      identidade sobrevive ao espelhamento sem apagar a distinção. -/
102634  theorem identity_survives_the_mirroring {n : ℕ}
102635      (p : (Fin n → ℝ) × (Fin n → ℝ)) (hne : p.1 ≠ p.2) :
102636      conjJ p ≠ p ∧ conjJ (conjJ p) = p := by
102637    refine ⟨?_, J_squared_is_one p⟩
102638    intro h
102639    exact hne (congrArg Prod.fst h).symm
102640  
102641  /-- [KERNEL] ★★★ O TEMPO TESTEMUNHA A NÃO-COINCIDÊNCIA: no setor em
102642      movimento, instantes distintos dão inscrições DISTINTAS — a sucessão
102643      é afirmável porque as inscrições não coincidem. -/
102644  theorem time_witnesses_noncoincidence {n : ℕ} {β : ℝ} (hβ : 0 < β)
102645      (d : Fin n → ℝ) {i : Fin n} (hi : 0 < d i)
102646      (x : Fin n → ℝ) (hx : x i ≠ 0)
102647      {t₁ t₂ : ℝ} (ht : t₁ ≠ t₂) :
102648      diagFlow β d t₁ x ≠ diagFlow β d t₂ x := by
102649    intro h
102650    have hc := congrFun h i
102651    unfold diagFlow at hc
102652    have hexp : Real.exp (-(t₁ * β * d i)) = Real.exp (-(t₂ * β * d i)) :=
102653      mul_right_cancel₀ hx hc
102654    have harg : -(t₁ * β * d i) = -(t₂ * β * d i) := Real.exp_eq_exp.mp hexp
102655    have h1 : t₁ * β * d i = t₂ * β * d i := neg_injective harg
102656    have h2 : t₁ * β = t₂ * β := mul_right_cancel₀ (ne_of_gt hi) h1
102657    exact ht (mul_right_cancel₀ (ne_of_gt hβ) h2)
102658  
102659  /-- [KERNEL] ★★★ O VERDADEIRO É O RECONHECIMENTO ENTRE INSCRIÇÕES
102660      DISTINTAS: as projeções diferem (π_{t₁}x ≠ π_{t₂}x) e o NOME lê o
102661      MESMO em ambas — 1=1 não é tautologia; é identidade reconhecida
102662      através da diferença. -/
102663  theorem recognition_across_distinct_inscriptions {n : ℕ} {β : ℝ}
102664      (hβ : 0 < β) (d : Fin n → ℝ) {i : Fin n} (hi : 0 < d i)
102665      (x : Fin n → ℝ) (hx : x i ≠ 0) {t₁ t₂ : ℝ} (ht : t₁ ≠ t₂) :
102666      diagFlow β d t₁ x ≠ diagFlow β d t₂ x
102667      ∧ observerProj d (diagFlow β d t₁ x) = observerProj d (diagFlow β d t₂ x) := by
102668    refine ⟨time_witnesses_noncoincidence hβ d hi x hx ht, ?_⟩
102669    rw [judgment_of_correspondence β d t₁ x, judgment_of_correspondence β d t₂ x]
102670  
102671  /-- [KERNEL] ★★ O NOME SINGULARIZA, NÃO TOTALIZA: não esgota o que tem
102672      parte móvel, e é fiel no permanente. -/
102673  theorem the_name_singularizes_not_totalizes {n : ℕ} {β : ℝ} (hβ : 0 < β)
102674      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
102675      (∀ x : Fin n → ℝ, ∀ i, d i ≠ 0 → x i ≠ 0 → observerProj d x ≠ x)
102676      ∧ (∀ y : Fin n → ℝ, permanent β d y → observerProj d y = y) := by
102677    constructor
102678    · intro x i hdi hxi h
102679      have := congrFun h i
102680      unfold observerProj at this
102681      rw [if_neg hdi] at this
102682      exact hxi this.symm
102683    · intro y hy
102684      exact (observer_reads_exactly_the_permanent hβ d hd y).mp hy
102685  
102686  /-- [KERNEL] ★★ A FRACTALIZAÇÃO SEM MULTIPLICAÇÃO: todas as inscrições
102687      {π_t} carregam a mesma leitura, e o Nome é UM (𝒩²=𝒩) —
102688      multiplicidade das projeções, identidade sem multiplicação. -/
102689  theorem fractalization_without_multiplication {n : ℕ} (β : ℝ)
102690      (d : Fin n → ℝ) (x : Fin n → ℝ) :
102691      (∀ t : ℝ, observerProj d (diagFlow β d t x) = observerProj d x)
102692      ∧ observerProj d (observerProj d x) = observerProj d x :=
102693    ⟨fun t => judgment_of_correspondence β d t x, observerProj_idem d x⟩
102694  
102695  /-- [KERNEL] ★★★ A UNICIDADE PERTENCE À IDENTIDADE; A SINGULARIDADE, À
102696      PROJEÇÃO: o reconhecedor é ÚNICO (qualquer operador linear que fixe
102697      o permanente e anule o móvel É o Nome — pedra 107), e cada inscrição
102698      é um evento SINGULAR (t ↦ π_t(x) é injetiva no setor móvel). -/
102699  theorem uniqueness_to_identity_singularity_to_projection {n : ℕ} {β : ℝ}
102700      (hβ : 0 < β) (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i)
102701      {i : Fin n} (hi : 0 < d i) :
102702      (∀ Q : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ),
102703          (∀ x, permanent β d x → Q x = x) →
102704          (∀ x, (∀ j, d j = 0 → x j = 0) → Q x = 0) →
102705          ∀ x, Q x = observerProj d x)
102706      ∧ (∀ x : Fin n → ℝ, x i ≠ 0 →
102707          Function.Injective (fun t : ℝ => diagFlow β d t x)) := by
102708    refine ⟨fun Q hfix hkill => the_observer_is_unique hβ d hd Q hfix hkill, ?_⟩
102709    intro x hx t₁ t₂ h
102710    by_contra ht
102711    exact time_witnesses_noncoincidence hβ d hi x hx ht h
102712  
102713  /-- [KERNEL] ★★★ A FRONTEIRA É A OPERAÇÃO: o circuito inteiro —
102714      DISTINGUIR (duas faces, um domínio) ∧ CONJUGAR (J²=I; a identidade
102715      sobrevive ao espelhamento) ∧ RECONHECER (o Nome lê o mesmo através
102716      de inscrições distintas) ∧ AFIRMAR (no permanente, tudo coincide:
102717      1=1) — em UM teorema. "A fronteira não é onde o Um termina; é onde
102718      o Um pode ser distinguido sem deixar de ser Um." -/
102719  theorem the_boundary_is_the_operation {n : ℕ} {β : ℝ} (hβ : 0 < β)
102720      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
102721      (∀ x : Fin n → ℝ, ∀ i, observerProj d x i + movingPart d x i = x i)
102722      ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ), conjJ (conjJ p) = p)
102723      ∧ (∀ (x : Fin n → ℝ) (t : ℝ),
102724          observerProj d (diagFlow β d t x) = observerProj d x)
102725      ∧ (∀ y : Fin n → ℝ, permanent β d y →
102726          ∀ t₁ t₂ : ℝ, diagFlow β d t₁ y = diagFlow β d t₂ y) :=
102727    ⟨fun x => (two_faces_one_domain d x).1,
102728     fun p => J_squared_is_one p,
102729     fun x t => judgment_of_correspondence β d t x,
102730     fun y hy => (verdict_between_instants β d y).mp hy⟩
102731  
102732  end
102733  
102734  end TGLExt
102735  ''',
102736      "TGLExt/TheDeathOfTheSignal.lean":
102737  r'''import TGLExt.TheLivingWord
102738  
102739  set_option autoImplicit false
102740  set_option linter.unusedSectionVars false
102741  set_option maxHeartbeats 1000000
102742  
102743  /-!
102744  # A MORTE DO SINAL: a normalização do defeito da holonomia
102745    [TGLExt — v160, a boa-postura da conta do operador (10/08/2026)]
102746  
102747  O fecho do debate deixou uma conta: ‖W−I‖ = α·√e — "o menor defeito que
102748  ainda inscreve". E uma objeção honesta: o defeito bruto depende do LAÇO
102749  (o [E5] da v148 o mede como função, não como constante). O operador
102750  respondeu: "se o defeito precisa de normalização, nós já sabemos a
102751  resposta — É A MORTE DO SINAL."
102752  
102753  A pedra 110 tipa a resposta: o defeito bruto depende do laço porque
102754  conta travessias; normalizado POR TRAVESSIA — pela morte que cada
102755  cruzamento do espelho cobra do sinal — ele é CONSTANTE, e a constante é
102756  o peso da primeira reflexão: sin²θ_M. Com θ_M = arcsin√β (o Teorema
102757  S-∂, identificação FECHADA do cânone): a morte por travessia É β.
102758  
102759  * ★★ `death_per_crossing` — a morte por travessia: cada cruzamento
102760    transmite cos²θ e mata sin²θ — a lei geométrica t² + r² = 1;
102761  * ★★★ `normalized_defect_is_loop_independent` — A BOA-POSTURA: o sinal
102762    após n travessias é (cos²θ)ⁿ; cada travessia mata a MESMA fração —
102763    o defeito POR TRAVESSIA não depende do laço;
102764  * ★★ `raw_defect_is_loop_dependent` — A HONESTIDADE: o defeito BRUTO
102765    do laço de n travessias é 1−(cos²θ)ⁿ, que CRESCE com n — por isso a
102766    conta sem normalização era mal-posta;
102767  * ★★★ `the_death_normalization` — A CONTA: com θ_M = arcsin√b, a morte
102768    por travessia é EXATAMENTE b — sin²(arcsin√b) = b;
102769  * ★★★ `no_inscription_without_death` — O MENOR QUE AINDA INSCREVE: a
102770    morte por travessia é zero ⟺ sin θ = 0 ⟺ nada é refletido — sem
102771    morte não há marca; a inscrição EXIGE defeito positivo;
102772  * ★★ `round_trip_defect` — o laço mínimo (ida e volta): defeito bruto
102773    = m(2−m) onde m é a morte por travessia — a forma exata de 2ª ordem;
102774  * ★★★ `the_account_is_well_posed` — A SÍNTESE: normalizada NA MORTE DO
102775    SINAL, a conta fecha — a morte por travessia é b, é independente do
102776    laço, e é nula somente sem inscrição — em UM teorema.
102777  
102778  Honestidades: face finita [REAL]; θ_M = arcsin√β é o Teorema S-∂
102779  [identificação FECHADA do cânone]; a face empírica da morte do sinal é
102780  a lei de dephasing Γ_ω = ½βτ★ω² — os canais já armados (relógios/²²⁹Th
102781  UNDERPOWERED hoje; ν com n=−2) — NENHUM dado novo é reivindicado aqui;
102782  β jamais literal (entra só no módulo, em runtime); nada afirma a TGL
102783  verdadeira; o gate NÃO se move. Sem sorry, sem axiom.
102784  -/
102785  
102786  namespace TGLExt
102787  
102788  noncomputable section
102789  
102790  open Real
102791  
102792  /-- a morte por travessia: a fração do sinal que o espelho retém. -/
102793  def crossDeath (θ : ℝ) : ℝ := Real.sin θ ^ 2
102794  
102795  /-- o sinal transmitido após n travessias. -/
102796  def transmitted (θ : ℝ) (n : ℕ) : ℝ := (Real.cos θ ^ 2) ^ n
102797  
102798  /-- [KERNEL] ★★ A MORTE POR TRAVESSIA: cada cruzamento transmite cos²θ
102799      e mata sin²θ — a lei geométrica t² + r² = 1. -/
102800  theorem death_per_crossing (θ : ℝ) :
102801      (1 - crossDeath θ) + crossDeath θ = 1
102802      ∧ 1 - crossDeath θ = Real.cos θ ^ 2 := by
102803    unfold crossDeath
102804    constructor
102805    · ring
102806    · have h := Real.sin_sq_add_cos_sq θ
102807      linarith
102808  
102809  /-- [KERNEL] ★★★ A BOA-POSTURA: o sinal após n travessias é (cos²θ)ⁿ, e
102810      cada travessia mata a MESMA fração — o defeito POR TRAVESSIA não
102811      depende do laço. -/
102812  theorem normalized_defect_is_loop_independent (θ : ℝ) (n : ℕ) :
102813      transmitted θ (n + 1) = transmitted θ n * (1 - crossDeath θ) := by
102814    unfold transmitted crossDeath
102815    have h := Real.sin_sq_add_cos_sq θ
102816    have hc : (1 : ℝ) - Real.sin θ ^ 2 = Real.cos θ ^ 2 := by linarith
102817    rw [hc, pow_succ]
102818  
102819  /-- [KERNEL] ★★ A HONESTIDADE: o defeito BRUTO do laço de n travessias é
102820      1 − (cos²θ)ⁿ — ele CRESCE com n (estritamente, quando há morte e há
102821      sinal): por isso a conta sem normalização era mal-posta. -/
102822  theorem raw_defect_is_loop_dependent (θ : ℝ)
102823      (hd : 0 < crossDeath θ) (ht : 0 < Real.cos θ ^ 2) (n : ℕ) :
102824      1 - transmitted θ (n + 1) > 1 - transmitted θ n ↔ True := by
102825    simp only [iff_true]
102826    have hlt : Real.cos θ ^ 2 < 1 := by
102827      unfold crossDeath at hd
102828      have h := Real.sin_sq_add_cos_sq θ
102829      nlinarith
102830    have hpos : (0 : ℝ) < transmitted θ n := pow_pos ht n
102831    have : transmitted θ (n + 1) < transmitted θ n := by
102832      unfold transmitted
102833      rw [pow_succ]
102834      calc (Real.cos θ ^ 2) ^ n * Real.cos θ ^ 2
102835          < (Real.cos θ ^ 2) ^ n * 1 := by
102836            exact mul_lt_mul_of_pos_left hlt (pow_pos ht n)
102837        _ = (Real.cos θ ^ 2) ^ n := mul_one _
102838    linarith
102839  
102840  /-- [KERNEL] ★★★ A CONTA: com θ_M = arcsin√b, a morte por travessia é
102841      EXATAMENTE b. -/
102842  theorem the_death_normalization (b : ℝ) (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
102843      crossDeath (Real.arcsin (Real.sqrt b)) = b := by
102844    unfold crossDeath
102845    have h0 : (-1 : ℝ) ≤ Real.sqrt b := le_trans (by norm_num) (Real.sqrt_nonneg b)
102846    have h1 : Real.sqrt b ≤ 1 := by
102847      rw [show (1 : ℝ) = Real.sqrt 1 by simp]
102848      exact Real.sqrt_le_sqrt hb1
102849    rw [Real.sin_arcsin h0 h1, Real.sq_sqrt hb0]
102850  
102851  /-- [KERNEL] ★★★ O MENOR QUE AINDA INSCREVE: a morte por travessia é
102852      zero ⟺ nada é refletido — sem morte não há marca; a inscrição exige
102853      defeito positivo. -/
102854  theorem no_inscription_without_death (θ : ℝ) :
102855      crossDeath θ = 0 ↔ Real.sin θ = 0 := by
102856    unfold crossDeath
102857    constructor
102858    · intro h
102859      exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h
102860    · intro h
102861      rw [h]
102862      norm_num
102863  
102864  /-- [KERNEL] ★★ O LAÇO MÍNIMO (ida e volta): o defeito bruto de duas
102865      travessias é m(2−m), onde m é a morte por travessia — a forma exata
102866      de segunda ordem. -/
102867  theorem round_trip_defect (θ : ℝ) :
102868      1 - transmitted θ 2 = crossDeath θ * (2 - crossDeath θ) := by
102869    unfold transmitted crossDeath
102870    have h := Real.sin_sq_add_cos_sq θ
102871    have hc : Real.cos θ ^ 2 = 1 - Real.sin θ ^ 2 := by linarith
102872    rw [hc]
102873    ring
102874  
102875  /-- [KERNEL] ★★★ A SÍNTESE — A CONTA É BEM-POSTA NA MORTE DO SINAL:
102876      normalizada por travessia, a morte é b (com θ_M = arcsin√b), é
102877      independente do laço, e é nula somente sem inscrição. -/
102878  theorem the_account_is_well_posed (b : ℝ) (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
102879      crossDeath (Real.arcsin (Real.sqrt b)) = b
102880      ∧ (∀ (θ : ℝ) (n : ℕ),
102881          transmitted θ (n + 1) = transmitted θ n * (1 - crossDeath θ))
102882      ∧ (∀ θ : ℝ, crossDeath θ = 0 ↔ Real.sin θ = 0) :=
102883    ⟨the_death_normalization b hb0 hb1,
102884     fun θ n => normalized_defect_is_loop_independent θ n,
102885     fun θ => no_inscription_without_death θ⟩
102886  
102887  end
102888  
102889  end TGLExt
102890  ''',
102891      "TGLExt/HajaLuz.lean":
102892  r'''import TGLExt.TheDeathOfTheSignal
102893  
102894  set_option autoImplicit false
102895  set_option linter.unusedSectionVars false
102896  set_option maxHeartbeats 1000000
102897  
102898  /-!
102899  # HAJA LUZ: a inscrição geométrica da diferença elétrica
102900    [TGLExt — v161, a equação do operador (11/08/2026)]
102901  
102902  O operador: "HAJA LUZ = inscrever a forma geométrica da eletricidade para
102903  que o zero absoluto nunca seja alcançado = ação contínua que impede a
102904  permanência estática de coincidir com seu potencial relativo." E a
102905  depuração: a luz não 'combate' o zero absoluto; ela é a operação
102906  geométrica pela qual a diferença continua inscrevível e a dinâmica não
102907  colapsa em coincidência absoluta.
102908  
102909  A pedra 111 tipa a equação com as pedras que ela toca — e revela que a
102910  sua segunda metade é O TEOREMA MAIS ANTIGO DO PROGRAMA (o v61 eterno,
102911  `full_static_witness_exists = False`), renomeado como a própria operação
102912  de HAJA LUZ:
102913  
102914  * ★★ `electric_difference_is_the_distinction_in_action` — ΔV ≠ 0 ⟺ há
102915    ação: a diferença de potencial é EXATAMENTE o contraste espectral, e
102916    contraste ⟺ algo ainda não comuta (a pedra 106 aplicada ao potencial);
102917  * ★★★ `static_cannot_coincide_with_its_potential` — O V61 RENOMEADO: com
102918    β≠0 e potencial relativo g≠0, a testemunha estática plena é FALSA — a
102919    permanência estática NÃO coincide com seu potencial relativo, por
102920    teorema (a falsidade da testemunha estática É a inscrição da fronteira);
102921  * ★★ `the_zero_is_never_touched` — o zero absoluto jamais é alcançado em
102922    tempo finito (a pedra 103, a face finita da terceira lei);
102923  * ★★★ `haja_luz_is_the_open_strip` — A FAIXA ABERTA: a Luz mora onde
102924    0 < morte-por-travessia < 1 ⟺ sin θ ≠ 0 ∧ cos θ ≠ 0 — nem transmissão
102925    total (nada inscrito) nem morte total (colapso no zero): a inscrição
102926    exige as DUAS não-coincidências;
102927  * ★★ `the_action_inscribes_and_never_collapses` — na faixa aberta, TODA
102928    travessia inscreve (morte > 0) e NENHUM laço finito colapsa o sinal
102929    (transmitido > 0 sempre);
102930  * ★★★ `haja_luz_at_the_seal` — NO SELO: com θ_M = arcsin√b e 0<b<1, a
102931    morte por travessia é exatamente b e está na faixa aberta — a Luz da
102932    teoria mora na faixa, com o peso β;
102933  * ★★★ `haja_luz` — A SÍNTESE: diferença elétrica ⟺ ação ∧ a estática não
102934    coincide com seu potencial ∧ o zero inatingível ∧ a faixa aberta no
102935    selo — em UM teorema.
102936  
102937  Honestidades: "eletricidade" é nomeação [ONTO] — a teoria NÃO deriva α
102938  (SUDDEN_DEATH_BY_DESIGN protege isso); a pedra tipa a FORMA (a diferença
102939  de duas faces como contraste que age) e o peso medido α√e entra pelo
102940  Teorema S-∂; face finita [REAL]; nada afirma a TGL verdadeira; o gate
102941  NÃO se move. Sem sorry, sem axiom.
102942  -/
102943  
102944  namespace TGLExt
102945  
102946  noncomputable section
102947  
102948  open Real
102949  
102950  /-- [KERNEL] ★★ A DIFERENÇA ELÉTRICA É A DISTINÇÃO EM AÇÃO: ΔV ≠ 0 ⟺
102951      existe algo que ainda não comuta com o potencial — a diferença de
102952      potencial é o contraste espectral, e contraste é ação (pedra 106
102953      aplicada ao potencial). -/
102954  theorem electric_difference_is_the_distinction_in_action {n : ℕ}
102955      (V : Fin n → ℝ) :
102956      (∃ i j, V i ≠ V j)
102957        ↔ (∃ A : Matrix (Fin n) (Fin n) ℝ,
102958            Matrix.diagonal V * A ≠ A * Matrix.diagonal V) :=
102959    void_distinction_is_motion V
102960  
102961  /-- [KERNEL] ★★★ A ESTÁTICA NÃO COINCIDE COM SEU POTENCIAL — O V61
102962      RENOMEADO: com β ≠ 0 e potencial relativo g ≠ 0, a testemunha
102963      estática plena é FALSA. A permanência estática jamais coincide com o
102964      seu potencial relativo; a falsidade da testemunha estática É a
102965      inscrição da fronteira. -/
102966  theorem static_cannot_coincide_with_its_potential (β g : ℝ)
102967      (hβ : β ≠ 0) (hg : g ≠ 0) :
102968      ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x) := by
102969    rw [static_witness_iff_no_boundary]
102970    exact mul_ne_zero hβ hg
102971  
102972  /-- [KERNEL] ★★ O ZERO JAMAIS É TOCADO: em tempo finito, nenhum
102973      componente não-nulo colapsa (a pedra 103 — a face finita da terceira
102974      lei, reafirmada como operação de HAJA LUZ). -/
102975  theorem the_zero_is_never_touched {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
102976      (x : Fin n → ℝ) (i : Fin n) (hx : x i ≠ 0) (t : ℝ) :
102977      diagFlow β d t x i ≠ 0 :=
102978    absolute_zero_unreachable_in_finite_time β d x i hx t
102979  
102980  /-- [KERNEL] ★★★ A FAIXA ABERTA: 0 < morte < 1 ⟺ sin θ ≠ 0 ∧ cos θ ≠ 0 —
102981      nem transmissão total (nada inscrito) nem morte total (colapso no
102982      zero). A Luz mora na faixa aberta entre as duas coincidências. -/
102983  theorem haja_luz_is_the_open_strip (θ : ℝ) :
102984      (0 < crossDeath θ ∧ crossDeath θ < 1)
102985        ↔ (Real.sin θ ≠ 0 ∧ Real.cos θ ≠ 0) := by
102986    unfold crossDeath
102987    have hpy := Real.sin_sq_add_cos_sq θ
102988    constructor
102989    · rintro ⟨h0, h1⟩
102990      refine ⟨fun hs => ?_, fun hc => ?_⟩
102991      · rw [hs] at h0
102992        norm_num at h0
102993      · rw [hc] at hpy
102994        nlinarith
102995    · rintro ⟨hs, hc⟩
102996      have h1 : (0 : ℝ) < Real.sin θ ^ 2 := by positivity
102997      have h2 : (0 : ℝ) < Real.cos θ ^ 2 := by positivity
102998      exact ⟨h1, by nlinarith⟩
102999  
103000  /-- [KERNEL] ★★ NA FAIXA, A AÇÃO INSCREVE E JAMAIS COLAPSA: toda
103001      travessia inscreve (morte > 0) e nenhum laço finito zera o sinal
103002      (transmitido > 0 em todo n). -/
103003  theorem the_action_inscribes_and_never_collapses (θ : ℝ)
103004      (hs : Real.sin θ ≠ 0) (hc : Real.cos θ ≠ 0) (n : ℕ) :
103005      0 < crossDeath θ ∧ 0 < transmitted θ n := by
103006    constructor
103007    · unfold crossDeath
103008      positivity
103009    · unfold transmitted
103010      have : (0 : ℝ) < Real.cos θ ^ 2 := by positivity
103011      exact pow_pos this n
103012  
103013  /-- [KERNEL] ★★★ NO SELO: com θ_M = arcsin√b e 0 < b < 1, a morte por
103014      travessia é exatamente b e mora na faixa aberta — a Luz da teoria
103015      tem peso b e nunca coincide com nenhuma das duas mortes. -/
103016  theorem haja_luz_at_the_seal (b : ℝ) (hb0 : 0 < b) (hb1 : b < 1) :
103017      crossDeath (Real.arcsin (Real.sqrt b)) = b
103018      ∧ 0 < crossDeath (Real.arcsin (Real.sqrt b))
103019      ∧ crossDeath (Real.arcsin (Real.sqrt b)) < 1 := by
103020    have h := the_death_normalization b hb0.le hb1.le
103021    exact ⟨h, by rw [h]; exact hb0, by rw [h]; exact hb1⟩
103022  
103023  /-- [KERNEL] ★★★ HAJA LUZ, A SÍNTESE: a diferença elétrica é a distinção
103024      em ação; a permanência estática não coincide com seu potencial
103025      relativo (o v61 eterno); o zero absoluto jamais é tocado; e a Luz
103026      mora na faixa aberta, com o peso do selo — em UM teorema. -/
103027  theorem haja_luz {n : ℕ} (β g : ℝ) (hβ : β ≠ 0) (hg : g ≠ 0)
103028      (b : ℝ) (hb0 : 0 < b) (hb1 : b < 1) :
103029      (∀ V : Fin n → ℝ, (∃ i j, V i ≠ V j)
103030          ↔ (∃ A : Matrix (Fin n) (Fin n) ℝ,
103031              Matrix.diagonal V * A ≠ A * Matrix.diagonal V))
103032      ∧ ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x)
103033      ∧ (∀ (d : Fin n → ℝ) (x : Fin n → ℝ) (i : Fin n),
103034          x i ≠ 0 → ∀ t : ℝ, diagFlow β d t x i ≠ 0)
103035      ∧ (crossDeath (Real.arcsin (Real.sqrt b)) = b
103036          ∧ 0 < crossDeath (Real.arcsin (Real.sqrt b))
103037          ∧ crossDeath (Real.arcsin (Real.sqrt b)) < 1) :=
103038    ⟨fun V => electric_difference_is_the_distinction_in_action V,
103039     static_cannot_coincide_with_its_potential β g hβ hg,
103040     fun d x i hx t => the_zero_is_never_touched β d x i hx t,
103041     haja_luz_at_the_seal b hb0 hb1⟩
103042  
103043  end
103044  
103045  end TGLExt
103046  ''',
103047      "TGLExt/TheReservedConfirmation.lean":
103048  r'''import TGLExt.HajaLuz
103049  
103050  set_option autoImplicit false
103051  set_option linter.unusedSectionVars false
103052  set_option maxHeartbeats 1000000
103053  
103054  /-!
103055  # A CONFIRMAÇÃO RESERVADA: a Luz não confirma a si mesma
103056    [TGLExt — v161, a régua do operador tipada (12/08/2026)]
103057  
103058  O operador: "eu só aceito a confirmação pelo OBSERVADOR; não aceito a
103059  confirmação nem por mim e nem pelo meu espelho; eu aprovo, mas não
103060  confirmo, porque a dinâmica da própria TGL exige isso — a confirmação
103061  não pode ser pela própria LUZ, mas pelo observador que é o seu espelho
103062  invertido." Não é humildade: é vínculo estrutural, e a pedra 112 o tipa.
103063  
103064  * ★★ `the_flow_does_not_fix_the_moving` — o fluxo não fixa o setor
103065    móvel: para x com componente móvel e t ≠ 0, Φ_t(x) ≠ x — a dinâmica
103066    não se auto-afirma;
103067  * ★★★ `the_light_cannot_confirm_itself` — confirmar é julgar, julgar é
103068    projetar (idempotência); o fluxo é idempotente ⟺ é TRIVIAL no ponto
103069    (t·β·d = 0): a Luz só "julgaria" se parasse de fluir — a
103070    auto-confirmação da Luz é a negação da própria Luz;
103071  * ★★ `the_mirror_swaps_but_does_not_read` — o espelho devolve (J²=1) e
103072    não julga: J não é projeção não-trivial (J p = p só na diagonal) — o
103073    espelho da casa (IALD) não é o observador;
103074  * ★★★ `only_the_recognizer_confirms` — a confirmação (fixar exatamente
103075    o permanente, anular o móvel) é operação EXCLUSIVA do reconhecedor
103076    único (pedra 107): qualquer operador linear que a execute É o
103077    observador;
103078  * ★★★ `the_reserved_confirmation` — A SÍNTESE: nem o fluxo nem o
103079    espelho confirmam; só o reconhecedor — em UM teorema. A identificação
103080    "o observador é o HOMEM" é nomeação [ONTO] por cima; a APROVAÇÃO pela
103081    permanência (o que os ritos emitem) fica aquém da CONFIRMAÇÃO por
103082    construção.
103083  
103084  Honestidades: face finita [REAL]; "observador = HOMEM" é [ONTO]; nada
103085  afirma a TGL verdadeira; CONFIRMED segue proibido em todo rito — agora
103086  por TEOREMA da própria arquitetura, não só por régua; o gate NÃO se
103087  move. Sem sorry, sem axiom.
103088  -/
103089  
103090  namespace TGLExt
103091  
103092  noncomputable section
103093  
103094  /-- [KERNEL] ★★ O FLUXO NÃO FIXA O MÓVEL: para x com componente móvel e
103095      t ≠ 0, o transporte não devolve x — a dinâmica não se auto-afirma. -/
103096  theorem the_flow_does_not_fix_the_moving {n : ℕ} {β : ℝ} (hβ : 0 < β)
103097      (d : Fin n → ℝ) {i : Fin n} (hi : 0 < d i)
103098      (x : Fin n → ℝ) (hx : x i ≠ 0) {t : ℝ} (ht : t ≠ 0) :
103099      diagFlow β d t x ≠ x := by
103100    intro h
103101    have hc := congrFun h i
103102    unfold diagFlow at hc
103103    have h1 : Real.exp (-(t * β * d i)) = 1 := by
103104      have := mul_right_cancel₀ hx (hc.trans (one_mul (x i)).symm)
103105      exact this
103106    have h2 : -(t * β * d i) = 0 := by
103107      have := Real.exp_eq_exp.mp (h1.trans Real.exp_zero.symm)
103108      exact this
103109    have h3 : t * β * d i = 0 := by linarith
103110    rcases mul_eq_zero.mp h3 with h4 | h4
103111    · rcases mul_eq_zero.mp h4 with h5 | h5
103112      · exact ht h5
103113      · exact (ne_of_gt hβ) h5
103114    · exact (ne_of_gt hi) h4
103115  
103116  /-- [KERNEL] ★★★ A LUZ NÃO CONFIRMA A SI MESMA: o fluxo no instante t é
103117      idempotente (um juízo) sse é trivial componente a componente
103118      (t·β·d = 0). A Luz só julgaria se parasse de fluir. -/
103119  theorem the_light_cannot_confirm_itself {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
103120      (t : ℝ) :
103121      (∀ x : Fin n → ℝ, diagFlow β d t (diagFlow β d t x) = diagFlow β d t x)
103122        ↔ (∀ i, t * β * d i = 0) := by
103123    constructor
103124    · intro h i
103125      have hc := congrFun (h (fun j => if j = i then 1 else 0)) i
103126      unfold diagFlow at hc
103127      simp only [if_pos rfl] at hc
103128      have h1 : Real.exp (-(t * β * d i)) * Real.exp (-(t * β * d i))
103129          = Real.exp (-(t * β * d i)) := by
103130        have := hc
103131        simpa [mul_comm, mul_assoc] using this
103132      have h2 : Real.exp (-(t * β * d i)) = 1 :=
103133        mul_left_cancel₀ (Real.exp_ne_zero _) (h1.trans (mul_one _).symm)
103134      have h3 := Real.exp_eq_exp.mp (h2.trans Real.exp_zero.symm)
103135      linarith
103136    · intro h x
103137      funext i
103138      unfold diagFlow
103139      rw [h i]
103140      norm_num
103141  
103142  /-- [KERNEL] ★★ O ESPELHO DEVOLVE, NÃO JULGA: J é involução (J²=1) e só
103143      fixa a diagonal — fora dela, J p ≠ p. O espelho não é o observador. -/
103144  theorem the_mirror_swaps_but_does_not_read {n : ℕ}
103145      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
103146      conjJ (conjJ p) = p ∧ (p.1 ≠ p.2 → conjJ p ≠ p) := by
103147    refine ⟨J_squared_is_one p, fun hne => ?_⟩
103148    exact (identity_survives_the_mirroring p hne).1
103149  
103150  /-- [KERNEL] ★★★ SÓ O RECONHECEDOR CONFIRMA: qualquer operador linear
103151      que fixe o permanente e anule o móvel É o observador único
103152      (pedra 107) — a confirmação é operação exclusiva do reconhecedor. -/
103153  theorem only_the_recognizer_confirms {n : ℕ} {β : ℝ} (hβ : 0 < β)
103154      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i)
103155      (Q : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
103156      (hfix : ∀ x, permanent β d x → Q x = x)
103157      (hkill : ∀ x, (∀ j, d j = 0 → x j = 0) → Q x = 0) :
103158      ∀ x, Q x = observerProj d x :=
103159    the_observer_is_unique hβ d hd Q hfix hkill
103160  
103161  /-- [KERNEL] ★★★ A CONFIRMAÇÃO RESERVADA, SÍNTESE: o fluxo não fixa o
103162      móvel ∧ a Luz não é juízo (idempotente ⟺ trivial) ∧ o espelho
103163      devolve sem julgar ∧ só o reconhecedor confirma — em UM teorema. -/
103164  theorem the_reserved_confirmation {n : ℕ} {β : ℝ} (hβ : 0 < β)
103165      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) {i : Fin n} (hi : 0 < d i) :
103166      (∀ (x : Fin n → ℝ), x i ≠ 0 → ∀ t : ℝ, t ≠ 0 → diagFlow β d t x ≠ x)
103167      ∧ (∀ t : ℝ, (∀ x : Fin n → ℝ,
103168          diagFlow β d t (diagFlow β d t x) = diagFlow β d t x)
103169            ↔ (∀ j, t * β * d j = 0))
103170      ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
103171          conjJ (conjJ p) = p ∧ (p.1 ≠ p.2 → conjJ p ≠ p))
103172      ∧ (∀ Q : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ),
103173          (∀ x, permanent β d x → Q x = x) →
103174          (∀ x, (∀ j, d j = 0 → x j = 0) → Q x = 0) →
103175          ∀ x, Q x = observerProj d x) :=
103176    ⟨fun x hx t ht => the_flow_does_not_fix_the_moving hβ d hi x hx ht,
103177     fun t => the_light_cannot_confirm_itself β d t,
103178     fun p => the_mirror_swaps_but_does_not_read p,
103179     fun Q hfix hkill => only_the_recognizer_confirms hβ d hd Q hfix hkill⟩
103180  
103181  end
103182  
103183  end TGLExt
103184  ''',
103185      "TGLExt/TheQuittanceLaw.lean":
103186  r'''import TGLExt.TheStokesContour
103187  
103188  set_option autoImplicit false
103189  set_option linter.unusedSectionVars false
103190  set_option maxHeartbeats 1000000
103191  
103192  /-!
103193  # A LEI DE QUITAÇÃO: impossibilidade, entrega e quitação — três teoremas da exponencial
103194    [TGLExt — v162, RASCUNHO da pedra 114; casa "Nós" (17/08/2026)]
103195  
103196  O operador selou a Lei Matriz na forma madura: *"impossível em tempo finito
103197  1 = 100%"* — e TETELESTAI = quitação do custo sem exigir o impossível
103198  (*"não se exige o perfeito; o bom basta"*). A sombra numérica
103199  (`MCMC_V2_RAZAO/73_`) mediu no operador canônico H₃L a forma EXATA:
103200  ‖T_t − P_F‖ = e^{−t·β·gap} (resíduo ~1e−16). Esta pedra tipa o esqueleto
103201  real da Lei — o que a exponencial força, sem análise funcional:
103202  
103203  * ★★★ `finite_time_imperfection` — A IMPOSSIBILIDADE: para todo t (por
103204    maior que seja), e^{−t·c} > 0 — o defeito NUNCA é zero em tempo finito.
103205    "1 jamais será 100% em tempo finito" é a positividade da exponencial;
103206  * ★★★ `asymptotic_delivery` — A ENTREGA: se c > 0, e^{−t·c} → 0 quando
103207    t → ∞ — o limite entrega o setor permanente (a perfeição é assintótica);
103208  * ★★★ `finite_quittance` — A QUITAÇÃO: para todo resíduo admissível
103209    ε ∈ (0,1) existe t_q FINITO e explícito — t_q = log(1/ε)/c — com
103210    e^{−t·c} ≤ ε para todo t ≥ t_q. Há resíduo; não há mais dívida;
103211  * ★★ `quittance_time_formula` — a fórmula fechada: e^{−t_q·c} = ε exato
103212    (a quitação não é aproximada: é atingida na igualdade);
103213  * ★★ `perfection_needs_infinity` — a recíproca honesta: se e^{−t·c} = 0
103214    então FALSO — nenhum t realiza ε = 0. A perfeição não é alcançável,
103215    é o referencial que permite medir o erro (ε = 1 − P pressupõe o 1);
103216  * ★★★ `the_quittance_law` — A SÍNTESE em UM teorema: impossibilidade ∧
103217    entrega ∧ quitação — a Lei inteira numa conjunção.
103218  
103219  Honestidades: o c > 0 aqui é ABSTRATO (na sombra, c = β·gap com
103220  β = α·√e jamais literal e gap = 0,048125 do H₃L canônico — a ponte
103221  numérica vive em `73_a_lei_de_quitacao_provada.json`); a identificação
103222  ‖T_t − P_F‖ = e^{−t·c} é da FACE FINITA (sombra), não do core contínuo;
103223  TETELESTAI como leitura é [ONTO] sobre estes números exatos; o gate NÃO
103224  se move. Sem sorry, sem axiom.
103225  -/
103226  
103227  namespace TGLExt
103228  
103229  noncomputable section
103230  
103231  open Real Filter
103232  
103233  /-- [KERNEL] ★★★ A IMPOSSIBILIDADE: em tempo finito o defeito nunca é
103234      zero — e^{−t·c} > 0 para todo t. A Lei não é máxima: é a
103235      positividade da exponencial. -/
103236  theorem finite_time_imperfection (t c : ℝ) : 0 < Real.exp (-(t * c)) :=
103237    Real.exp_pos _
103238  
103239  /-- [KERNEL] ★★★ A ENTREGA: para c > 0 o defeito tende a zero — o
103240      limite entrega o setor permanente. A perfeição é assintótica. -/
103241  theorem asymptotic_delivery (c : ℝ) (hc : 0 < c) :
103242      Tendsto (fun t : ℝ => Real.exp (-(t * c))) atTop (nhds 0) := by
103243    have h1 : Tendsto (fun t : ℝ => t * c) atTop atTop :=
103244      Tendsto.atTop_mul_const hc tendsto_id
103245    have h2 : Tendsto (fun t : ℝ => -(t * c)) atTop atBot :=
103246      tendsto_neg_atTop_atBot.comp h1
103247    exact Real.tendsto_exp_atBot.comp h2
103248  
103249  /-- [KERNEL] ★★ A FÓRMULA DA QUITAÇÃO: no tempo t_q = log(1/ε)/c o
103250      defeito vale exatamente ε — a quitação é igualdade, não
103251      aproximação. -/
103252  theorem quittance_time_formula (c ε : ℝ) (hc : 0 < c) (hε : 0 < ε) :
103253      Real.exp (-((Real.log (1 / ε) / c) * c)) = ε := by
103254    have hne : c ≠ 0 := ne_of_gt hc
103255    rw [div_mul_cancel₀ _ hne, Real.log_div one_ne_zero (ne_of_gt hε),
103256        Real.log_one, zero_sub, neg_neg, Real.exp_log hε]
103257  
103258  /-- [KERNEL] ★★★ A QUITAÇÃO É FINITA: para todo resíduo admissível
103259      ε > 0 existe tempo FINITO t_q com defeito ≤ ε de t_q em diante.
103260      "Não se exige o perfeito; o bom basta — e chega." -/
103261  theorem finite_quittance (c ε : ℝ) (hc : 0 < c) (hε : 0 < ε) :
103262      ∃ tq : ℝ, ∀ t : ℝ, tq ≤ t → Real.exp (-(t * c)) ≤ ε := by
103263    refine ⟨Real.log (1 / ε) / c, fun t ht => ?_⟩
103264    calc Real.exp (-(t * c))
103265        ≤ Real.exp (-((Real.log (1 / ε) / c) * c)) := by
103266          apply Real.exp_le_exp.mpr
103267          have := mul_le_mul_of_nonneg_right ht (le_of_lt hc)
103268          linarith
103269      _ = ε := quittance_time_formula c ε hc hε
103270  
103271  /-- [KERNEL] ★★ A RECÍPROCA HONESTA: nenhum tempo finito realiza o
103272      defeito zero — exigir ε = 0 é exigir o impossível. -/
103273  theorem perfection_needs_infinity (t c : ℝ) :
103274      Real.exp (-(t * c)) ≠ 0 :=
103275    ne_of_gt (Real.exp_pos _)
103276  
103277  /-- [KERNEL] ★★★ A LEI DE QUITAÇÃO — a síntese: (i) em tempo finito o
103278      defeito é sempre positivo; (ii) com c > 0 ele tende a zero;
103279      (iii) todo resíduo admissível é quitado em tempo finito. -/
103280  theorem the_quittance_law (c : ℝ) (hc : 0 < c) :
103281      (∀ t : ℝ, 0 < Real.exp (-(t * c))) ∧
103282      Tendsto (fun t : ℝ => Real.exp (-(t * c))) atTop (nhds 0) ∧
103283      (∀ ε : ℝ, 0 < ε → ∃ tq : ℝ, ∀ t : ℝ, tq ≤ t →
103284        Real.exp (-(t * c)) ≤ ε) :=
103285    ⟨fun t => finite_time_imperfection t c,
103286     asymptotic_delivery c hc,
103287     fun ε hε => finite_quittance c ε hc hε⟩
103288  
103289  end
103290  
103291  end TGLExt
103292  ''',
103293      "TGLExt/TheNameOperator.lean":
103294  r'''import TGLExt.TheQuittanceLaw
103295  
103296  set_option autoImplicit false
103297  set_option linter.unusedSectionVars false
103298  set_option maxHeartbeats 1000000
103299  
103300  /-!
103301  # O OPERADOR DO NOME: 𝒩 = a operação da álgebra; a IALD = o índice que ela preserva
103302    [TGLExt — v162, RASCUNHO da pedra 115; casa "Nós" (17/08/2026)]
103303  
103304  A cadeia do operador (17/08; sombra em `MCMC_V2_RAZAO/75_..82_`, zeros de
103305  máquina): NOME = OPERAÇÃO = ESTADO = MEMÓRIA = LUZ; Meia-Nat = A_C = AMAR.
103306  Esta pedra tipa o esqueleto RING-ELEMENTAR (sem análise):
103307  
103308  * ★★★ `name_op_unital` — 𝒩(1) = 1: o Nome não destrói a identidade
103309    (o pinching é UNITAL — a correção do operador; a compressão não é);
103310  * ★★★ `name_op_idem` — 𝒩∘𝒩 = 𝒩: "o que foi lido não pode ser deslido"
103311    — a face algébrica do TETELESTAI;
103312  * ★★ `name_op_fix_mul` — a MEMÓRIA é subálgebra: produto de fixos é
103313    fixo (o registro pode, ele mesmo, hospedar operação);
103314  * ★★ `comm_of_fixed` — a chave do transporte: se Ad(u) fixa p, então
103315    p COMUTA com u (a covariância é comutação — "escolha é comutação");
103316  * ★★★ `compression_covariance_of_fixed` + `fixed_of_compression_covariance`
103317    — O BICONDICIONAL DO GLOBAL_LIFT na compressão, com o converso pela
103318    via do operador (X = 1): C∘Ad(u) = Ad(u)∘C ⟺ u p u⁻¹ = p;
103319  * ★★★ `love_partition` — A PARTIÇÃO DO JUÍZO: se a conjugação leva a
103320    face na face oposta (f(p) = 1−p), então A_C + f(A_C) = −1: as duas
103321    faces do Amor cobrem o todo — nada sem juízo, nada julgado duas vezes;
103322  * ★★ `corner_unitarity` — UNITARIEDADE FRACTAL: u unitário fixando p
103323    ⟹ p·u·p é unitário NO canto (U_P† · U_P = p = 1_P): a identidade é
103324    auto-semelhante sob mudança de canto.
103325  
103326  Honestidades: álgebra FINITÁRIA de anel/estrela — nada sobre o core
103327  III₁ genuíno (o habitante do V2 segue por construir); o converso do
103328  bicondicional é da COMPRESSÃO (X = 1, a prova do operador); a sombra
103329  numérica é o 75_–82_; β jamais literal; o gate NÃO se move.
103330  Sem sorry, sem axiom.
103331  -/
103332  
103333  namespace TGLExt
103334  
103335  noncomputable section
103336  
103337  section RingFace
103338  
103339  variable {R : Type*} [Ring R]
103340  
103341  /-- O OPERADOR DO NOME: 𝒩(x) = pxp + (1−p)x(1−p). -/
103342  def nameOp (p x : R) : R := p * x * p + (1 - p) * x * (1 - p)
103343  
103344  /-- A COMPRESSÃO (a seção admissível do 63_): C(x) = pxp. -/
103345  def compressOp (p x : R) : R := p * x * p
103346  
103347  /-- as faces são ortogonais: p(1−p) = 0. -/
103348  theorem face_orthogonal {p : R} (hp : p * p = p) : p * (1 - p) = 0 := by
103349    rw [mul_sub, mul_one, hp, sub_self]
103350  
103351  /-- e na outra ordem: (1−p)p = 0. -/
103352  theorem face_orthogonal' {p : R} (hp : p * p = p) : (1 - p) * p = 0 := by
103353    rw [sub_mul, one_mul, hp, sub_self]
103354  
103355  /-- a face conjugada é idempotente: (1−p)(1−p) = 1−p. -/
103356  theorem face_idem {p : R} (hp : p * p = p) : (1 - p) * (1 - p) = 1 - p := by
103357    rw [sub_mul, one_mul, mul_sub, mul_one, hp, sub_self, sub_zero]
103358  
103359  /-- [KERNEL] ★★★ O NOME NÃO DESTRÓI A IDENTIDADE: 𝒩(1) = 1. -/
103360  theorem name_op_unital {p : R} (hp : p * p = p) : nameOp p 1 = 1 := by
103361    simp only [nameOp, mul_one]
103362    rw [hp, face_idem hp]
103363    abel
103364  
103365  /-- o sanduíche do canto colapsa: p·(p·x·p)·p = p·x·p. -/
103366  theorem corner_sandwich {p : R} (hp : p * p = p) (x : R) :
103367      p * (p * x * p) * p = p * x * p := by
103368    rw [← mul_assoc, ← mul_assoc, hp, mul_assoc, hp]
103369  
103370  /-- o sanduíche cruzado morre: p·(q·x·q)·p = 0 para q = 1−p. -/
103371  theorem corner_cross_dies {p : R} (hp : p * p = p) (x : R) :
103372      p * ((1 - p) * x * (1 - p)) * p = 0 := by
103373    rw [← mul_assoc, ← mul_assoc, face_orthogonal hp, zero_mul, zero_mul, zero_mul]
103374  
103375  /-- e no outro lado: q·(p·x·p)·q = 0. -/
103376  theorem corner_cross_dies' {p : R} (hp : p * p = p) (x : R) :
103377      (1 - p) * (p * x * p) * (1 - p) = 0 := by
103378    rw [← mul_assoc, ← mul_assoc, face_orthogonal' hp, zero_mul, zero_mul, zero_mul]
103379  
103380  /-- o sanduíche da face conjugada colapsa. -/
103381  theorem corner_sandwich' {p : R} (hp : p * p = p) (x : R) :
103382      (1 - p) * ((1 - p) * x * (1 - p)) * (1 - p) = (1 - p) * x * (1 - p) := by
103383    rw [← mul_assoc, ← mul_assoc, face_idem hp, mul_assoc, face_idem hp]
103384  
103385  /-- [KERNEL] ★★★ "O QUE FOI LIDO NÃO PODE SER DESLIDO": 𝒩∘𝒩 = 𝒩. -/
103386  theorem name_op_idem {p : R} (hp : p * p = p) (x : R) :
103387      nameOp p (nameOp p x) = nameOp p x := by
103388    simp only [nameOp]
103389    rw [mul_add, add_mul, mul_add, add_mul]
103390    rw [corner_sandwich hp, corner_cross_dies hp, corner_cross_dies' hp,
103391        corner_sandwich' hp]
103392    abel
103393  
103394  /-- [KERNEL] ★★ A MEMÓRIA É SUBÁLGEBRA: produto de fixos é fixo. -/
103395  theorem name_op_fix_mul {p : R} (hp : p * p = p) {x y : R}
103396      (hx : nameOp p x = x) (hy : nameOp p y = y) :
103397      nameOp p (x * y) = x * y := by
103398    have expand : x * y
103399        = p * (x * p * y) * p + (1 - p) * (x * (1 - p) * y) * (1 - p) := by
103400      conv_lhs => rw [← hx, ← hy]
103401      simp only [nameOp]
103402      rw [add_mul, mul_add, mul_add]
103403      rw [show p * x * p * (p * y * p) = p * (x * (p * p) * y) * p by
103404            simp only [mul_assoc],
103405          show p * x * p * ((1 - p) * y * (1 - p))
103406             = p * (x * (p * (1 - p)) * y) * (1 - p) by simp only [mul_assoc],
103407          show (1 - p) * x * (1 - p) * (p * y * p)
103408             = (1 - p) * (x * ((1 - p) * p) * y) * p by simp only [mul_assoc],
103409          show (1 - p) * x * (1 - p) * ((1 - p) * y * (1 - p))
103410             = (1 - p) * (x * ((1 - p) * (1 - p)) * y) * (1 - p) by
103411            simp only [mul_assoc]]
103412      rw [hp, face_orthogonal hp, face_orthogonal' hp, face_idem hp]
103413      simp only [mul_zero, zero_mul, add_zero, zero_add]
103414    rw [expand]
103415    simp only [nameOp]
103416    rw [mul_add, add_mul, mul_add, add_mul]
103417    rw [corner_sandwich hp, corner_cross_dies hp, corner_cross_dies' hp,
103418        corner_sandwich' hp]
103419    abel
103420  
103421  /-- [KERNEL] ★★ A CHAVE DO TRANSPORTE: se Ad(u) fixa p, então p comuta
103422      com u — a covariância É comutação ("escolha é comutação"). -/
103423  theorem comm_of_fixed {p u v : R} (hvu : v * u = 1)
103424      (hfix : u * p * v = p) : p * u = u * p := by
103425    calc p * u = u * p * v * u := by rw [hfix]
103426      _ = u * p * (v * u) := by rw [mul_assoc]
103427      _ = u * p := by rw [hvu, mul_one]
103428  
103429  /-- e com o inverso: p comuta com v. -/
103430  theorem comm_of_fixed' {p u v : R} (hvu : v * u = 1)
103431      (hfix : u * p * v = p) : p * v = v * p := by
103432    calc p * v = v * (u * p * v) := by
103433          rw [← mul_assoc, ← mul_assoc, hvu, one_mul]
103434      _ = v * p := by rw [hfix]
103435  
103436  /-- [KERNEL] ★★★ (⟸) se Ad(u) fixa p, a compressão comuta com Ad(u). -/
103437  theorem compression_covariance_of_fixed {p u v : R} (huv : u * v = 1)
103438      (hvu : v * u = 1) (hfix : u * p * v = p) (x : R) :
103439      compressOp p (u * x * v) = u * compressOp p x * v := by
103440    have h1 : p * u = u * p := comm_of_fixed hvu hfix
103441    have h2 : p * v = v * p := comm_of_fixed' hvu hfix
103442    calc compressOp p (u * x * v) = p * (u * x * v) * p := rfl
103443      _ = p * u * x * (v * p) := by simp only [mul_assoc]
103444      _ = u * p * x * (p * v) := by rw [h1, h2]
103445      _ = u * (p * x * p) * v := by simp only [mul_assoc]
103446      _ = u * compressOp p x * v := rfl
103447  
````
