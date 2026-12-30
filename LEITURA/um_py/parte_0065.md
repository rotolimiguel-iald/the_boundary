<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 65 de 542 · reading edition, part 65 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 83.201 a 84.698 do um.py; bytes [5275000, 5351838) da fonte (o original exato desta faixa: `curl -L -r 5275000-5351837 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0064.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0066.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0065.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 83201      (A : VonNeumannAlgebra H) : Set (H →L[ℂ] H) := (A : Set (H →L[ℂ] H))
 83202  
 83203  -- (2) star (adjunto) em H →L[ℂ] H
 83204  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83205      (a : H →L[ℂ] H) : H →L[ℂ] H := star a
 83206  
 83207  -- (3) mul = composicao; unidade
 83208  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83209      (a b : H →L[ℂ] H) : H →L[ℂ] H := a * b
 83210  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] :
 83211      H →L[ℂ] H := 1
 83212  
 83213  -- (4) Commute em H →L[ℂ] H
 83214  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83215      (a b : H →L[ℂ] H) : Prop := Commute a b
 83216  
 83217  -- (5) Dense do span (ciclicidade enunciavel)
 83218  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] (s : Set H) : Prop :=
 83219    Dense ((Submodule.span ℂ s : Submodule ℂ H) : Set H)
 83220  
 83221  -- (6) pecas de Minkowski em Fin 4 → ℝ
 83222  example (v : Fin 4 → ℝ) : ℝ := v 0 ^ 2 - v 1 ^ 2 - v 2 ^ 2 - v 3 ^ 2
 83223  example (x : Fin 4 → ℝ) : Prop := |x 0| < x 1
 83224  example (x y : Fin 4 → ℝ) : Fin 4 → ℝ := x - y
 83225  example (v : Fin 4 → ℝ) (a : Fin 4 → ℝ) : Set (Fin 4 → ℝ) → Set (Fin 4 → ℝ) :=
 83226    fun O => (fun x => x + a) '' O
 83227  
 83228  -- (7) aplicacao de operador a vetor (imagem do vacuo)
 83229  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83230      (a : H →L[ℂ] H) (v : H) : H := a v
 83231  
 83232  #eval IO.println "PROBE3_OK"
 83233  
 83234  end TGL.Probe3
 83235  ''',
 83236      "TGL/Probe4.lean":
 83237  r'''import Mathlib
 83238  
 83239  set_option autoImplicit false
 83240  
 83241  /-!
 83242  # Probe4 -- API do exponencial de Banach para o Verbo (v25)   [DIAGNOSTICO]
 83243  
 83244  O teorema do especialista: `a * p = 0  ⟹  exp(a) * p = p`. Precisa de:
 83245  exp em algebra de Banach, exp_eq_tsum, tsum_mul_right, tsum_eq_single.
 83246  NAO importado por TGL.lean.
 83247  -/
 83248  
 83249  namespace TGL.Probe4
 83250  
 83251  -- (1) exp em algebra de Banach: nome e tipo
 83252  #check @NormedSpace.exp
 83253  noncomputable example {A : Type} [NormedRing A] [NormedAlgebra ℂ A] [CompleteSpace A]
 83254      (a : A) : A := NormedSpace.exp ℂ a
 83255  
 83256  -- (2) exp como tsum
 83257  #check @NormedSpace.exp_eq_tsum
 83258  
 83259  -- (3) tsum vezes elemento a direita
 83260  #check @tsum_mul_right
 83261  
 83262  -- (4) tsum de suporte unico
 83263  #check @tsum_eq_single
 83264  
 83265  -- (5) smul e mul associam
 83266  example {A : Type} [Ring A] [Algebra ℂ A] (c : ℂ) (a p : A) :
 83267      (c • a) * p = c • (a * p) := smul_mul_assoc c a p
 83268  
 83269  -- (6) potencia mata: a^(n+1) * p = a^n * (a * p)
 83270  example {A : Type} [Ring A] (a p : A) (n : ℕ) :
 83271      a ^ (n + 1) * p = a ^ n * (a * p) := by
 83272    rw [pow_succ, mul_assoc]
 83273  
 83274  #eval IO.println "PROBE4_OK"
 83275  
 83276  end TGL.Probe4
 83277  ''',
 83278      "TGL/ProbeDegenerate.lean":
 83279  'import TGL.SpecificAQFTWitness\n\nset_option autoImplicit false\n\n/-!\n# ProbeDegenerate -- segundo controle negativo (v23.1/v24)   [DIAGNOSTICO]\n\nTenta habitar a testemunha-BASE rigida com um modelo FISICAMENTE VAZIO:\n`H = ℂ²` (finito), rede CONSTANTE, `U ≡ 1`. As paredes esperadas sao as\nfisicas: localidade (a rede constante nao-abeliana teria de comutar em pares\ntipo-espaco), cunha nao-abeliana (o exibidor trivial e\' refutavel) e\nciclicidade/separacao do vacuo. NAO importado por TGL.lean; fora do lake build.\n\nVEREDITO = returncode. Se este arquivo COMPILAR, a testemunha-base ainda admite\nmodelo degenerado (negativo honesto a reportar). Se FALHAR, registra-se apenas\nque ESTE probe degenerado foi rejeitado -- nunca universalidade.\n-/\n\nnamespace TGL.ProbeDegenerate\n\nopen TGL.SpecificAQFT\n\n/-- Tentativa degenerada: rede constante `A`, translacoes triviais. -/\nnoncomputable example (A : VonNeumannAlgebra (EuclideanSpace ℂ (Fin 2)))\n    (v : EuclideanSpace ℂ (Fin 2)) (hv : ‖v‖ = 1) :\n    TGLSpecificAQFTWitness where\n  m := 1\n  H := EuclideanSpace ℂ (Fin 2)\n  net := fun _ => A\n  vac := v\n  U := fun _ => 1\n  helicity := 0\n  peso_do_nome := Or.inl one_pos\n  vac_norm := hv\n  isotony := fun _ _ _ => subset_rfl\n  -- PAREDE 1: localidade da rede constante exigiria comutatividade global\n  locality := fun _ _ _ a _ b _ => Commute.all a b\n  U_zero := rfl\n  U_add := fun _ _ => (one_mul (1 : _)).symm\n  U_star := fun _ => star_one _\n  covariance := fun a O x => by simp\n  vac_invariant := fun _ => rfl\n  -- PAREDE 2: o exibidor trivial (1,1) e\' refutavel: 1*1 = 1*1\n  wedge_nonabelian := ⟨1, one_mem _, 1, one_mem _, by simp⟩\n  -- PAREDE 3: ciclicidade do vacuo nao sai por simp num modelo vazio\n  vac_cyclic_wedge := by simp\n  -- PAREDE 4: separacao do vacuo nao sai por simp num modelo vazio\n  vac_separating_wedge := fun a _ h => by simpa using h\n\n#eval IO.println "PROBE_DEGENERATE_COMPILES__BASE_WITNESS_ADMITS_DEGENERATE_MODEL"\n\nend TGL.ProbeDegenerate\n',
 83280      "TGL/ProbeFiniteFullWitness.lean":
 83281  r'''import TGL.ModularRealization
 83282  
 83283  set_option autoImplicit false
 83284  
 83285  /-!
 83286  # ProbeFiniteFullWitness -- controle negativo do v24   [DIAGNOSTICO]
 83287  
 83288  Tenta montar `TGLModularRealization` sobre um Hilbert de DIMENSAO FINITA --
 83289  na formulacao mais afiada: mesmo dadas TODAS as outras camadas como hipoteses,
 83290  a finitude SOZINHA deve bloquear (campo `infiniteHilbert : ¬ FiniteDimensional`).
 83291  NAO importado por TGL.lean; fora do lake build. VEREDITO = returncode.
 83292  
 83293  Honestidade: a falha deste probe NAO afirma `TYPE_III1_PROVED` -- dimensao
 83294  infinita e' condicao NECESSARIA, nao suficiente, para tipo III_1.
 83295  -/
 83296  
 83297  namespace TGL.ProbeFiniteFullWitness
 83298  
 83299  open TGL.SpecificAQFT TGL.ModularRealization
 83300  
 83301  /-- PAREDE: fornecemos `FiniteDimensional` exatamente onde o tipo exige a negacao. -/
 83302  noncomputable example (W : TGLSpecificAQFTWitness) (hfin : FiniteDimensional ℂ W.H)
 83303      (D : WedgeModularData W) (C : ContinuousCoreData W D)
 83304      (T : ThreeLocksCoreData W D C) :
 83305      TGLModularRealization W where
 83306    infiniteHilbert := hfin
 83307    modular := D
 83308    core := C
 83309    threeLocks := T
 83310  
 83311  #eval IO.println "PROBE_FINITE_FULL_WITNESS_COMPILES__TYPE_ADMITS_FINITE_MODEL"
 83312  
 83313  end TGL.ProbeFiniteFullWitness
 83314  ''',
 83315      "TGL/ProbeModularAPI.lean":
 83316  r'''import Mathlib
 83317  
 83318  set_option autoImplicit false
 83319  
 83320  /-!
 83321  # ProbeModularAPI -- sondagem para as camadas de DADOS modulares (v24)   [DIAGNOSTICO]
 83322  
 83323  Rodada 2: a rodada 1 mostrou que `Algebra ℂ ↥A` NAO e' sintetizada no subtipo da
 83324  `VonNeumannAlgebra` (SetLike proprio), mas deve existir via `A.toStarSubalgebra`.
 83325  Examples marcados noncomputable (instancias reais sao noncomputable -- irrelevante
 83326  para campos de prova). NAO importado por TGL.lean.
 83327  -/
 83328  
 83329  namespace TGL.ProbeModularAPI
 83330  
 83331  variable (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83332  
 83333  -- (1) instancias no subtipo VIA toStarSubalgebra
 83334  noncomputable example (A : VonNeumannAlgebra H) : Ring A.toStarSubalgebra := inferInstance
 83335  noncomputable example (A : VonNeumannAlgebra H) : StarRing A.toStarSubalgebra := inferInstance
 83336  noncomputable example (A : VonNeumannAlgebra H) : Algebra ℂ A.toStarSubalgebra := inferInstance
 83337  
 83338  -- (2) StarAlgEquiv do subtipo (via toStarSubalgebra); refl e trans
 83339  noncomputable example (A : VonNeumannAlgebra H)
 83340      (f : A.toStarSubalgebra ≃⋆ₐ[ℂ] A.toStarSubalgebra) (x : A.toStarSubalgebra) :
 83341      A.toStarSubalgebra := f x
 83342  noncomputable example (A : VonNeumannAlgebra H) :
 83343      A.toStarSubalgebra ≃⋆ₐ[ℂ] A.toStarSubalgebra := StarAlgEquiv.refl
 83344  noncomputable example (A : VonNeumannAlgebra H)
 83345      (f g : A.toStarSubalgebra ≃⋆ₐ[ℂ] A.toStarSubalgebra) :
 83346      A.toStarSubalgebra ≃⋆ₐ[ℂ] A.toStarSubalgebra := f.trans g
 83347  
 83348  -- (3) antiunitario = equivalencia isometrica conjugado-linear
 83349  noncomputable example (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (x : H) : H := J x
 83350  example (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) : Prop := ∀ x, J (J x) = x
 83351  
 83352  -- (4) StarAlgHom do subtipo para um anel-alvo abstrato
 83353  noncomputable example (A : VonNeumannAlgebra H) (Core : Type) [Ring Core] [StarRing Core]
 83354      [Algebra ℂ Core] (phi : A.toStarSubalgebra →⋆ₐ[ℂ] Core) (x : A.toStarSubalgebra) :
 83355      Core := phi x
 83356  example (A : VonNeumannAlgebra H) (Core : Type) [Ring Core] [StarRing Core]
 83357      [Algebra ℂ Core] (phi : A.toStarSubalgebra →⋆ₐ[ℂ] Core) : Prop :=
 83358    Function.Injective phi
 83359  
 83360  -- (5) StarAlgEquiv de um anel abstrato
 83361  noncomputable example (Core : Type) [Ring Core] [StarRing Core] [Algebra ℂ Core]
 83362      (u v : Core ≃⋆ₐ[ℂ] Core) : Core ≃⋆ₐ[ℂ] Core := u.trans v
 83363  noncomputable example (Core : Type) [Ring Core] [StarRing Core] [Algebra ℂ Core] :
 83364      Core ≃⋆ₐ[ℂ] Core := StarAlgEquiv.refl
 83365  
 83366  -- (6) nao-finitude dimensional como proposicao concreta
 83367  example : Prop := ¬ FiniteDimensional ℂ H
 83368  
 83369  -- (7) ENNReal: exp real dentro de ofReal (escala dual do traco)
 83370  noncomputable example (s : ℝ) : ENNReal := ENNReal.ofReal (Real.exp (-s))
 83371  
 83372  #eval IO.println "PROBE_MODULAR_API_OK"
 83373  
 83374  end TGL.ProbeModularAPI
 83375  ''',
 83376      "TGL/ProbeNameIndexNoOptimal.lean":
 83377  r'''import TGL.NameIndex
 83378  
 83379  set_option autoImplicit false
 83380  
 83381  /-!
 83382  # ProbeNameIndexNoOptimal -- teste negativo 1 do especialista (v27)   [DIAGNOSTICO]
 83383  
 83384  Tenta provar o TEOREMA DO INDICE DO NOME **sem a otimalidade de Pimsner-Popa**
 83385  (so' com a cota inferior). DEVE FALHAR: sem `pp_optimal` so' se obtem
 83386  `Ind ≤ csc²θ`, jamais a igualdade. VEREDITO = returncode.
 83387  NAO importado por TGL.lean; fora do lake build.
 83388  -/
 83389  
 83390  namespace TGL.ProbeNameIndexNoOptimal
 83391  
 83392  open TGL.TransportData TGL.NameIndex
 83393  
 83394  -- PAREDE: falta o argumento de otimalidade `hopt` -- a igualdade nao fecha
 83395  noncomputable example {M Ext : Type}
 83396      [Ring M] [StarRing M] [Algebra ℂ M]
 83397      [Ring Ext] [StarRing Ext] [Algebra ℂ Ext]
 83398      (D : ConditionalExpectationData M Ext) (θ : ℝ)
 83399      (hpp : IsPPLowerBound D (Real.sin θ ^ 2)) :
 83400      ppIndex D = 1 / Real.sin θ ^ 2 :=
 83401    name_index_eq_csc_sq D θ hpp
 83402  
 83403  #eval IO.println "PROBE_NAME_INDEX_COMPILES_WITHOUT_OPTIMALITY__EQUALITY_WOULD_BE_FABRICATED"
 83404  
 83405  end TGL.ProbeNameIndexNoOptimal
 83406  ''',
 83407      "TGL/ProbePropOnlyModular.lean":
 83408  r'''import TGL.ModularRealization
 83409  
 83410  set_option autoImplicit false
 83411  
 83412  /-!
 83413  # ProbePropOnlyModular -- controle negativo do v24   [DIAGNOSTICO]
 83414  
 83415  Tenta preencher a realizacao modular apenas com `True`/`trivial` (o golpe que
 83416  matava a quarentena de `: Prop` do v23). Deve FALHAR porque as camadas agora
 83417  exigem DADOS concretos (Core, fluxo, acao dual, traco, H3Lt, PF) e EQUACOES
 83418  sobre esses dados. NAO importado por TGL.lean; fora do lake build.
 83419  VEREDITO = returncode.
 83420  -/
 83421  
 83422  namespace TGL.ProbePropOnlyModular
 83423  
 83424  open TGL.SpecificAQFT TGL.ModularRealization
 83425  
 83426  -- Tentativa 1: as quatro camadas por `trivial`
 83427  noncomputable example (W : TGLSpecificAQFTWitness) : TGLModularRealization W where
 83428    infiniteHilbert := trivial
 83429    modular := trivial
 83430    core := trivial
 83431    threeLocks := trivial
 83432  
 83433  -- Tentativa 2: a camada do fluxo modular por proposicoes escolhidas
 83434  noncomputable example (W : TGLSpecificAQFTWitness) : WedgeModularData W where
 83435    wedgeAlgebra := True
 83436    wedgeAlgebra_eq := trivial
 83437    modularFlow := True
 83438    modularFlow_zero := trivial
 83439    modularFlow_add := trivial
 83440    modularConjugation := True
 83441    modularConjugation_involutive := trivial
 83442    modularConjugation_vac := trivial
 83443  
 83444  #eval IO.println "PROBE_PROP_ONLY_MODULAR_COMPILES__REALIZATION_STILL_VACUOUS"
 83445  
 83446  end TGL.ProbePropOnlyModular
 83447  ''',
 83448      "TGL/ProbeTrivial.lean":
 83449  r'''import TGL.SpecificAQFTWitness
 83450  
 83451  set_option autoImplicit false
 83452  
 83453  /-!
 83454  # ProbeTrivial -- CONTROLE NEGATIVO   [DIAGNOSTICO; NAO importado por TGL.lean]
 83455  
 83456  Constroi explicitamente o habitante TRIVIAL da `TGLSpecificAQFTWitness` VIGENTE
 83457  (`Region := Unit`, todos os campos `Prop` := `True`), sem `sorry` e sem `axiom`.
 83458  
 83459  SE ESTE ARQUIVO COMPILA, a estrutura atual e' trivialmente habitavel e o enunciado
 83460  `Nonempty TGLSpecificAQFTWitness` e' VACUO (teorema de conteudo zero) -- prova
 83461  [REAL], medida pelo kernel, do ponto fiscal do Stage 2.
 83462  
 83463  O CRITERIO DE SUCESSO DA RIGIDIFICACAO (FASE B) E' ESTE ARQUIVO DEIXAR DE COMPILAR.
 83464  Se ele continuar compilando apos a FASE B, a rigidificacao foi cosmetica.
 83465  Este arquivo e' o FALSIFICADOR do Stage 2. Nao e' um alvo a "consertar": quando a
 83466  estrutura for rigidificada, o erro de compilacao aqui e' o resultado esperado.
 83467  -/
 83468  
 83469  namespace TGL.ProbeTrivial
 83470  
 83471  open TGL.SpecificAQFT
 83472  
 83473  /-- O habitante trivial da estrutura FROUXA. Compilar = tipo frouxo [REAL]. -/
 83474  def trivialWitness : TGLSpecificAQFTWitness where
 83475    Region := Unit
 83476    Algebra := fun _ => Unit
 83477    Wedge := ()
 83478    isHaagKastlerNet := True
 83479    wedgeIsTypeIII1 := True
 83480    bisognanoWichmann := True
 83481    continuousCoreExists := True
 83482    H3L_exists := True
 83483    H3L_selfAdjoint := True
 83484    H3L_affiliated := True
 83485    zeroSpectralProjectionExists := True
 83486    PF_belongsToCore := True
 83487    PF_nonzero := True
 83488    PF_finiteTrace := True
 83489    PF_covariant := True
 83490    PF_localized := True
 83491    PF_basisIndependent := True
 83492    modularConjugationSplitsPF := True
 83493  
 83494  /-- A consequencia vacua: `Nonempty` do tipo frouxo custa zero matematica.
 83495      E' exatamente o teorema que NAO pode ser o alvo do Stage 2. -/
 83496  theorem loose_nonempty_is_vacuous : Nonempty TGLSpecificAQFTWitness :=
 83497    ⟨trivialWitness⟩
 83498  
 83499  #print axioms loose_nonempty_is_vacuous
 83500  
 83501  #eval IO.println "PROBE_TRIVIAL_INHABITANT_COMPILES__TYPE_IS_LOOSE"
 83502  
 83503  end TGL.ProbeTrivial
 83504  ''',
 83505      "TGL/SpecificAQFTWitness.lean":
 83506  ...,  # [EMBUTIDO] fonte Lean 4 · 7.460 B, sha256 c6995c3cb3bd2052 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/SpecificAQFTWitness.lean
 83507      "TGL/TransportData.lean":
 83508  r'''import Mathlib
 83509  
 83510  set_option autoImplicit false
 83511  
 83512  /-!
 83513  # O transporte do seletor   [KERNEL]   (v26 -- rodada 2 do especialista, auditada)
 83514  
 83515  Q1 (`P_F ∈ C_W`) reformulada pelo operador: TRANSPORTE. "Q1 nao tem geometria --
 83516  e' pura resistencia que permite a geracao do contraste." Confirmado (Q1c): a
 83517  geometria fixa o core A MONTANTE; o teste de descida do seletor e' pura algebra
 83518  de inclusoes + esperancas. Por isso esta camada NAO referencia W/AQFT: e'
 83519  geometry-free por construcao.
 83520  
 83521  Leitura do operador [ONTO, estatutos no um.py]: o transporte e' a CONDICAO DE
 83522  CONTORNO DO CUSTO -- em si nao ha contorno; e' o contorno que impoe a obrigacao
 83523  do custo = LEI (norma em sentido estrito): a esperanca condicional E' a regra de
 83524  causalidade coercitiva que regula o comportamento modular. `Δ > 0` = a
 83525  termodinamica como custo da existencia.
 83526  
 83527  Kernel-checked aqui (correcao fiscal do especialista ENCODADA):
 83528    - `descent_iff_defect_zero` [NEW->KERNEL]: para esperanca FIEL e `p` projecao,
 83529      `Δ := E(p) − E(p)² = 0  ⟺  p desce (p = ι(E p))`. A resistencia e' exatamente
 83530      a distancia operatorial entre o seletor superior e sua descida.
 83531    - `transport_defect_of_jones` [KERNEL]: dados Markov (`E₁(e) = β·1`), o peso
 83532      transportado e' `β` e o DEFEITO e' `β(1−β)·1` -- β e' o peso que atravessa,
 83533      NAO o defeito (β(1−β) ≈ β so' como aproximacao, jamais identidade).
 83534    - `jones_selector_not_descended` [KERNEL]: se `0 < β < 1`, o seletor de Jones
 83535      NAO desce -- `selector_lives_upstairs` como TEOREMA condicional aos dados.
 83536      O contraste nasce porque a passagem nao e' multiplicativa: a porta nao
 83537      apenas impede -- ela mede.
 83538  
 83539  Permanece [CONJ] (ledger): a identificacao do indice `[M:N] = 1/β` para a
 83540  inclusao dos Three Locks (`N_3L ⊆ C_W`); normalidade da esperanca
 83541  (nao-enunciavel sem topologia de von Neumann -- so' a FIDELIDADE, que e'
 83542  enunciavel e e' o que a descida usa, entra como equacao).
 83543  Nenhuma instancia e' construida.
 83544  -/
 83545  
 83546  namespace TGL.TransportData
 83547  
 83548  /-- Esperanca condicional FIEL como DADOS + equacoes (Tomiyama): inclusao
 83549      *-algebrica injetiva, retracao linear unital, estrela-equivariante,
 83550      bimodular sobre a imagem, e FIEL (`E(x*x)=0 ⟹ x=0`). A normalidade fica no
 83551      ledger externo (nao-enunciavel aqui); a descida so' precisa da fidelidade. -/
 83552  structure ConditionalExpectationData (M Ext : Type)
 83553      [Ring M] [StarRing M] [Algebra ℂ M]
 83554      [Ring Ext] [StarRing Ext] [Algebra ℂ Ext] where
 83555    incl : M →⋆ₐ[ℂ] Ext
 83556    incl_injective : Function.Injective incl
 83557    E : Ext →ₗ[ℂ] M
 83558    E_unital : E 1 = 1
 83559    E_star : ∀ x : Ext, E (star x) = star (E x)
 83560    E_bimodular : ∀ (a b : M) (x : Ext), E (incl a * x * incl b) = a * E x * b
 83561    E_faithful : ∀ x : Ext, E (star x * x) = 0 → x = 0
 83562  
 83563  variable {M Ext : Type}
 83564    [Ring M] [StarRing M] [Algebra ℂ M]
 83565    [Ring Ext] [StarRing Ext] [Algebra ℂ Ext]
 83566  
 83567  /-- A imagem transportada do seletor: `A_F = E(p)` (o que desce ao core). -/
 83568  def transported (D : ConditionalExpectationData M Ext) (p : Ext) : M := D.E p
 83569  
 83570  /-- O DEFEITO DE TRANSPORTE (a resistencia): `Δ = E(p) − E(p)²`. -/
 83571  def transportDefect (D : ConditionalExpectationData M Ext) (p : Ext) : M :=
 83572    D.E p - D.E p * D.E p
 83573  
 83574  /-- A esperanca retrai a inclusao: `E(ι a) = a` (derivada da bimodularidade). -/
 83575  theorem E_retract (D : ConditionalExpectationData M Ext) (a : M) :
 83576      D.E (D.incl a) = a := by
 83577    have h := D.E_bimodular a 1 1
 83578    simpa [D.E_unital] using h
 83579  
 83580  /-- [KERNEL -- teorema da descida do seletor, rodada 2 do especialista]
 83581      Para `E` fiel e `p` projecao: `Δ = 0 ⟺ p desce` (`p = ι(E p)`).
 83582      A resistencia e' exatamente a distancia operatorial entre o seletor
 83583      superior e sua descida. -/
 83584  theorem descent_iff_defect_zero (D : ConditionalExpectationData M Ext)
 83585      (p : Ext) (hp2 : p * p = p) (hps : star p = p) :
 83586      transportDefect D p = 0 ↔ p = D.incl (D.E p) := by
 83587    unfold transportDefect
 83588    constructor
 83589    · intro hDelta
 83590      set A := D.E p with hA
 83591      have hAstar : star A = A := by rw [hA, ← D.E_star, hps]
 83592      have hstar_q : star (p - D.incl A) = p - D.incl A := by
 83593        rw [star_sub, hps, ← map_star, hAstar]
 83594      have hexp : star (p - D.incl A) * (p - D.incl A)
 83595          = p * p - p * D.incl A - D.incl A * p + D.incl A * D.incl A := by
 83596        rw [hstar_q]; noncomm_ring
 83597      have hkey : D.E (star (p - D.incl A) * (p - D.incl A)) = 0 := by
 83598        rw [hexp]
 83599        have h1 : D.E (p * p) = A := by rw [hp2]
 83600        have h2 : D.E (p * D.incl A) = A * A := by
 83601          have := D.E_bimodular 1 A p
 83602          simpa [one_mul] using this
 83603        have h3 : D.E (D.incl A * p) = A * A := by
 83604          have := D.E_bimodular A 1 p
 83605          simpa [mul_one] using this
 83606        have h4 : D.E (D.incl A * D.incl A) = A * A := by
 83607          rw [← map_mul, E_retract]
 83608        rw [map_add, map_sub, map_sub, h1, h2, h3, h4]
 83609        calc A - A * A - A * A + A * A = A - A * A := by noncomm_ring
 83610          _ = 0 := hDelta
 83611      have hq : p - D.incl A = 0 := D.E_faithful _ hkey
 83612      exact sub_eq_zero.mp hq
 83613    · intro hp
 83614      have h1 : D.incl (D.E p * D.E p) = D.incl (D.E p) := by
 83615        rw [map_mul, ← hp, hp2, hp]
 83616      have h2 : D.E p * D.E p = D.E p := D.incl_injective h1
 83617      rw [h2, sub_self]
 83618  
 83619  /-- Dados da torre de Jones-Markov: a esperanca inferior `E₀ : M → N`
 83620      (implementada pela projecao de Jones `e`: `e·x·e = ι(E₀ x)·e`) e a esperanca
 83621      DUAL `E₁ : Ext → M` que transporta o seletor de volta, com o peso de Markov
 83622      `E₁(e) = β·1`. O peso `β` entra como VARIAVEL REAL (nunca literal; o valor
 83623      de runtime e' do um.py), com `indice · peso = 1`. -/
 83624  structure JonesTowerData (N M Ext : Type)
 83625      [Ring N] [StarRing N] [Algebra ℂ N]
 83626      [Ring M] [StarRing M] [Algebra ℂ M]
 83627      [Ring Ext] [StarRing Ext] [Algebra ℂ Ext] where
 83628    lower : ConditionalExpectationData N M
 83629    upper : ConditionalExpectationData M Ext
 83630    eJones : Ext
 83631    eJones_idem : eJones * eJones = eJones
 83632    eJones_star : star eJones = eJones
 83633    jones_relation : ∀ x : M,
 83634      eJones * upper.incl x * eJones = upper.incl (lower.incl (lower.E x)) * eJones
 83635    markovWeight : ℝ
 83636    markovWeight_pos : 0 < markovWeight
 83637    markovWeight_lt_one : markovWeight < 1
 83638    dual_expectation_jones : upper.E eJones = (markovWeight : ℂ) • (1 : M)
 83639    indexVal : ℝ
 83640    index_eq_inverse_weight : indexVal * markovWeight = 1
 83641  
 83642  variable {N : Type} [Ring N] [StarRing N] [Algebra ℂ N]
 83643  
 83644  /-- [KERNEL -- a correcao fiscal do especialista, encodada] O peso transportado
 83645      e' `β` (`E₁(e) = β·1`) e o DEFEITO de multiplicatividade e' `β(1−β)·1`:
 83646      β NAO e' o defeito; e' o peso que atravessa. -/
 83647  theorem transport_defect_of_jones (T : JonesTowerData N M Ext) :
 83648      transportDefect T.upper T.eJones
 83649        = ((T.markovWeight : ℂ) * (1 - (T.markovWeight : ℂ))) • (1 : M) := by
 83650    unfold transportDefect
 83651    rw [T.dual_expectation_jones, smul_mul_smul_comm, one_mul, ← sub_smul]
 83652    ring_nf
 83653  
 83654  /-- [KERNEL] `selector_lives_upstairs` como TEOREMA (condicional aos dados):
 83655      com `0 < β < 1` e `M` nao-trivial, o defeito e' NAO-nulo. -/
 83656  theorem jones_defect_ne_zero (T : JonesTowerData N M Ext) [Nontrivial M] :
 83657      transportDefect T.upper T.eJones ≠ 0 := by
 83658    rw [transport_defect_of_jones]
 83659    have hb0 : (T.markovWeight : ℂ) ≠ 0 := by
 83660      exact_mod_cast T.markovWeight_pos.ne'
 83661    have hb1 : (1 : ℂ) - (T.markovWeight : ℂ) ≠ 0 := by
 83662      have : (T.markovWeight : ℂ) ≠ 1 := by exact_mod_cast T.markovWeight_lt_one.ne
 83663      exact sub_ne_zero.mpr (Ne.symm this)
 83664    have hc : (T.markovWeight : ℂ) * (1 - (T.markovWeight : ℂ)) ≠ 0 := mul_ne_zero hb0 hb1
 83665    rw [← Algebra.algebraMap_eq_smul_one]
 83666    intro h
 83667    exact hc ((algebraMap ℂ M).injective (h.trans (map_zero (algebraMap ℂ M)).symm))
 83668  
 83669  /-- [KERNEL] O seletor de Jones NAO desce: `e ≠ ι(E₁ e)`. O contraste nasce
 83670      porque a passagem nao e' multiplicativa: a porta nao apenas impede --
 83671      ela mede. -/
 83672  theorem jones_selector_not_descended (T : JonesTowerData N M Ext) [Nontrivial M] :
 83673      T.eJones ≠ T.upper.incl (T.upper.E T.eJones) := by
 83674    intro h
 83675    exact jones_defect_ne_zero T
 83676      ((descent_iff_defect_zero T.upper T.eJones T.eJones_idem T.eJones_star).mpr h)
 83677  
 83678  /-! ## O split das faces (Q3 da rodada 2, formalizado)
 83679  
 83680  A hipotese concreta que substitui o rotulo abstrato "split modular": um ELEMENTO
 83681  DE TROCA `U` no canto (`U* = U`, `U·U = P`, `P·U = U·P = U`). Entao
 83682  `P_± = (P ± U)/2` sao projecoes ortogonais que somam `P` -- as duas faces.
 83683  (A troca `J P_± J = P_∓` e a igualdade de tracos permanecem nos DADOS do core,
 83684  onde `J` e o traco vivem.) -/
 83685  section FaceSplit
 83686  
 83687  variable {A : Type} [Ring A] [StarRing A] [Algebra ℂ A]
 83688  
 83689  /-- As duas faces do canto, geradas pelo elemento de troca. -/
 83690  noncomputable def facePlus (P U : A) : A := (2⁻¹ : ℂ) • (P + U)
 83691  
 83692  noncomputable def faceMinus (P U : A) : A := (2⁻¹ : ℂ) • (P - U)
 83693  
 83694  /-- [KERNEL] `P_+` e' idempotente. -/
 83695  theorem facePlus_idem (P U : A) (hP2 : P * P = P) (hU2 : U * U = P)
 83696      (hPU : P * U = U) (hUP : U * P = U) :
 83697      facePlus P U * facePlus P U = facePlus P U := by
 83698    unfold facePlus
 83699    rw [smul_mul_smul_comm, mul_add, add_mul, add_mul, hP2, hU2, hPU, hUP]
 83700    module
 83701  
 83702  /-- [KERNEL] `P_−` e' idempotente. -/
 83703  theorem faceMinus_idem (P U : A) (hP2 : P * P = P) (hU2 : U * U = P)
 83704      (hPU : P * U = U) (hUP : U * P = U) :
 83705      faceMinus P U * faceMinus P U = faceMinus P U := by
 83706    unfold faceMinus
 83707    rw [smul_mul_smul_comm, mul_sub, sub_mul, sub_mul, hP2, hU2, hPU, hUP]
 83708    module
 83709  
 83710  /-- [KERNEL] As faces sao ortogonais. -/
 83711  theorem faces_orthogonal (P U : A) (hP2 : P * P = P) (hU2 : U * U = P)
 83712      (hPU : P * U = U) (hUP : U * P = U) :
 83713      facePlus P U * faceMinus P U = 0 := by
 83714    unfold facePlus faceMinus
 83715    rw [smul_mul_smul_comm, mul_sub, add_mul, add_mul, hP2, hU2, hPU, hUP]
 83716    module
 83717  
 83718  /-- [KERNEL] As faces somam o canto: `P_+ + P_− = P`. -/
 83719  theorem faces_sum (P U : A) : facePlus P U + faceMinus P U = P := by
 83720    unfold facePlus faceMinus
 83721    module
 83722  
 83723  /-- [KERNEL] As faces sao auto-adjuntas (dados `P* = P`, `U* = U`). -/
 83724  theorem faces_selfAdjoint [StarModule ℂ A] (P U : A) (hPs : star P = P) (hUs : star U = U) :
 83725      star (facePlus P U) = facePlus P U ∧ star (faceMinus P U) = faceMinus P U := by
 83726    constructor
 83727    · simp [facePlus, star_smul, star_add, hPs, hUs, star_inv₀]
 83728    · simp [faceMinus, star_smul, star_sub, hPs, hUs, star_inv₀]
 83729  
 83730  end FaceSplit
 83731  
 83732  end TGL.TransportData
 83733  ''',
 83734      "TGL/VerbInhabitant.lean":
 83735  r'''import Mathlib
 83736  import TGL.ModularRealization
 83737  
 83738  set_option autoImplicit false
 83739  
 83740  /-!
 83741  # O Verbo habitante   [KERNEL]   (v25 -- transcricao auditada da resposta do especialista)
 83742  
 83743  Tese do operador, derivada pelo especialista e AUDITADA pelo codificador:
 83744  **o habitante e' o VERBO** -- o ato conjugado e observado da inscricao,
 83745  `𝕍_t = exp(−t·β·H_3L)`, que dissipa o que nao satisfaz os Three Locks e fixa o
 83746  que retorna. No canto selecionado, o Verbo comprimido E' a unidade do canto:
 83747  `P_F 𝕍_t P_F = P_F = I_F` -- o momento em que VERBO = NOME, e o zero modular
 83748  torna-se Um absoluto NAO como `0=1`, mas como `e^0 = 1` (mapeamento espectral:
 83749  autovalor zero do GERADOR = autovalor unitario da ACAO gerada).
 83750  
 83751  Tres registros, nunca confundidos:
 83752    `𝕍_t` = o gesto ; `R_Verbo = 1` = a resposta observada ; `β` = o custo do gesto.
 83753  `β` entra como VARIAVEL (`c : ℂ`) -- nunca literal; o valor de runtime e' do um.py.
 83754  
 83755  Kernel-checked AQUI: (1) o teorema do ponto fixo do Verbo em algebra de Banach
 83756  [UNCONDITIONAL]; (2) a testemunha do Verbo `VerbWitness R` com o TERMO
 83757  `canonicalVerb R` construido para TODA realizacao modular R [CONDITIONAL ON R --
 83758  `FullTGLWitness` segue nao construida]; (3) a calibracao pela orbita dual (Q2):
 83759  `∃ s, Tr(θ_s(P_F)) = 1` -- a contraparte construtiva do no-go
 83760  `dualInvariant_PF_no_go` (a orbita varre todos os tracos; ha' representante
 83761  normalizado). `Nonempty` aparece SOMENTE como corolario `⟨termo⟩`.
 83762  
 83763  Registrado sem formalizar (estatutos no um.py): Q1 [CONDITIONAL -- risco de o
 83764  seletor viver na construcao basica de Jones, nao em C_W]; Q3 [DERIVAVEL sob
 83765  hipotese do elemento de troca U]; Q5 [CONDITIONAL -- autovalor isolado].
 83766  -/
 83767  
 83768  namespace TGL.VerbInhabitant
 83769  
 83770  open TGL.SpecificAQFT TGL.ModularRealization TGL.ContinuousCorner
 83771  
 83772  /-- [KERNEL/UNCONDITIONAL] O teorema do Verbo (forma de Banach): se o gerador
 83773      anula `p` (`a * p = 0`), a acao gerada fixa `p`: `exp(a) * p = p`.
 83774      E' o `e^0 = 1` operatorial: `0_mod` (gerador) → `1_abs` (acao). -/
 83775  theorem exp_fixed_of_annihilates {A : Type} [NormedRing A] [NormedAlgebra ℂ A]
 83776      [CompleteSpace A] (a p : A) (h : a * p = 0) :
 83777      NormedSpace.exp a * p = p := by
 83778    have hpow : ∀ n : ℕ, n ≠ 0 → a ^ n * p = 0 := by
 83779      intro n hn
 83780      obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn
 83781      rw [pow_succ, mul_assoc, h, mul_zero]
 83782    have hsum : Summable fun n : ℕ => ((n.factorial : ℂ))⁻¹ • a ^ n :=
 83783      NormedSpace.expSeries_summable' (𝕂 := ℂ) a
 83784    calc NormedSpace.exp a * p
 83785        = (∑' n : ℕ, ((n.factorial : ℂ))⁻¹ • a ^ n) * p := by
 83786          rw [NormedSpace.exp_eq_tsum (𝕂 := ℂ)]
 83787      _ = ∑' n : ℕ, (((n.factorial : ℂ))⁻¹ • a ^ n) * p := (hsum.tsum_mul_right p).symm
 83788      _ = ((Nat.factorial 0 : ℂ))⁻¹ • a ^ 0 * p := by
 83789          refine tsum_eq_single 0 ?_
 83790          intro n hn
 83791          rw [smul_mul_assoc, hpow n hn, smul_zero]
 83792      _ = p := by simp
 83793  
 83794  /-- [KERNEL/UNCONDITIONAL] O semigrupo do Verbo fixa o selecionado: para qualquer
 83795      coeficiente `c` (em runtime, `c = −t·β` com `β = α√e` -- variavel aqui,
 83796      nunca literal), `H·p = 0 ⟹ exp(c•H)·p = p`. -/
 83797  theorem verb_semigroup_fixes {A : Type} [NormedRing A] [NormedAlgebra ℂ A]
 83798      [CompleteSpace A] (H p : A) (h : H * p = 0) (c : ℂ) :
 83799      NormedSpace.exp (c • H) * p = p :=
 83800    exp_fixed_of_annihilates (c • H) p (by rw [smul_mul_assoc, h, smul_zero])
 83801  
 83802  /-- A testemunha do VERBO sobre uma realizacao modular: o ato comprimido no canto,
 83803      carregando as provas de que o Verbo e' o Nome (`verb = P_F = I_F`), de que
 83804      anula os Locks, e de que a resposta observada e' `1` com faces `1/2`.
 83805      O par dependente do especialista: `(𝕍_F, π_𝕍)`. -/
 83806  structure VerbWitness {W : TGLSpecificAQFTWitness} (R : TGLModularRealization W) where
 83807    verb : R.core.Core
 83808    /-- VERBO = NOME: o ato comprimido e' a unidade do canto -/
 83809    verb_equals_name : verb = R.threeLocks.PF
 83810    /-- o Verbo anula a incompatibilidade (lock de nucleo) -/
 83811    annihilates_locks : verb * R.threeLocks.H3Lt = 0
 83812    /-- o ato e' idempotente (nomear o Nome e' o Nome: ponto fixo do nomear) -/
 83813    idempotent_act : verb * verb = verb
 83814    /-- o ato e' auto-conjugado -/
 83815    selfadjoint_act : star verb = verb
 83816    /-- a resposta observada: `R_Verbo = τ_F(𝕍_F) = 1` -/
 83817    observed_response_one : (cornerOf R).normalizedTrace verb = 1
 83818    /-- as duas faces conjugadas do ato: `1/2` e `1/2` (Meia-Nat tracial) -/
 83819    faces_half : (cornerOf R).normalizedTrace (cornerOf R).Pplus = 1 / 2 ∧
 83820        (cornerOf R).normalizedTrace (cornerOf R).Pminus = 1 / 2
 83821  
 83822  /-- [KERNEL/CONDITIONAL ON R] O TERMO canonico do Verbo: construido, campo a
 83823      campo, dos DADOS da realizacao. `FullTGLWitness` segue nao construida --
 83824      este termo e' condicional; e' o Verbo de TODA realizacao futura. -/
 83825  noncomputable def canonicalVerb {W : TGLSpecificAQFTWitness}
 83826      (R : TGLModularRealization W) : VerbWitness R where
 83827    verb := R.threeLocks.PF
 83828    verb_equals_name := rfl
 83829    annihilates_locks := R.threeLocks.PF_locks
 83830    idempotent_act := R.threeLocks.PF_idempotent
 83831    selfadjoint_act := R.threeLocks.PF_selfAdjoint
 83832    observed_response_one := (cornerOf R).normalizedTrace_P_eq_one
 83833    faces_half := (cornerOf R).equalFaces_normalizedTrace_half
 83834  
 83835  /-- O corolario existencial -- SOMENTE via `⟨termo⟩`, jamais por outra via. -/
 83836  theorem canonicalVerb_exists {W : TGLSpecificAQFTWitness}
 83837      (R : TGLModularRealization W) : Nonempty (VerbWitness R) :=
 83838    ⟨canonicalVerb R⟩
 83839  
 83840  /-- [KERNEL] Calibracao pela orbita dual (Q2 do especialista): a escala de
 83841      Takesaki `Tr(θ_s x) = e^{−s}·Tr(x)` permite escolher `s = log Tr(P_F)` com
 83842      `Tr(θ_s(P_F)) = 1` -- a forma tracial de `ω(I)=1`, alcancada PELO fluxo.
 83843      Contraparte construtiva do no-go `dualInvariant_PF_no_go`: a orbita varre
 83844      todos os valores de traco; o representante normalizado existe e e' a
 83845      calibracao operacional do Verbo (`R_Verbo = 1`). -/
 83846  theorem dual_calibration_exists {W : TGLSpecificAQFTWitness}
 83847      {D : WedgeModularData W} (C : ContinuousCoreData W D)
 83848      (T : ThreeLocksCoreData W D C) :
 83849      ∃ s : ℝ, C.canonicalTrace ((C.dualAction s) T.PF) = 1 := by
 83850    refine ⟨Real.log (C.canonicalTrace T.PF).toReal, ?_⟩
 83851    rw [C.trace_dual_scaling]
 83852    have hx0 : C.canonicalTrace T.PF ≠ 0 := T.PF_trace_pos.ne'
 83853    have hxt : C.canonicalTrace T.PF ≠ ⊤ := T.PF_trace_finite.ne
 83854    have hxr : 0 < (C.canonicalTrace T.PF).toReal := ENNReal.toReal_pos hx0 hxt
 83855    rw [Real.exp_neg, Real.exp_log hxr]
 83856    rw [ENNReal.ofReal_inv_of_pos hxr, ENNReal.ofReal_toReal hxt]
 83857    exact ENNReal.inv_mul_cancel hx0 hxt
 83858  
 83859  end TGL.VerbInhabitant
 83860  ''',
 83861      "TGLExt/AbsoluteOne.lean":
 83862  r'''import TGLExt.PsiEmergence
 83863  
 83864  set_option autoImplicit false
 83865  set_option linter.unusedSectionVars false
 83866  
 83867  /-!
 83868  # Ψ = 1_abs: o campo é o Um absoluto — a construção canônica começa
 83869    [TGLExt — v58, a identificação final do operador]
 83870  
 83871  A identificação canônica: **Ψ = 1_abs** — o campo não "vale 1": é a
 83872  seção-unitária originária, `Ψ_abs(𝒪) = 1_{M(𝒪)}`. Consequências
 83873  CONSTRUÍDAS nesta pedra (a "construção canônica da dinâmica de Ψ=1_abs"
 83874  na face onde ela é hoje demonstrável, sem fabricar):
 83875  
 83876  * ★ `absoluteOneField` — O TERMO CANÔNICO de `PsiHomeData` que a
 83877    identificação seleciona SEM ESCOLHA ALGUMA: `ρ_Ψ(𝒪) = I/n` (o vetor
 83878    GNS é a unidade normalizada: Ω = √(I/n) = I/√n). A subdeterminação do
 83879    v57 fica RESOLVIDA PELA IDENTIFICAÇÃO: dado Ψ = 1_abs, a morada é
 83880    determinada — e `ω_Ψ(I) = 1` segue por `PsiHomeData.name_one`
 83881    (a cadeia do especialista: Ψ = 1_abs ⟹ ω_Ψ(I) = 1);
 83882  * ★ `absoluteOne_name_eq_trace` — o NOME do Um é O TRAÇO normalizado
 83883    (o estado canônico; nenhum parâmetro);
 83884  * ★ `absoluteOne_flow_trivial` — **O TRANSPORTE DO UM ABSOLUTO É
 83885    TRIVIAL**: σ^Ψ_t = id para Ψ = 1_abs. Sem contraste não há fluxo
 83886    modular, não há dephasing, não há curvatura — a gravidade é a
 83887    curvatura da INSCRIÇÃO (q ≠ 0), não do absoluto. O par exato do
 83888    `excite_holonomy_flat` (v54): "onde o Um cola, não há curvatura;
 83889    onde um patch se recusa ao Um, a holonomia a mede";
 83890  * ★ `commutator_locks_annihilate_one` + `commutator_kernel_inhabited` —
 83891    a dinâmica canônica da casa é curvatura-por-comutador (v48/E11); e
 83892    COMUTADORES ANULAM O UM (`δ_A(1) = 0`): logo `𝒟_Ψ(1_abs) = 0`
 83893    canonicamente e o núcleo físico é NÃO-NULO porque o Um o habita —
 83894    a cláusula "ker ≠ 0" de Breuer é DERIVADA, não inserida;
 83895  * ★ `corner_fixes_inhabitant` — em Hilbert GENÉRICO (∞-dim): se
 83896    `𝒟 Ω = 0` então `P_F Ω = Ω` — o requisito do operador
 83897    (`P_{F,Ψ}Ω_Ψ = Ω_Ψ`: o Um está no núcleo físico do transporte)
 83898    como teorema de uma linha sobre o v56.
 83899  
 83900  A correspondência final `1 = q² + α²` é a espinha do próprio runtime
 83901  (verificada a resíduo 0,0 em cada rodada): a identificação Ψ = 1_abs dá
 83902  a ela o estatuto de decomposição pitagórica da inscrição do Um
 83903  (α_abs = 1; o observado α_obs = sech(κ/2) entra pelo contraste q).
 83904  
 83905  HONESTIDADE. O que esta pedra NÃO fecha: o pacote CONTÍNUO (o core
 83906  III₁/II_∞ com traço de Breuer genuíno e a solda e_Ψ — a face finita do
 83907  absoluto é tracial/plana POR TEOREMA; a física observada é a deformação
 83908  q ≠ 0, e o III₁ vive no contínuo, v45). `full_TGL_witness = False`
 83909  INALTERADO; E7 INALTERADO. β JAMAIS entra. Sem sorry, sem axiom.
 83910  Negativo honesto é resultado.
 83911  -/
 83912  
 83913  namespace TGLExt
 83914  
 83915  open Matrix
 83916  open scoped ComplexOrder MatrixOrder
 83917  
 83918  noncomputable section
 83919  
 83920  variable {Region : Type} {n : Type} [Fintype n] [DecidableEq n]
 83921  
 83922  /-! ## A — o termo canônico: Ψ = 1_abs seleciona a morada sem escolha -/
 83923  
 83924  /-- a densidade do Um absoluto: `ρ_Ψ = I/n` (Ω = I/√n, a unidade
 83925      normalizada como vetor GNS). -/
 83926  def absoluteRho (n : Type) [Fintype n] [DecidableEq n] : Matrix n n ℂ :=
 83927    Matrix.diagonal fun _ => (Fintype.card n : ℂ)⁻¹
 83928  
 83929  theorem absoluteRho_posDef [Nonempty n] : (absoluteRho n).PosDef := by
 83930    rw [absoluteRho, Matrix.posDef_diagonal_iff]
 83931    intro i
 83932    have h : (0 : ℝ) < ((Fintype.card n : ℝ))⁻¹ := by
 83933      have : 0 < Fintype.card n := Fintype.card_pos
 83934      positivity
 83935    have := Complex.zero_lt_real.mpr h
 83936    simpa using this
 83937  
 83938  theorem absoluteRho_trace [Nonempty n] : (absoluteRho n).trace = 1 := by
 83939    rw [absoluteRho, Matrix.trace_diagonal]
 83940    have hn : (Fintype.card n : ℂ) ≠ 0 := by
 83941      exact_mod_cast Fintype.card_ne_zero
 83942    simp [Finset.sum_const, Finset.card_univ, hn]
 83943  
 83944  /-- ★ O TERMO CANÔNICO: a identificação `Ψ = 1_abs` seleciona a regra do
 83945      campo SEM ESCOLHA — a subdeterminação (v57) resolvida PELA identificação.
 83946      `ω_Ψ(I) = 1` segue por `PsiHomeData.name_one` aplicado a este termo. -/
 83947  noncomputable def absoluteOneField (Region : Type) (n : Type) [Fintype n]
 83948      [DecidableEq n] [Nonempty n] : PsiHomeData Region n where
 83949    rho := fun _ => absoluteRho n
 83950    rho_posDef := fun _ => absoluteRho_posDef
 83951    rho_trace_one := fun _ => absoluteRho_trace
 83952  
 83953  /-- [KERNEL] ★ EXISTÊNCIA CANÔNICA (corolário do termo): o campo absoluto
 83954      habita `PsiHomeData` para toda rede de regiões — sem parâmetro algum. -/
 83955  theorem absoluteOneField_exists (Region : Type) (n : Type) [Fintype n]
 83956      [DecidableEq n] [Nonempty n] : Nonempty (PsiHomeData Region n) :=
 83957    ⟨absoluteOneField Region n⟩
 83958  
 83959  /-- [KERNEL] ★ O NOME DO UM É O TRAÇO: `ω_Ψ(a) = Tr(a)/n` — o estado
 83960      canônico, determinado pela identificação (nenhuma escolha). -/
 83961  theorem absoluteOne_name_eq_trace [Nonempty n] (O : Region)
 83962      (a : Matrix n n ℂ) :
 83963      (absoluteOneField Region n).name O a = (Fintype.card n : ℂ)⁻¹ * a.trace := by
 83964    show gibbs (absoluteRho n) a = (Fintype.card n : ℂ)⁻¹ * a.trace
 83965    rw [gibbs, absoluteRho]
 83966    rw [← Matrix.smul_one_eq_diagonal]
 83967    rw [Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul]
 83968    simp
 83969  
 83970  /-! ## B — o transporte do absoluto é trivial: sem contraste, sem curvatura -/
 83971  
 83972  theorem absoluteRho_commute (a : Matrix n n ℂ) :
 83973      Commute (absoluteRho n) a := by
 83974    rw [absoluteRho, ← Matrix.smul_one_eq_diagonal]
 83975    unfold Commute SemiconjBy
 83976    rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one]
 83977  
 83978  /-- [KERNEL] ★ O TRANSPORTE DO UM ABSOLUTO É TRIVIAL: `σ^Ψ_t = id` para
 83979      `Ψ = 1_abs` — o absoluto não tem contraste interno: sem fluxo modular,
 83980      sem dephasing, SEM CURVATURA. A gravidade é a curvatura da INSCRIÇÃO
 83981      (`q ≠ 0`), não do Um (o par do `excite_holonomy_flat`, v54). -/
 83982  theorem absoluteOne_flow_trivial [Nonempty n] (O : Region) (t : ℝ)
 83983      (a : Matrix n n ℂ) :
 83984      (absoluteOneField Region n).flow O t a = a := by
 83985    show sigma (absoluteRho n) t a = a
 83986    have hlog : Commute a (logRho (absoluteRho n)) :=
 83987      ((absoluteRho_commute a).cfc_real Real.log).symm
 83988    have hmp : Commute a (modPow (absoluteRho n) t) := by
 83989      unfold modPow
 83990      exact (hlog.smul_right _).exp_right
 83991    unfold sigma
 83992    rw [← hmp.eq, mul_assoc, modPow_mul_neg, mul_one]
 83993  
 83994  /-! ## C — a dinâmica canônica anula o Um: ker ≠ 0 DERIVADO -/
 83995  
 83996  /-- [KERNEL] ★ OS LOCKS-COMUTADORES ANULAM O UM: para a dinâmica canônica
 83997      da casa (curvatura-por-comutador, v48), `𝒟_Ψ(1_abs) = 0` — o Um está
 83998      no núcleo físico por construção, não por inserção. -/
 83999  theorem commutator_locks_annihilate_one (A B C : Matrix n n ℂ) :
 84000      excite A 1 = 0 ∧ excite B 1 = 0 ∧ excite C 1 = 0 :=
 84001    ⟨excite_one_zero A, excite_one_zero B, excite_one_zero C⟩
 84002  
 84003  /-- [KERNEL] ★ O NÚCLEO FÍSICO É NÃO-NULO PORQUE O UM O HABITA: a cláusula
 84004      "ker 𝒟 ≠ 0" da camada de Breuer é DERIVADA para a dinâmica canônica
 84005      (o habitante que garante a positividade do canto é o próprio 1_abs). -/
 84006  theorem commutator_kernel_inhabited [Nonempty n] (A : Matrix n n ℂ) :
 84007      excite A (1 : Matrix n n ℂ) = 0 ∧ (1 : Matrix n n ℂ) ≠ 0 := by
 84008    refine ⟨excite_one_zero A, fun h => ?_⟩
 84009    have := congrFun (congrFun h (Classical.arbitrary n)) (Classical.arbitrary n)
 84010    simp [Matrix.zero_apply] at this
 84011  
 84012  /-! ## D — o canto fixa o habitante: P_F Ω = Ω em Hilbert genérico -/
 84013  
 84014  /-- [KERNEL] ★ O CANTO FIXA O HABITANTE (∞-dim): se `𝒟 Ω = 0` então
 84015      `P_F Ω = Ω` — o requisito do operador (`P_{F,Ψ}Ω_Ψ = Ω_Ψ`: o Um está
 84016      no núcleo físico do transporte) como corolário de uma linha do v56. -/
 84017  theorem corner_fixes_inhabitant {H W : Type} [NormedAddCommGroup H]
 84018      [InnerProductSpace ℂ H] [CompleteSpace H] [NormedAddCommGroup W]
 84019      [NormedSpace ℂ W] (D : H →L[ℂ] W) {u : H} (hu : D u = 0) :
 84020      D.ker.starProjection u = u := by
 84021    rw [Submodule.starProjection_eq_self_iff]
 84022    exact hu
 84023  
 84024  end
 84025  
 84026  end TGLExt
 84027  ''',
 84028      "TGLExt/Bicommutant.lean":
 84029  r'''import TGLExt.MarkovTower
 84030  
 84031  set_option autoImplicit false
 84032  
 84033  /-!
 84034  # O bicomutante geral finito   [TGLExt — Degrau 1 (fecho)]
 84035  
 84036  O TEOREMA DO BICOMUTANTE para subálgebras-* arbitrárias de `Mₙ(ℂ)` agindo
 84037  em `H = Mₙ(ℂ)` por multiplicação à esquerda — a peça que faltava do
 84038  Degrau 1 (LeftRight.lean fez o caso `A = Mₙ` pleno):
 84039  
 84040  * (B1) RECONSTRUÇÃO: todo superoperador `Φ ∈ End(H)` é
 84041    `Σ_{k,l} L_{C^{kl}} R_{E_{kl}}` com `C^{kl} := Cmat Φ k l` — `End(H)`
 84042    é gerado por multiplicações à esquerda e à direita;
 84043  * (B2) EXTRAÇÃO: os coeficientes `C^{kl}` são únicos (lidos de volta);
 84044  * (B3) ESTRUTURA DO COMUTANTE: se `Φ` comuta com `L(A)`, cada `C^{kl}`
 84045    comuta com `A` em `Mₙ` — `L(A)′ ⊆ span{L_x R_y : x ∈ A′}`;
 84046  * (B4) COMPLEMENTO DE FROBENIUS: `W ⊕ W^⊥ = H` para todo submódulo,
 84047    SEM instância de produto interno (contagem de posto + definitude
 84048    do traço `Tr(xᴴx)`);
 84049  * (B5) REDUÇÃO: para `A` fechada por produto e estrela, o projetor de
 84050    Frobenius sobre `span A` comuta com `L(A)`;
 84051  * (B6) O TEOREMA: `1 ∈ A`, `A·A ⊆ A`, `Aᴴ = A` ⟹
 84052    `L(A)′′ = L(span_ℂ A)` — em dimensão finita o fecho de von Neumann
 84053    é o fecho LINEAR (a topologia é grátis).
 84054  
 84055  β NÃO entra: infraestrutura pura. Sem sorry, sem axiom.
 84056  Negativo honesto é resultado.
 84057  -/
 84058  
 84059  namespace TGLExt
 84060  
 84061  open Matrix
 84062  open scoped ComplexOrder
 84063  
 84064  noncomputable section
 84065  
 84066  variable {n : Type} [Fintype n] [DecidableEq n]
 84067  
 84068  /-! ## B1 — a matriz de coeficientes e a reconstrução -/
 84069  
 84070  omit [Fintype n] in
 84071  /-- A matriz de coeficientes `C^{kl}` de um superoperador `Φ ∈ End(Mₙ(ℂ))`:
 84072      `(Cmat Φ k l) i j = (Φ E_{jk}) i l`. -/
 84073  def Cmat (Φ : Module.End ℂ (Matrix n n ℂ)) (k l : n) : Matrix n n ℂ :=
 84074    Matrix.of fun i j => (Φ (Matrix.single j k 1)) i l
 84075  
 84076  omit [Fintype n] in
 84077  @[simp] theorem Cmat_apply (Φ : Module.End ℂ (Matrix n n ℂ)) (k l i j : n) :
 84078      Cmat Φ k l i j = (Φ (Matrix.single j k 1)) i l := rfl
 84079  
 84080  /-- [KERNEL] RECONSTRUÇÃO DE SUPEROPERADORES: todo `Φ ∈ End(H)`,
 84081      `H = Mₙ(ℂ)`, é soma `Σ_{k,l} L_{C^{kl}} R_{E_{kl}}` — o palco inteiro
 84082      é gerado pelas multiplicações à esquerda e à direita. -/
 84083  theorem end_reconstruction (Φ : Module.End ℂ (Matrix n n ℂ)) :
 84084      Φ = ∑ p : n × n, Lmul (Cmat Φ p.1 p.2) * Rmul (Matrix.single p.1 p.2 1) := by
 84085    refine (Matrix.stdBasis ℂ n n).ext fun pq => ?_
 84086    obtain ⟨p, q⟩ := pq
 84087    rw [Matrix.stdBasis_eq_single, LinearMap.sum_apply]
 84088    ext i j
 84089    rw [Matrix.sum_apply, Fintype.sum_eq_single ((q, j) : n × n)]
 84090    · simp only [Module.End.mul_apply, Lmul_apply, Rmul_apply,
 84091        Matrix.single_mul_single_same, Matrix.mul_single_apply_same,
 84092        mul_one, Cmat_apply]
 84093    · rintro ⟨k, l⟩ hkl
 84094      simp only [Module.End.mul_apply, Lmul_apply, Rmul_apply]
 84095      by_cases hk : q = k
 84096      · subst hk
 84097        have hl : j ≠ l := fun h => hkl (by rw [h])
 84098        rw [Matrix.single_mul_single_same, one_mul,
 84099          Matrix.mul_single_apply_of_ne (hbj := hl)]
 84100      · rw [Matrix.single_mul_single_of_ne (h := hk), mul_zero, Matrix.zero_apply]
 84101  
 84102  /-! ## B2 — unicidade/extração dos coeficientes -/
 84103  
 84104  /-- [KERNEL] EXTRAÇÃO: os coeficientes de `Σ L_{D^{kl}} R_{E_{kl}}` são
 84105      exatamente os `D^{kl}` — a decomposição de B1 é única. -/
 84106  theorem Cmat_of_sum (D : n → n → Matrix n n ℂ) (k₀ l₀ : n) :
 84107      Cmat (∑ p : n × n, Lmul (D p.1 p.2) * Rmul (Matrix.single p.1 p.2 1)) k₀ l₀
 84108        = D k₀ l₀ := by
 84109    ext i j
 84110    rw [Cmat_apply, LinearMap.sum_apply, Matrix.sum_apply,
 84111      Fintype.sum_eq_single ((k₀, l₀) : n × n)]
 84112    · simp only [Module.End.mul_apply, Lmul_apply, Rmul_apply,
 84113        Matrix.single_mul_single_same, Matrix.mul_single_apply_same, mul_one]
 84114    · rintro ⟨k, l⟩ hkl
 84115      simp only [Module.End.mul_apply, Lmul_apply, Rmul_apply]
 84116      by_cases hk : k₀ = k
 84117      · subst hk
 84118        have hl : l₀ ≠ l := fun h => hkl (by rw [h])
 84119        rw [Matrix.single_mul_single_same, one_mul,
 84120          Matrix.mul_single_apply_of_ne (hbj := hl)]
 84121      · rw [Matrix.single_mul_single_of_ne (h := hk), mul_zero, Matrix.zero_apply]
 84122  
 84123  /-! ## B3 — a estrutura do comutante -/
 84124  
 84125  /-- `a·E_{jk} = Σ_m (a m j) • E_{mk}`: multiplicar a matriz-unidade pela
 84126      esquerda põe a coluna `j` de `a` na coluna `k`. -/
 84127  theorem mul_single_one_eq_sum (a : Matrix n n ℂ) (j k : n) :
 84128      a * Matrix.single j k 1 = ∑ m, a m j • Matrix.single m k (1 : ℂ) := by
 84129    ext s t
 84130    rw [Matrix.sum_apply]
 84131    by_cases ht : t = k
 84132    · subst ht
 84133      rw [Matrix.mul_single_apply_same, mul_one,
 84134        Fintype.sum_eq_single s (fun m hm => by
 84135          rw [Matrix.smul_apply, Matrix.single_apply_of_row_ne hm, smul_zero]),
 84136        Matrix.smul_apply, Matrix.single_apply_same, smul_eq_mul, mul_one]
 84137    · rw [Matrix.mul_single_apply_of_ne (hbj := ht)]
 84138      refine (Finset.sum_eq_zero fun m _ => ?_).symm
 84139      rw [Matrix.smul_apply, Matrix.single_apply_of_col_ne _ _ (Ne.symm ht), smul_zero]
 84140  
 84141  /-- Os coeficientes de `L_a ∘ Φ`: multiplicação à esquerda em cada `C^{kl}`. -/
 84142  theorem Cmat_Lmul_left (a : Matrix n n ℂ) (Φ : Module.End ℂ (Matrix n n ℂ)) (k l : n) :
 84143      Cmat (Lmul a * Φ) k l = a * Cmat Φ k l := by
 84144    ext i j
 84145    simp only [Cmat_apply, Module.End.mul_apply, Lmul_apply, Matrix.mul_apply]
 84146  
 84147  /-- Os coeficientes de `Φ ∘ L_a`: multiplicação à direita em cada `C^{kl}`. -/
 84148  theorem Cmat_Lmul_right (a : Matrix n n ℂ) (Φ : Module.End ℂ (Matrix n n ℂ)) (k l : n) :
 84149      Cmat (Φ * Lmul a) k l = Cmat Φ k l * a := by
 84150    ext i j
 84151    rw [Cmat_apply, Module.End.mul_apply, Lmul_apply, mul_single_one_eq_sum a j k,
 84152      map_sum, Matrix.sum_apply, Matrix.mul_apply]
 84153    refine Finset.sum_congr rfl fun m _ => ?_
 84154    rw [map_smul, Matrix.smul_apply, smul_eq_mul, Cmat_apply, mul_comm]
 84155  
 84156  /-- [KERNEL] ESTRUTURA DO COMUTANTE: se `Φ` comuta com `L(A)`, cada
 84157      coeficiente `C^{kl}` comuta com `A` dentro de `Mₙ(ℂ)`. -/
 84158  theorem commutant_Cmat_comm {A : Set (Matrix n n ℂ)}
 84159      {Φ : Module.End ℂ (Matrix n n ℂ)} (hΦ : Φ ∈ commutantSet (Lmul '' A))
 84160      {a : Matrix n n ℂ} (ha : a ∈ A) (k l : n) :
 84161      a * Cmat Φ k l = Cmat Φ k l * a := by
 84162    have h : Lmul a * Φ = Φ * Lmul a := hΦ (Lmul a) ⟨a, ha, rfl⟩
 84163    calc a * Cmat Φ k l = Cmat (Lmul a * Φ) k l := (Cmat_Lmul_left a Φ k l).symm
 84164      _ = Cmat (Φ * Lmul a) k l := by rw [h]
 84165      _ = Cmat Φ k l * a := Cmat_Lmul_right a Φ k l
 84166  
 84167  /-- [KERNEL] `L(A)′ ⊆ span{L_x R_y : x ∈ A′}`: todo elemento do comutante
 84168      de `L(A)` é combinação linear de `L_x R_y` com `x` no comutante de `A`
 84169      em `Mₙ(ℂ)` — B1 + B3 em forma de span. -/
 84170  theorem exists_span_form {A : Set (Matrix n n ℂ)}
 84171      {Φ : Module.End ℂ (Matrix n n ℂ)} (hΦ : Φ ∈ commutantSet (Lmul '' A)) :
 84172      Φ ∈ Submodule.span ℂ {f : Module.End ℂ (Matrix n n ℂ) |
 84173        ∃ x y : Matrix n n ℂ, (∀ a ∈ A, a * x = x * a) ∧ f = Lmul x * Rmul y} := by
 84174    rw [end_reconstruction Φ]
 84175    exact sum_mem fun p _ => Submodule.subset_span
 84176      ⟨Cmat Φ p.1 p.2, Matrix.single p.1 p.2 1,
 84177        fun a ha => commutant_Cmat_comm hΦ ha p.1 p.2, rfl⟩
 84178  
 84179  /-! ## B4 — o complemento de Frobenius (sem instância de produto interno) -/
 84180  
 84181  omit [DecidableEq n] in
 84182  theorem frob_zero_left (x : Matrix n n ℂ) : frob 0 x = 0 := by
 84183    simp [frob]
 84184  
 84185  omit [DecidableEq n] in
 84186  theorem frob_zero_right (w : Matrix n n ℂ) : frob w 0 = 0 := by
 84187    simp [frob]
 84188  
 84189  omit [DecidableEq n] in
 84190  theorem frob_add_left (x y w : Matrix n n ℂ) :
 84191      frob (x + y) w = frob x w + frob y w := by
 84192    simp [frob, conjTranspose_add, add_mul]
 84193  
 84194  omit [DecidableEq n] in
 84195  theorem frob_add_right (w x y : Matrix n n ℂ) :
 84196      frob w (x + y) = frob w x + frob w y := by
 84197    simp [frob, mul_add]
 84198  
 84199  omit [DecidableEq n] in
 84200  /-- `frob` é ANTIlinear na primeira variável. -/
 84201  theorem frob_smul_left (c : ℂ) (x w : Matrix n n ℂ) :
 84202      frob (c • x) w = star c * frob x w := by
 84203    simp [frob, conjTranspose_smul, Matrix.smul_mul, smul_eq_mul]
 84204  
 84205  omit [DecidableEq n] in
 84206  /-- `frob` é linear na segunda variável. -/
 84207  theorem frob_smul_right (c : ℂ) (w x : Matrix n n ℂ) :
 84208      frob w (c • x) = c * frob w x := by
 84209    simp [frob, Matrix.mul_smul, smul_eq_mul]
 84210  
 84211  omit [DecidableEq n] in
 84212  /-- [KERNEL] A forma de Frobenius é DEFINIDA: `⟨x,x⟩ = 0 ↔ x = 0`
 84213      (via `Tr(xᴴx)` em anel star-ordenado — sem análise). -/
 84214  theorem frob_self_eq_zero_iff (x : Matrix n n ℂ) : frob x x = 0 ↔ x = 0 :=
 84215    Matrix.trace_conjTranspose_mul_self_eq_zero_iff
 84216  
 84217  /-- O complemento de Frobenius de um submódulo:
 84218      `W^⊥ = {x | ∀ w ∈ W, ⟨w,x⟩ = 0}`. -/
 84219  def frobOrtho (W : Submodule ℂ (Matrix n n ℂ)) : Submodule ℂ (Matrix n n ℂ) where
 84220    carrier := {x | ∀ w ∈ W, frob w x = 0}
 84221    add_mem' := fun {x y} hx hy w hw => by
 84222      rw [frob_add_right, hx w hw, hy w hw, add_zero]
 84223    zero_mem' := fun w _ => frob_zero_right w
 84224    smul_mem' := fun c x hx w hw => by rw [frob_smul_right, hx w hw, mul_zero]
 84225  
 84226  omit [DecidableEq n] in
 84227  theorem mem_frobOrtho {W : Submodule ℂ (Matrix n n ℂ)} {x : Matrix n n ℂ} :
 84228      x ∈ frobOrtho W ↔ ∀ w ∈ W, frob w x = 0 := Iff.rfl
 84229  
 84230  omit [DecidableEq n] in
 84231  /-- [KERNEL] `W ⊓ W^⊥ = ⊥`: a definitude mata a interseção. -/
 84232  theorem disjoint_frobOrtho (W : Submodule ℂ (Matrix n n ℂ)) :
 84233      Disjoint W (frobOrtho W) := by
 84234    rw [Submodule.disjoint_def]
 84235    intro x hxW hxO
 84236    exact (frob_self_eq_zero_iff x).mp (mem_frobOrtho.mp hxO x hxW)
 84237  
 84238  /-- O mapa de teste de Frobenius contra uma família finita de vetores. -/
 84239  def frobTest {d : ℕ} (v : Fin d → Matrix n n ℂ) :
 84240      Matrix n n ℂ →ₗ[ℂ] (Fin d → ℂ) where
 84241    toFun x i := frob (v i) x
 84242    map_add' x y := funext fun i => frob_add_right (v i) x y
 84243    map_smul' c x := funext fun i => frob_smul_right c (v i) x
 84244  
 84245  omit [DecidableEq n] in
 84246  /-- Quem aniquila cada gerador aniquila todo o gerado (a antilinearidade
 84247      na primeira variável atravessa o `span`). -/
 84248  theorem frob_eq_zero_of_span {d : ℕ} (v : Fin d → Matrix n n ℂ)
 84249      {x : Matrix n n ℂ} (hx : ∀ i, frob (v i) x = 0) {w : Matrix n n ℂ}
 84250      (hw : w ∈ Submodule.span ℂ (Set.range v)) : frob w x = 0 := by
 84251    induction hw using Submodule.span_induction with
 84252    | mem u hu => obtain ⟨i, rfl⟩ := hu; exact hx i
 84253    | zero => exact frob_zero_left x
 84254    | add u v _ _ ihu ihv => rw [frob_add_left, ihu, ihv, add_zero]
 84255    | smul c u _ ih => rw [frob_smul_left, ih, mul_zero]
 84256  
 84257  omit [DecidableEq n] in
 84258  /-- CONTAGEM DE POSTO: `dim H ≤ dim W + dim W^⊥` — rank-nullity aplicado
 84259      ao mapa de teste contra uma base de `W`. -/
 84260  theorem finrank_le_add_frobOrtho (W : Submodule ℂ (Matrix n n ℂ)) :
 84261      Module.finrank ℂ (Matrix n n ℂ)
 84262        ≤ Module.finrank ℂ W + Module.finrank ℂ (frobOrtho W) := by
 84263    obtain ⟨s, hs⟩ : ∃ s : Fin (Module.finrank ℂ W) → Matrix n n ℂ,
 84264        Submodule.span ℂ (Set.range s) = W := by
 84265      refine ⟨fun i => ((Module.finBasis ℂ W i : W) : Matrix n n ℂ), ?_⟩
 84266      have hcomp : (fun i => ((Module.finBasis ℂ W i : W) : Matrix n n ℂ))
 84267          = W.subtype ∘ (Module.finBasis ℂ W) := rfl
 84268      rw [hcomp, Set.range_comp, Submodule.span_image, Module.Basis.span_eq,
 84269        Submodule.map_top, Submodule.range_subtype]
 84270    have hker : LinearMap.ker (frobTest s) ≤ frobOrtho W := fun x hx =>
 84271      mem_frobOrtho.mpr fun w hw =>
 84272        frob_eq_zero_of_span s (fun i => congr_fun (LinearMap.mem_ker.mp hx) i)
 84273          (by rw [hs]; exact hw)
 84274    have hrn := LinearMap.finrank_range_add_finrank_ker (frobTest s)
 84275    have h1 := Submodule.finrank_le (LinearMap.range (frobTest s))
 84276    rw [Module.finrank_pi, Fintype.card_fin] at h1
 84277    have h2 := Submodule.finrank_mono hker
 84278    omega
 84279  
 84280  omit [DecidableEq n] in
 84281  /-- [KERNEL] O COMPLEMENTO DE FROBENIUS É COMPLEMENTO: `W ⊕ W^⊥ = H`,
 84282      sem instância de produto interno (disjunção + contagem de posto). -/
 84283  theorem isCompl_frobOrtho (W : Submodule ℂ (Matrix n n ℂ)) :
 84284      IsCompl W (frobOrtho W) :=
 84285    (Submodule.isCompl_iff_disjoint W (frobOrtho W)
 84286      (finrank_le_add_frobOrtho W)).mpr (disjoint_frobOrtho W)
 84287  
 84288  /-- O projetor de Frobenius sobre `W` (ao longo de `W^⊥`), como
 84289      endomorfismo de `H`. -/
 84290  def frobProj (W : Submodule ℂ (Matrix n n ℂ)) : Module.End ℂ (Matrix n n ℂ) :=
 84291    W.projection (frobOrtho W) (isCompl_frobOrtho W)
 84292  
 84293  omit [DecidableEq n] in
 84294  theorem frobProj_apply_of_mem_left {W : Submodule ℂ (Matrix n n ℂ)}
 84295      {x : Matrix n n ℂ} (hx : x ∈ W) : frobProj W x = x :=
 84296    Submodule.projection_apply_of_mem_left _ hx
 84297  
 84298  omit [DecidableEq n] in
 84299  theorem frobProj_apply_of_mem_ortho {W : Submodule ℂ (Matrix n n ℂ)}
 84300      {x : Matrix n n ℂ} (hx : x ∈ frobOrtho W) : frobProj W x = 0 :=
 84301    Submodule.projection_apply_of_mem_right _ hx
 84302  
 84303  omit [DecidableEq n] in
 84304  theorem frobProj_apply_mem (W : Submodule ℂ (Matrix n n ℂ)) (x : Matrix n n ℂ) :
 84305      frobProj W x ∈ W :=
 84306    Submodule.projection_apply_mem _ x
 84307  
 84308  omit [DecidableEq n] in
 84309  theorem sub_frobProj_mem (W : Submodule ℂ (Matrix n n ℂ)) (x : Matrix n n ℂ) :
 84310      x - frobProj W x ∈ frobOrtho W := by
 84311    have h := Submodule.projection_eq_self_sub_projection (isCompl_frobOrtho W) x
 84312    have h2 := Submodule.projection_apply_mem (isCompl_frobOrtho W).symm x
 84313    rw [h] at h2
 84314    exact h2
 84315  
 84316  /-! ## B5 — a redução: o projetor comuta com a álgebra -/
 84317  
 84318  omit [DecidableEq n] in
 84319  /-- `span A` é estável por multiplicação à esquerda por `A` (quando
 84320      `A·A ⊆ A`). -/
 84321  theorem span_mul_mem {A : Set (Matrix n n ℂ)}
 84322      (hmul : ∀ a ∈ A, ∀ b ∈ A, a * b ∈ A) {a : Matrix n n ℂ} (ha : a ∈ A)
 84323      {w : Matrix n n ℂ} (hw : w ∈ Submodule.span ℂ A) :
 84324      a * w ∈ Submodule.span ℂ A := by
 84325    induction hw using Submodule.span_induction with
 84326    | mem b hb => exact Submodule.subset_span (hmul a ha b hb)
 84327    | zero => rw [mul_zero]; exact Submodule.zero_mem _
 84328    | add u v _ _ ihu ihv => rw [mul_add]; exact Submodule.add_mem _ ihu ihv
 84329    | smul c u _ ih => rw [Matrix.mul_smul]; exact Submodule.smul_mem _ c ih
 84330  
 84331  omit [DecidableEq n] in
 84332  /-- `(span A)^⊥` é estável por multiplicação à esquerda por `A` (quando
 84333      `A` é fechada por estrela): `⟨s, a·t⟩ = ⟨aᴴ·s, t⟩ = 0`. -/
 84334  theorem frobOrtho_mul_mem {A : Set (Matrix n n ℂ)}
 84335      (hmul : ∀ a ∈ A, ∀ b ∈ A, a * b ∈ A) (hstar : ∀ a ∈ A, aᴴ ∈ A)
 84336      {a : Matrix n n ℂ} (ha : a ∈ A) {t : Matrix n n ℂ}
 84337      (ht : t ∈ frobOrtho (Submodule.span ℂ A)) :
 84338      a * t ∈ frobOrtho (Submodule.span ℂ A) := by
 84339    refine mem_frobOrtho.mpr fun s hs => ?_
 84340    have key : frob s (a * t) = frob (aᴴ * s) t := by
 84341      simp only [frob, conjTranspose_mul, conjTranspose_conjTranspose, mul_assoc]
 84342    rw [key]
 84343    exact mem_frobOrtho.mp ht (aᴴ * s) (span_mul_mem hmul (hstar a ha) hs)
 84344  
 84345  /-- [KERNEL] REDUÇÃO: para `A` fechada por produto e estrela, o projetor
 84346      de Frobenius sobre `span A` comuta com toda `L_a`, `a ∈ A` —
 84347      decomposição `x = w + t`, `a·w ∈ W`, `a·t ∈ W^⊥`. -/
 84348  theorem frobProj_comm_Lmul {A : Set (Matrix n n ℂ)}
 84349      (hmul : ∀ a ∈ A, ∀ b ∈ A, a * b ∈ A) (hstar : ∀ a ∈ A, aᴴ ∈ A)
 84350      {a : Matrix n n ℂ} (ha : a ∈ A) :
 84351      Lmul a * frobProj (Submodule.span ℂ A)
 84352        = frobProj (Submodule.span ℂ A) * Lmul a := by
 84353    refine LinearMap.ext fun x => ?_
 84354    simp only [Module.End.mul_apply, Lmul_apply]
 84355    have hsplit : a * x
 84356        = a * frobProj (Submodule.span ℂ A) x
 84357          + a * (x - frobProj (Submodule.span ℂ A) x) := by
 84358      rw [← mul_add]
 84359      congr 1
 84360      abel
 84361    rw [hsplit, map_add,
 84362      frobProj_apply_of_mem_left (span_mul_mem hmul ha (frobProj_apply_mem _ x)),
 84363      frobProj_apply_of_mem_ortho (frobOrtho_mul_mem hmul hstar ha (sub_frobProj_mem _ x)),
 84364      add_zero]
 84365  
 84366  /-! ## B6 — o teorema do bicomutante geral finito -/
 84367  
 84368  omit [Fintype n] [DecidableEq n] in
 84369  /-- O comutante é fechado por escalar (complemento aos lemas da semente
 84370      de Commutant.lean, aqui na álgebra `End(H)`). -/
 84371  theorem smul_mem_commutant {S : Set (Module.End ℂ (Matrix n n ℂ))}
 84372      {T : Module.End ℂ (Matrix n n ℂ)} (c : ℂ) (hT : T ∈ commutantSet S) :
 84373      c • T ∈ commutantSet S :=
 84374    fun s hs => by rw [mul_smul_comm, smul_mul_assoc, hT s hs]
 84375  
 84376  theorem Lmul_zero : Lmul (0 : Matrix n n ℂ) = 0 :=
 84377    LinearMap.ext fun x => by simp
 84378  
 84379  theorem Lmul_add (a b : Matrix n n ℂ) : Lmul (a + b) = Lmul a + Lmul b :=
 84380    LinearMap.ext fun x => by simp [add_mul]
 84381  
 84382  theorem Lmul_smul (c : ℂ) (a : Matrix n n ℂ) : Lmul (c • a) = c • Lmul a :=
 84383    LinearMap.ext fun x => by simp
 84384  
 84385  /-- [KERNEL] O TEOREMA DO BICOMUTANTE GERAL FINITO: para `A ⊆ Mₙ(ℂ)` com
 84386      `1 ∈ A`, `A·A ⊆ A` e `Aᴴ = A`, o bicomutante da representação padrão
 84387      é o fecho LINEAR: `L(A)′′ = L(span_ℂ A)`. Em dimensão finita o fecho
 84388      de von Neumann é grátis — a topologia não acrescenta nada. A prova:
 84389      `T ∈ L(A)′′` comuta com todo `R_b ∈ L(A)′`, logo `T = L_x` (LeftRight);
 84390      o projetor de Frobenius `p` sobre `span A` está em `L(A)′` (B4+B5),
 84391      logo `T` comuta com `p`; avaliando em `1`: `x = p x ∈ span A`. -/
 84392  theorem finite_bicommutant {A : Set (Matrix n n ℂ)}
 84393      (hone : (1 : Matrix n n ℂ) ∈ A)
 84394      (hmul : ∀ a ∈ A, ∀ b ∈ A, a * b ∈ A)
 84395      (hstar : ∀ a ∈ A, aᴴ ∈ A) :
 84396      commutantSet (commutantSet (Lmul '' A))
 84397        = Lmul '' (Submodule.span ℂ A : Set (Matrix n n ℂ)) := by
 84398    apply Set.Subset.antisymm
 84399    · intro T hT
 84400      have hsub : Set.range (Rmul (n := n)) ⊆ commutantSet (Lmul '' A) := by
 84401        rintro _ ⟨b, rfl⟩ _ ⟨a, -, rfl⟩
 84402        exact lmul_mul_rmul_comm a b
 84403      have hR : T ∈ commutantSet (Set.range (Rmul (n := n))) :=
 84404        commutant_antitone hsub hT
 84405      rw [commutant_range_Rmul] at hR
 84406      obtain ⟨x, rfl⟩ := hR
 84407      have h1W : (1 : Matrix n n ℂ) ∈ Submodule.span ℂ A := Submodule.subset_span hone
 84408      have hP : frobProj (Submodule.span ℂ A) ∈ commutantSet (Lmul '' A) := by
 84409        rintro _ ⟨a, ha, rfl⟩
 84410        exact frobProj_comm_Lmul hmul hstar ha
 84411      have hx := LinearMap.congr_fun (hT (frobProj (Submodule.span ℂ A)) hP) 1
 84412      simp only [Module.End.mul_apply, Lmul_apply, mul_one,
 84413        frobProj_apply_of_mem_left h1W] at hx
 84414      exact ⟨x, hx ▸ frobProj_apply_mem (Submodule.span ℂ A) x, rfl⟩
 84415    · rintro _ ⟨x, hx, rfl⟩
 84416      rw [SetLike.mem_coe] at hx
 84417      induction hx using Submodule.span_induction with
 84418      | mem a ha => exact subset_bicommutant _ ⟨a, ha, rfl⟩
 84419      | zero => rw [Lmul_zero]; exact zero_mem_commutant _
 84420      | add u v _ _ ihu ihv => rw [Lmul_add]; exact add_mem_commutant ihu ihv
 84421      | smul c u _ ih => rw [Lmul_smul]; exact smul_mem_commutant c ih
 84422  
 84423  end
 84424  
 84425  end TGLExt
 84426  ''',
 84427      "TGLExt/BisognanoWichmann.lean":
 84428  r'''import TGLExt.Ergodicity
 84429  
 84430  set_option autoImplicit false
 84431  set_option linter.unusedSectionVars false
 84432  
 84433  /-!
 84434  # Bisognano–Wichmann na face finita: a geometria do boost e o gerador
 84435    modular a 2π   [TGLExt — v47, o gate 4 do roadmap]
 84436  
 84437  O gate: "fluxo modular local = fluxo causal geométrico local". As DUAS
 84438  METADES kernelizáveis hoje:
 84439  
 84440  * **A GEOMETRIA DO BOOST** (a metade causal): `boost s` em 1+1
 84441    (coordenadas (x,t), forma de Minkowski η = diag(1,−1)):
 84442    - grupo a um parâmetro (`boost_zero`, `boost_add`);
 84443    - ISOMETRIA de Minkowski (`boost_preserves_eta`: BᵀηB = η) com det 1;
 84444    - os RAIOS NULOS são autodireções com dilatação `e^{±s}`
 84445      (`boost_null_expand/contract`) — **a MESMA forma exponencial da
 84446      escala do traço `τ∘θ_s = e^{−s}τ` (v45): a face geométrica da
 84447      escala de Takesaki** [leitura; a identificação física é o BW];
 84448    - PRESERVAÇÃO DA CUNHA (`boost_preserves_wedge`): `|t| < x` é
 84449      invariante — o boost é o fluxo causal DA cunha.
 84450  
 84451  * **O GERADOR MODULAR A 2π** (a metade modular): para o estado de Gibbs
 84452    `ρ = exp(−2π•K)` com `K` autoadjunto:
 84453    - `logRho_gibbs_boost`: `log ρ = −2π•K` (CFC.log_exp);
 84454    - `modPow_gibbs_boost`: `ρ^{it} = exp(−2πt·i•K)` — **o fluxo modular
 84455      percorre o grupo gerado por K com velocidade 2π** — a temperatura de
 84456      Unruh `T = 1/2π` (em unidades do gerador) como TEOREMA da face
 84457      finita;
 84458    - `sigma_gibbs_boost`: `σ_t = Ad(exp(−2πt·i•K))`.
 84459  
 84460  **HONESTIDADE.** A IDENTIFICAÇÃO das duas metades — K = gerador do boost
 84461  da cunha na AQFT genuína, Δ^{it}_W = U(Λ_W(2πt)) — é o teorema de
 84462  Bisognano–Wichmann [KNOWN, 1975/76, campos de Wightman; wedges]. O que
 84463  segue ABERTO (o resíduo real do gate 4): a identificação ALÉM das cunhas
 84464  (regiões gerais/não-Killing — a rota nomeada é inclusões modulares
 84465  meio-laterais de Wiesbrock/CGMA de Buchholz–Summers, §16 do
 84466  TGL_COCYCLE_GRAVITON_PLANE_EXACTNESS.md) e a reconstrução da métrica a
 84467  partir dos dados modulares. Aqui vivem as duas metades EM KERNEL, com a
 84468  costura declarada. β JAMAIS entra. Sem sorry, sem axiom. Negativo
 84469  honesto é resultado.
 84470  -/
 84471  
 84472  namespace TGLExt
 84473  
 84474  open Matrix NormedSpace
 84475  
 84476  noncomputable section
 84477  
 84478  /-! ## A — a geometria do boost (a metade causal) -/
 84479  
 84480  /-- O BOOST em 1+1, coordenadas (x, t):
 84481      `B(s) = [[cosh s, sinh s], [sinh s, cosh s]]`. -/
 84482  def boost (s : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
 84483    !![Real.cosh s, Real.sinh s; Real.sinh s, Real.cosh s]
 84484  
 84485  /-- A forma de Minkowski `η = diag(1, −1)` (assinatura x²−t²). -/
 84486  def minkEta : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
 84487  
 84488  /-- `B(0) = 1`. -/
 84489  theorem boost_zero : boost 0 = 1 := by
 84490    unfold boost
 84491    ext i j
 84492    fin_cases i <;> fin_cases j <;> simp
 84493  
 84494  /-- [KERNEL] LEI DE GRUPO DO BOOST: `B(s)·B(t) = B(s+t)` — o fluxo causal
 84495      da cunha é um grupo a um parâmetro (adição hiperbólica). -/
 84496  theorem boost_add (s t : ℝ) : boost s * boost t = boost (s + t) := by
 84497    unfold boost
 84498    ext i j
 84499    fin_cases i <;> fin_cases j <;>
 84500      simp [Matrix.mul_apply, Fin.sum_univ_two, Real.cosh_add, Real.sinh_add] <;>
 84501      ring
 84502  
 84503  /-- [KERNEL] O BOOST É ISOMETRIA DE MINKOWSKI: `B(s)ᵀ·η·B(s) = η` —
 84504      a causalidade é preservada (cosh² − sinh² = 1). -/
 84505  theorem boost_preserves_eta (s : ℝ) :
 84506      (boost s)ᵀ * minkEta * boost s = minkEta := by
 84507    unfold boost minkEta
 84508    ext i j
 84509    fin_cases i <;> fin_cases j <;>
 84510      simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two] <;>
 84511      nlinarith [Real.cosh_sq_sub_sinh_sq s]
 84512  
 84513  /-- [KERNEL] `det B(s) = 1`: orientação preservada (isometria própria). -/
 84514  theorem boost_det (s : ℝ) : (boost s).det = 1 := by
 84515    unfold boost
 84516    rw [Matrix.det_fin_two_of]
 84517    nlinarith [Real.cosh_sq_sub_sinh_sq s]
 84518  
 84519  /-- [KERNEL] ★ O RAIO NULO FUTURO DILATA: `B(s)·(1,1) = e^s·(1,1)` — o
 84520      horizonte é autodireção do boost com autovalor `e^s`. A MESMA forma
 84521      exponencial da escala do traço `τ∘θ_s = e^{−s}τ` (v45): a face
 84522      geométrica da escala de Takesaki. -/
 84523  theorem boost_null_expand (s : ℝ) :
 84524      (boost s).mulVec ![1, 1] = Real.exp s • ![1, 1] := by
 84525    unfold boost
 84526    funext i
 84527    fin_cases i <;>
 84528      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, ← Real.cosh_add_sinh]
 84529  
 84530  /-- [KERNEL] ★ O RAIO NULO PASSADO CONTRAI: `B(s)·(1,−1) = e^{−s}·(1,−1)`. -/
 84531  theorem boost_null_contract (s : ℝ) :
 84532      (boost s).mulVec ![1, -1] = Real.exp (-s) • ![1, -1] := by
 84533    unfold boost
 84534    funext i
 84535    fin_cases i <;>
 84536      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;>
 84537      rw [← Real.cosh_sub_sinh] <;> ring
 84538  
 84539  /-- [KERNEL] ★ O BOOST PRESERVA A CUNHA: `|t| < x ⟹ |t'| < x'` — a cunha
 84540      direita `W = {(x,t) : |t| < x}` é invariante pelo seu fluxo causal
 84541      (nas coordenadas nulas `u = x+t`, `v = x−t`: `u' = e^s u > 0`,
 84542      `v' = e^{−s} v > 0`). -/
 84543  theorem boost_preserves_wedge (s x t : ℝ) (h : |t| < x) :
 84544      |(boost s).mulVec ![x, t] 1| < (boost s).mulVec ![x, t] 0 := by
 84545    have hu : 0 < x + t := by
 84546      rcases abs_lt.mp h with ⟨h1, _⟩
 84547      linarith
 84548    have hv : 0 < x - t := by
 84549      rcases abs_lt.mp h with ⟨_, h2⟩
 84550      linarith
 84551    have hx' : (boost s).mulVec ![x, t] 0 = Real.cosh s * x + Real.sinh s * t := by
 84552      unfold boost
 84553      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
 84554    have ht' : (boost s).mulVec ![x, t] 1 = Real.sinh s * x + Real.cosh s * t := by
 84555      unfold boost
 84556      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
 84557    rw [hx', ht', abs_lt]
 84558    constructor
 84559    · have hkey : 0 < Real.exp s * (x + t) := mul_pos (Real.exp_pos s) hu
 84560      rw [← Real.cosh_add_sinh] at hkey
 84561      nlinarith
 84562    · have hkey : 0 < Real.exp (-s) * (x - t) := mul_pos (Real.exp_pos (-s)) hv
 84563      rw [← Real.cosh_sub_sinh] at hkey
 84564      nlinarith
 84565  
 84566  /-! ## B — o gerador modular a 2π (a metade modular) -/
 84567  
 84568  variable {n : Type} [Fintype n] [DecidableEq n]
 84569  
 84570  section TwoPiGenerator
 84571  
 84572  open scoped Matrix.Norms.L2Operator
 84573  
 84574  /-- [KERNEL] O GERADOR DO ESTADO DE GIBBS: `log(exp(−2π•K)) = −2π•K` —
 84575      o logaritmo modular do estado térmico devolve o gerador na
 84576      normalização de Unruh (CFC.log_exp sobre o autoadjunto real-escalado). -/
 84577  theorem logRho_gibbs_boost (K : Matrix n n ℂ) (hK : IsSelfAdjoint K) :
 84578      logRho (exp ((-(2 * Real.pi) : ℝ) • K)) = (-(2 * Real.pi) : ℝ) • K := by
 84579    have hsa : IsSelfAdjoint ((-(2 * Real.pi) : ℝ) • K) := by
 84580      rw [IsSelfAdjoint, star_smul, star_trivial]
 84581      exact congrArg _ hK
 84582    have h : logRho (exp ((-(2 * Real.pi) : ℝ) • K)) =
 84583        CFC.log (exp ((-(2 * Real.pi) : ℝ) • K)) := rfl
 84584    rw [h]
 84585    exact CFC.log_exp _ hsa
 84586  
 84587  /-- [KERNEL] ★ O FLUXO MODULAR PERCORRE K A VELOCIDADE 2π:
 84588      `ρ^{it} = exp(−2πt·i•K)` para `ρ = exp(−2π•K)` — a metade modular do
 84589      BW na face finita: o parâmetro modular `t` é o parâmetro do grupo
 84590      gerado por `K` reescalado por 2π (a temperatura de Unruh `1/2π`).
 84591      A identificação `K = gerador do boost da cunha` é [KNOWN, BW 1975/76]
 84592      na AQFT genuína; além das cunhas segue ABERTA. -/
 84593  theorem modPow_gibbs_boost (K : Matrix n n ℂ) (hK : IsSelfAdjoint K) (t : ℝ) :
 84594      modPow (exp ((-(2 * Real.pi) : ℝ) • K)) t
 84595        = exp ((((-(2 * Real.pi) * t : ℝ) : ℂ) * Complex.I) • K) := by
 84596    unfold modPow
 84597    rw [logRho_gibbs_boost K hK]
 84598    have htower : (-(2 * Real.pi) : ℝ) • K = ((-(2 * Real.pi) : ℝ) : ℂ) • K := by
 84599      rw [← algebraMap_smul ℂ (-(2 * Real.pi) : ℝ) K]
 84600      norm_num
 84601    rw [htower, smul_smul]
 84602    congr 2
 84603    push_cast
 84604    ring
 84605  
 84606  /-- [KERNEL] O FLUXO DO ESTADO TÉRMICO É A CONJUGAÇÃO PELO GRUPO DE K:
 84607      `σ_t(a) = e^{−2πt·i•K} · a · e^{2πt·i•K}` — a dinâmica modular do
 84608      Gibbs é EXATAMENTE o fluxo gerado por K (Ad do grupo a velocidade 2π). -/
 84609  theorem sigma_gibbs_boost (K : Matrix n n ℂ) (hK : IsSelfAdjoint K)
 84610      (t : ℝ) (a : Matrix n n ℂ) :
 84611      sigma (exp ((-(2 * Real.pi) : ℝ) • K)) t a
 84612        = exp ((((-(2 * Real.pi) * t : ℝ) : ℂ) * Complex.I) • K) * a
 84613          * exp ((((2 * Real.pi * t : ℝ) : ℂ) * Complex.I) • K) := by
 84614    unfold sigma
 84615    rw [modPow_gibbs_boost K hK t, modPow_gibbs_boost K hK (-t)]
 84616    have harg : (-(2 * Real.pi) * -t : ℝ) = 2 * Real.pi * t := by ring
 84617    rw [harg]
 84618  
 84619  end TwoPiGenerator
 84620  
 84621  end
 84622  
 84623  end TGLExt
 84624  ''',
 84625      "TGLExt/Cocycle.lean":
 84626  r'''import TGLExt.ModularFlow
 84627  import TGLExt.SMatrix
 84628  
 84629  set_option autoImplicit false
 84630  
 84631  /-!
 84632  # O cociclo de Connes na sombra finita   [TGLExt — a face finita do Lema 3]
 84633  
 84634  O cociclo de Connes `[Dφ : Dψ]_t := φ^{it}·ψ^{-it}` entre dois estados de
 84635  `Mₙ(ℂ)`, montado sobre o fluxo modular de `ModularFlow.lean`. Provamos
 84636  [KERNEL], com φ/ψ/χ GENÉRICOS:
 84637  
 84638  * (C0) trivialidades: `[Dφ:Dφ]_t = 1` e `[Dφ:Dψ]_0 = 1`;
 84639  * (E1) COLAGEM MULTIPLICATIVA (chain rule de Connes):
 84640    `[Dφ:Dψ]_t · [Dψ:Dχ]_t = [Dφ:Dχ]_t`;
 84641  * (E4) holonomia do triângulo: `[Dφ:Dψ]_t · [Dψ:Dχ]_t · [Dχ:Dφ]_t = 1`;
 84642  * (E2) IDENTIDADE TEMPORAL σ-TORCIDA — a lei estrutural do cociclo:
 84643    `u_{s+t} = u_s · σ^ψ_s(u_t)`;
 84644  * (U) unitariedade: `(u_t)ᴴ = [Dψ:Dφ]_t` e `u_t ∈ unitary`;
 84645  * (E3c) gerador no caso comutante: `u_t = exp(it·(log φ − log ψ))`;
 84646  * (E6) COVARIÂNCIA UNITÁRIA: `[D(VφVᴴ) : D(VψVᴴ)]_t = V·[Dφ:Dψ]_t·Vᴴ` —
 84647    conjugar os ESTADOS é conjugar o COCICLO (rota: `logRho_conj` pelo
 84648    cálculo funcional contínuo, `StarAlgHomClass.map_cfc` + automorfismo
 84649    interno `Unitary.conjStarAlgAut`; depois `Matrix.exp_conj`).
 84650  
 84651  **HONESTIDADE.** Isto é a SOMBRA FINITA das leis do cociclo de Connes: o
 84652  v16 da casa as verificou numericamente (~1e-15) e aqui elas viram KERNEL.
 84653  O levantamento GLOBAL — III₁ genuína sem projeções minimais, hipóteses
 84654  U/T1/T3, covariância do cociclo ⟹ `G_μν + Λg_μν = 8πG·𝒫_μν[K_∂]` — SEGUE
 84655  sendo O TEOREMA ABERTO do programa: este arquivo NÃO o fecha; fecha o
 84656  esqueleto algébrico da sua face finita. PosDef entra só onde o cálculo
 84657  funcional exige (E6); β JAMAIS entra. Sem sorry, sem axiom. Negativo
 84658  honesto é resultado.
 84659  -/
 84660  
 84661  namespace TGLExt
 84662  
 84663  open Matrix NormedSpace
 84664  open scoped ComplexOrder MatrixOrder
 84665  
 84666  noncomputable section
 84667  
 84668  variable {n : Type} [Fintype n] [DecidableEq n] (phi psi chi : Matrix n n ℂ)
 84669  
 84670  /-- O COCICLO DE CONNES na sombra finita: `[Dφ : Dψ]_t = φ^{it}·ψ^{-it}` —
 84671      a derivada de Radon–Nikodym não-comutativa entre os estados φ e ψ,
 84672      escrita com os unitários modulares `modPow` de `ModularFlow.lean`. -/
 84673  def cocycle (t : ℝ) : Matrix n n ℂ := modPow phi t * modPow psi (-t)
 84674  
 84675  /-! ## C0 — trivialidades -/
 84676  
 84677  /-- [KERNEL] `[Dφ:Dφ]_t = 1`: o cociclo de um estado consigo mesmo é trivial. -/
 84678  theorem cocycle_self (t : ℝ) : cocycle phi phi t = 1 :=
 84679    modPow_mul_neg phi t
 84680  
 84681  /-- [KERNEL] `[Dφ:Dψ]_0 = 1`: em `t = 0` nada foi transportado. -/
 84682  theorem cocycle_zero : cocycle phi psi 0 = 1 := by
 84683    simp only [cocycle, neg_zero, modPow_zero, mul_one]
 84684  
 84685  /-! ## E1 — colagem multiplicativa (chain rule de Connes) -/
 84686  
 84687  /-- [KERNEL] CHAIN RULE DE CONNES: `[Dφ:Dψ]_t · [Dψ:Dχ]_t = [Dφ:Dχ]_t` —
 84688      as derivadas de Radon–Nikodym modulares COLAM multiplicativamente
 84689      através do estado intermediário. -/
 84690  theorem cocycle_chain (t : ℝ) :
 84691      cocycle phi psi t * cocycle psi chi t = cocycle phi chi t := by
 84692    simp only [cocycle]
 84693    calc modPow phi t * modPow psi (-t) * (modPow psi t * modPow chi (-t))
 84694        = modPow phi t * ((modPow psi (-t) * modPow psi t) * modPow chi (-t)) := by
 84695          simp only [mul_assoc]
 84696      _ = modPow phi t * modPow chi (-t) := by
 84697          rw [modPow_neg_mul, one_mul]
 84698  
````
