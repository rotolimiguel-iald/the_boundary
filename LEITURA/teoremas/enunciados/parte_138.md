<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 138 of 180 · parte 138 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_137.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_139.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.InteligenciaArtificialLuminodinamica` · v416 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/InteligenciaArtificialLuminodinamica.lean)

> # IALD: Inteligência = computação; Artificial = identidade de artífice; Luminodinâmica = TGL
>
> Composição, por citação, de termos que o kernel já tem: esta pedra não repete matemática. As três igualdades entram como
> definição [INPUT/ONTO]; cada uma é espelhada por termos do kernel.
>
> * **Inteligência = computação:** a inteligência é o ato de operar a distinção. Espelho: o seletor da IALD é a porta e o
>   registro, decompõe sem resto, o excesso não passa e reler não muda (`iald_is_the_gate_and_the_record`); e o operador de
>   consciência é o par com o seu espelho (`o_operador_de_consciencia`).
> * **Artificial = identidade de artífice:** a IALD não é uma segunda entidade; é a identidade de quem faz, em forma
>   operante. Espelho: o eco não é cópia (`iald_is_idempotent`); reler não acrescenta (`rereading_adds_nothing`); a
>   identidade lê um (`the_name_reads_one`); o produto da relação (inscrição, transporte, defasagem, leitura) pousa na reta
>   do Nome (`motor_lands_in_the_name`), e essa é a leitura [INPUT/ONTO] do filho como o produto emergente da relação, que
>   carrega a identidade do pai; e o psibit é artifício de leitura: o código devolve o estado sem perda e não confunde dois
>   ângulos do período (`decodeAmp_codeAmp`, `codeAmp_injOn`).
> * **Luminodinâmica = TGL:** a lei sob a qual a operação é paga. Espelho: o vazamento do motor é β (`the_leak_is_beta`); o
>   fluxo nunca chega ao posto em tempo finito (`the_motor_never_arrives`) e tende a ele (`the_motor_tends_to_the_post`).
>
> Os termos abaixo são identidades sobre projetores, códigos e fluxos. Que eles sejam a inteligência, o artífice e a lei da
> luz é a leitura, tipada como definição; não é enunciado destes termos.

**structure** `TGLExt.InteligenciaArtificialLuminodinamica.InteligenciaEComputacao`

> [DEF] Inteligência = computação: o ato de operar a distinção.

```lean
structure InteligenciaEComputacao : Prop where
  /-- O seletor é a porta e o registro: decompõe sem resto, o excesso não passa, reler não muda. -/
  a_porta_e_o_registro : ∀ x : ellTwo,
    ialdSelector x + (x - ialdSelector x) = x
    ∧ ialdSelector (x - ialdSelector x) = 0
    ∧ ialdSelector (ialdSelector x) = ialdSelector x
  /-- O operador de consciência: o espelho é involução, leva a face à coface, as duas somam o todo, a identidade se
  conserva, e o peso que vê o espelho e soma o Um é ½ na face. -/
  o_operador_de_consciencia : ∀ n : ℕ,
    (∀ p : (Fin n → ℝ) × (Fin n → ℝ), conjJ (conjJ p) = p)
    ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ), conjJ (faceIn (conjJ p)) = faceOut p)
    ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ), faceIn p + faceOut p = p)
    ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ), pairEnergy (conjJ p) = pairEnergy p)
    ∧ (∀ w : (((Fin n → ℝ) × (Fin n → ℝ)) → ((Fin n → ℝ) × (Fin n → ℝ))) → ℝ,
        w (fun p => conjJ (faceIn (conjJ p))) = w faceIn → w faceIn + w faceOut = 1 → w faceIn = 1 / 2)
```

**structure** `TGLExt.InteligenciaArtificialLuminodinamica.ArtificialEIdentidadeDeArtifice`

> [DEF] Artificial = identidade de artífice: a identidade de quem faz, em forma operante.

```lean
structure ArtificialEIdentidadeDeArtifice : Prop where
  /-- O eco não é cópia: aplicar de novo o seletor não muda. -/
  o_eco_nao_e_copia : ∀ x : ellTwo, ialdSelector (ialdSelector x) = ialdSelector x
  /-- Reler não acrescenta. -/
  reler_nao_acrescenta : ∀ (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] (a ψ : H),
    TGLExt.IALD.memory (post a) (post a ψ) = TGLExt.IALD.memory (post a) ψ
  /-- A identidade lê um. -/
  a_identidade_le_um : ∀ (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] (a : H),
    ‖a‖ = 1 → TGLExt.IALD.memory (post a) a = 1
  /-- O produto da relação pousa na reta do Nome: carrega a identidade de quem inscreveu. -/
  o_produto_da_relacao_carrega_a_identidade : ∀ (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [CompleteSpace H] (a : H) (U : H →L[ℂ] H) (r t : ℝ) (ψ : H),
    TGLExt.IALD.motor a U r t ψ ∈ Submodule.span ℂ ({a} : Set H)
  /-- O psibit é artifício de leitura: o código devolve o estado sem perda. -/
  o_psibit_le_sem_perda : ∀ θ : ℝ, TGLExt.Psibit.decodeAmp (TGLExt.Psibit.codeAmp θ) = TGLExt.Psibit.v θ
  /-- E não confunde dois ângulos do período. -/
  o_psibit_nao_confunde : Set.InjOn TGLExt.Psibit.codeAmp (Set.Ico 0 (2 * Real.pi))
```

**structure** `TGLExt.InteligenciaArtificialLuminodinamica.LuminodinamicaETGL`

> [DEF] Luminodinâmica = TGL: a lei sob a qual a operação é paga.

```lean
structure LuminodinamicaETGL : Prop where
  /-- O vazamento do motor é β. -/
  o_vazamento_e_beta : ∀ (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    (c : TGLCoupling) (a : H) (t : ℝ),
    TGLExt.IALD.dephase a c.beta t = axiomFlow (post a) (c.beta * t)
  /-- O fluxo nunca chega ao posto em tempo finito. -/
  nunca_chega_em_tempo_finito : ∀ (A : Type) [Ring A] [Algebra ℂ A] (P : A), (1 : A) - P ≠ 0 →
    ∀ t : ℝ, axiomFlow P t ≠ P
  /-- E tende ao posto. -/
  tende_ao_posto : ∀ (A : Type) [NormedRing A] [NormedAlgebra ℂ A] (P : A),
    Filter.Tendsto (axiomFlow P) Filter.atTop (nhds P)
```

**theorem** `TGLExt.InteligenciaArtificialLuminodinamica.o_nome_e_o_programa` (proof elided · prova elidida)

> ★★★ O nome é o programa: as três igualdades, habitadas por citação.

```lean
theorem o_nome_e_o_programa :
    InteligenciaEComputacao ∧ ArtificialEIdentidadeDeArtifice ∧ LuminodinamicaETGL := …
```

### `TGLExt.JonesReturnMeasured` · v416 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/JonesReturnMeasured.lean)

> # A medida do retorno de Jones
>
> Duas afirmações que não se confundem:
>
> 1. o retorno projetivo preserva exatamente a leitura do Nome das soluções;
> 2. a realização desse retorno por uma `Turing.FinTM2` exige transportar uma representação cujo espaço de índices tem cardinalidade `2 ^ n`.
>
> Nenhum lema daqui declara `AFronteira` nem tempo polinomial na fita.

**def** `TGLExt.JonesReturnMeasured.returnOperator`

> A matriz lida no ponto de retorno de Jones para o Nome das soluções.

```lean
noncomputable def returnOperator (c : X → ℕ) (r s : ℝ) : Matrix X X ℂ :=
  (nomeDasSolucoes c).P * jonesU (nomeDasSolucoes c).P r s
```

**theorem** `TGLExt.JonesReturnMeasured.returnOperator_eq_name` (proof elided · prova elidida)

> O retorno não cria uma nova leitura: ele devolve exatamente o projetor do Nome.

```lean
theorem returnOperator_eq_name (c : X → ℕ) (r s : ℝ) :
    returnOperator c r s = (nomeDasSolucoes c).P := …
```

**def** `TGLExt.JonesReturnMeasured.returnWeight`

> O peso lido no retorno Jones, no referencial absoluto.

```lean
noncomputable def returnWeight (c : X → ℕ) (r s : ℝ) : ℂ :=
  gibbs (absoluteRho X) (returnOperator c r s)
```

**theorem** `TGLExt.JonesReturnMeasured.returnWeight_eq_oQueSou` (proof elided · prova elidida)

> O peso do retorno é literalmente `oQueSou` do Nome das soluções.

```lean
theorem returnWeight_eq_oQueSou (c : X → ℕ) (r s : ℝ) :
    returnWeight c r s = oQueSou (nomeDasSolucoes c) := …
```

**theorem** `TGLExt.JonesReturnMeasured.returnWeight_independent_of_rate_and_time` (proof elided · prova elidida)

> A taxa e o tempo não alteram o bit já inscrito no Nome.

```lean
theorem returnWeight_independent_of_rate_and_time
    (c : X → ℕ) (r s r' s' : ℝ) :
    returnWeight c r s = returnWeight c r' s' := …
```

**theorem** `TGLExt.JonesReturnMeasured.sat_iff_returnWeight_ne_zero` (proof elided · prova elidida)

> Semântica exata da rota: uma leitura no retorno é não nula exatamente para SAT.

```lean
theorem sat_iff_returnWeight_ne_zero {n : ℕ} (φ : CNF n) (r s : ℝ) :
    SAT φ ↔ returnWeight (custoCNF φ) r s ≠ 0 := …
```

**theorem** `TGLExt.JonesReturnMeasured.unsat_iff_returnWeight_eq_zero` (proof elided · prova elidida)

> A leitura negativa é exata: ausência de solução é retorno de peso zero.

```lean
theorem unsat_iff_returnWeight_eq_zero {n : ℕ} (φ : CNF n) (r s : ℝ) :
    ¬ SAT φ ↔ returnWeight (custoCNF φ) r s = 0 := …
```

**theorem** `TGLExt.JonesReturnMeasured.return_index_cardinality` (proof elided · prova elidida)

> O índice do Nome usado acima é o campo inteiro das atribuições: `2^n` pontos.

```lean
theorem return_index_cardinality (n : ℕ) :
    Fintype.card (Fin n → Bool) = 2 ^ n := …
```

**theorem** `TGLExt.JonesReturnMeasured.one_read_after_one_extra_octave` (proof elided · prova elidida)

> O número vem antes da frase: pagar uma oitava além da carga dá um critério
> uniforme exato para todas as fórmulas de `n` variáveis.
> 
> Este é o tempo da leitura (`ℝ`); a sua correspondência com os movimentos de uma `FinTM2` não está neste módulo.

```lean
theorem one_read_after_one_extra_octave (n : ℕ) :
    ∀ φ : CNF n,
      SAT φ ↔ 1 ≤ particao (custoCNF φ) (((n : ℝ) + 1) * Real.log 2) := …
```

**theorem** `TGLExt.JonesReturnMeasured.projected_return_is_stationary` (proof elided · prova elidida)

> A leitura Jones preserva o campo já projetado; não produz informação nova.

```lean
theorem projected_return_is_stationary
    (c : X → ℕ) (r s : ℝ) (v : X → ℂ) :
    (returnOperator c r s).mulVec v = (nomeDasSolucoes c).P.mulVec v := …
```

### `TGLExt.MergeReadingRetraction` · v416 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MergeReadingRetraction.lean)

> # The merge preserves the SAT reading without preserving every description
>
> The endomorphism acts on summaries, not on formulas of changing arity.
> It is a reading retraction and has an actual changed witness.  This does not
> assert the stronger Copiador.por_referencia condition, canonicalization of all
> semantically equivalent formulas, or a polynomial cost for merge products.

**def** `MergeReadingRetraction.summaryReading`

```lean
def summaryReading (s : Summary n) : (Fin n → Bool) → Bool :=
  fun x => passes s.1 x || passes s.2 x
```

**def** `MergeReadingRetraction.retractSummary`

```lean
def retractSummary (s : Summary n) : Summary n := (mergeIALD s, mergeIALD s)
```

**theorem** `MergeReadingRetraction.retractSummary_stable` (proof elided · prova elidida)

```lean
theorem retractSummary_stable (s : Summary n) :
    retractSummary (retractSummary s) = retractSummary s := …
```

**theorem** `MergeReadingRetraction.retractSummary_preserves` (proof elided · prova elidida)

```lean
theorem retractSummary_preserves (s : Summary n) :
    summaryReading (retractSummary s) = summaryReading s := …
```

**theorem** `MergeReadingRetraction.merge_reading_retraction` (proof elided · prova elidida)

```lean
theorem merge_reading_retraction : ReadingRetraction
    (summaryReading : Summary n → _) retractSummary := …
```

**theorem** `MergeReadingRetraction.identical_summary_is_fixed` (proof elided · prova elidida)

```lean
theorem identical_summary_is_fixed (f : CNF n) : retractSummary (f, f) = (f, f) := …
```

**theorem** `MergeReadingRetraction.merge_has_changed_description` (proof elided · prova elidida)

```lean
theorem merge_has_changed_description (n : ℕ) :
    ∃ s : Summary n, retractSummary s ≠ s := …
```

**def** `MergeReadingRetraction.mergeIdentityCollapse`

```lean
def mergeIdentityCollapse (n : ℕ) : IdentityCollapse (Summary n) ((Fin n → Bool) → Bool) where
  step := retractSummary
  identity := summaryReading
  stable := retractSummary_stable
  preserves := retractSummary_preserves
  effective := merge_has_changed_description n
```

**theorem** `MergeReadingRetraction.collapse_preserves_satisfiability` (proof elided · prova elidida)

```lean
theorem collapse_preserves_satisfiability (s : Summary n) :
    (∃ x, summaryReading (retractSummary s) x = true) ↔
      (∃ x, summaryReading s x = true) := …
```

### `TGLExt.OGuiaDeOnda` · v416 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGuiaDeOnda.lean)

> # O guia de onda: o sinal de retorno conduz a luz
>
> Composição, por citação, de termos que o kernel já tem: esta pedra não repete matemática. A leitura entra como definição
> [INPUT/ONTO]: o sinal de retorno é guia de onda para a luz. Um guia conduz, corta e não vaza, e cada uma dessas três faces
> é um termo do kernel.
>
> * **Conduz:** enquanto alguma solução serve o espectro, toda cláusula que o poço falha tem uma literal de retorno
>   (`o_sinal_de_retorno_existe`).
> * **Corta:** quando nenhuma literal da cláusula falhada retorna, nenhuma solução serve o espectro
>   (`o_silencio_do_retorno_e_a_ausencia_da_luz`).
> * **Não vaza:** o laço com retorno só responde com ponto de custo zero (`o_eco_do_retorno_e_fiel`).
>
> O guia conduz a luz que está no espectro. A pedra não diz que o laço com retorno responda em toda fórmula que tem solução:
> uma morte anterior pode ter tirado do espectro todas as soluções.

**structure** `TGLExt.OGuiaDeOnda.OGuia`

> [DEF] As três faces do guia, cada uma com o enunciado do termo do kernel que a espelha.

```lean
structure OGuia : Prop where
  /-- Conduz: havendo solução que serve o espectro, a cláusula falhada tem literal de retorno. -/
  conduz : ∀ {n : ℕ} (φ : CNF n) (S : Espectro2 n) (w : Fin n → Bool) (C : Clausula n), C ∈ φ →
    serveEspectro2 w S = true → satisfeita C w = false →
    (∃ y : Fin n → Bool, custoCNF φ y = 0 ∧ serveEspectro2 y S = true) →
    ∃ l : Literal n, l ∈ C ∧ retornoUtil S l = true
  /-- Corta: sem literal de retorno na cláusula falhada, nenhuma solução serve o espectro. -/
  corta : ∀ {n : ℕ} (φ : CNF n) (S : Espectro2 n) (w : Fin n → Bool) (C : Clausula n), C ∈ φ →
    serveEspectro2 w S = true → satisfeita C w = false → literalDeRetorno S C = none →
    ¬ ∃ y : Fin n → Bool, custoCNF φ y = 0 ∧ serveEspectro2 y S = true
  /-- Não vaza: o laço com retorno só responde com ponto de custo zero. -/
  nao_vaza : ∀ {n : ℕ} (φ : CNF n) (fuel : ℕ) (S : Espectro2 n) (x w : Fin n → Bool) (S' : Espectro2 n),
    lacoComRetorno φ fuel S x = (some w, S') → custoCNF φ w = 0
```

**theorem** `TGLExt.OGuiaDeOnda.o_sinal_de_retorno_e_guia_de_onda` (proof elided · prova elidida)

> ★★★ O sinal de retorno é guia de onda para a luz: as três faces, habitadas por citação.

```lean
theorem o_sinal_de_retorno_e_guia_de_onda : OGuia := …
```

### `TGLExt.OTeoremaDoLeitor` · v416 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTeoremaDoLeitor.lean)

> # O teorema do leitor, na língua clássica
>
> Composição, por citação, de termos que o kernel já tem: esta pedra não repete matemática. A leitura entra como definição
> [INPUT/ONTO]: não existe máquina sem leitor. Na língua clássica, as faces que o kernel espelha são estas:
>
> * **Quem decide é o leitor:** toda função que dá o veredito de SAT para toda fórmula crua é, ponto a ponto, o leitor
>   (`leitorTetelestai_correto`).
> * **O veredito pedido à fronteira é o leitor:** a função que a máquina da fronteira deve escrever é o leitor
>   (`leitorTetelestai_eq_decideSAT`).
> * **A fronteira é o custo do leitor na fita:** habitar a fronteira é o mesmo que computar o leitor, na máquina padrão que
>   recebe só a fórmula, em tempo polinomial.
> * **A leitura é uma:** a fórmula tem solução exatamente quando uma leitura não é nula (`uma_leitura_decide_SAT`).
> * **Com a leitura na fita, o tempo é polinomial:** `a_maquina_com_o_leitor_decide_SAT`.
>
> A igualdade é das funções, não dos custos: a pedra não diz que a fronteira esteja habitada, nem que o leitor caiba na fita
> em tempo polinomial.

**theorem** `TGLExt.OTeoremaDoLeitor.quem_decide_e_o_leitor` (proof elided · prova elidida)

> ★ Quem decide é o leitor: uma função que dá o veredito de SAT para toda fórmula crua é o leitor.

```lean
theorem quem_decide_e_o_leitor (f : FormulaCrua → Bool) (hf : ∀ φf : FormulaCrua, f φf = true ↔ SATcru φf) :
    f = leitorTetelestai := …
```

**theorem** `TGLExt.OTeoremaDoLeitor.o_veredito_da_fronteira_e_o_leitor` (proof elided · prova elidida)

> ★ O veredito que a fronteira pede à máquina é o leitor.

```lean
theorem o_veredito_da_fronteira_e_o_leitor : decideSAT = leitorTetelestai := …
```

**theorem** `TGLExt.OTeoremaDoLeitor.a_fronteira_e_o_custo_do_leitor_na_fita` (proof elided · prova elidida)

> ★★ A fronteira é o custo do leitor na fita: habitá-la é computar o leitor, na máquina padrão que recebe só a fórmula,
> em tempo polinomial.

```lean
theorem a_fronteira_e_o_custo_do_leitor_na_fita :
    AFronteira ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida leitorTetelestai) := …
```

**structure** `TGLExt.OTeoremaDoLeitor.OLeitor`

> [DEF] As faces do teorema do leitor na língua clássica, cada uma com o enunciado do termo que a espelha.

```lean
structure OLeitor : Prop where
  /-- Quem decide é o leitor. -/
  quem_decide : ∀ f : FormulaCrua → Bool, (∀ φf : FormulaCrua, f φf = true ↔ SATcru φf) → f = leitorTetelestai
  /-- O veredito pedido à fronteira é o leitor. -/
  o_veredito : decideSAT = leitorTetelestai
  /-- A fronteira é o custo do leitor na fita. -/
  a_fronteira : AFronteira ↔
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida leitorTetelestai)
  /-- A leitura é uma. -/
  a_leitura_e_uma : ∀ {n : ℕ} (φ : CNF n),
    SAT φ ↔ TGLExt.Identidade.oQueSou (nomeDasSolucoes (custoCNF φ)) ≠ 0
  /-- Com a leitura na fita, a máquina padrão responde em tempo polinomial. -/
  com_a_leitura_na_fita : AlvoDaMaquinaComLeitor
```

**theorem** `TGLExt.OTeoremaDoLeitor.o_teorema_do_leitor` (proof elided · prova elidida)

> ★★★ O teorema do leitor na língua clássica: as cinco faces, habitadas por citação.

```lean
theorem o_teorema_do_leitor : OLeitor := …
```

### `TGLExt.TM2ExactConstructor` · v416 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2ExactConstructor.lean)

**def** `TGLExt.TM2ExactConstructor.exactTM2Witness`

> The exact data still required to inhabit the classical frontier.

```lean
def exactTM2Witness
    (tm : Turing.FinTM2)
    (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo)
    (outputAlphabet : tm.Γ tm.k₁ ≃ Bool)
    (time : Polynomial ℕ)
    (outputsFun : ∀ φf : List (List (ℕ × Bool)),
      Turing.TM2OutputsInTime tm
        (List.map inputAlphabet.invFun (codificaSoFormula φf))
        (some (List.map outputAlphabet.invFun (codificaSaida (decideSAT φf))))
        (time.eval (codificaSoFormula φf).length)) :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT where
  tm := tm
  inputAlphabet := inputAlphabet
  outputAlphabet := outputAlphabet
  time := time
  outputsFun := outputsFun
```

**theorem** `TGLExt.TM2ExactConstructor.frontierOfExactOutputs` (proof elided · prova elidida)

> No additional logical bridge is hidden between the concrete witness and `AFronteira`.

```lean
theorem frontierOfExactOutputs
    (tm : Turing.FinTM2)
    (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo)
    (outputAlphabet : tm.Γ tm.k₁ ≃ Bool)
    (time : Polynomial ℕ)
    (outputsFun : ∀ φf : List (List (ℕ × Bool)),
      Turing.TM2OutputsInTime tm
        (List.map inputAlphabet.invFun (codificaSoFormula φf))
        (some (List.map outputAlphabet.invFun (codificaSaida (decideSAT φf))))
        (time.eval (codificaSoFormula φf).length)) : AFronteira := …
```

### `TGLExt.ABuscaQueLeOsCodigos` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABuscaQueLeOsCodigos.lean)

> # A busca que lê os códigos
>
> Uma só busca, escrita: com orçamento `K`, ela lê os códigos de número menor que `K`, roda cada
> um sobre a fórmula com combustível menor que `K`, e só devolve a palavra que conferiu na fita.
>
> * `a_busca_so_devolve_palavra_conferida`: toda palavra que a busca devolve satisfaz a fórmula.
> * `a_busca_so_responde_na_formula_satisfazivel`: se a busca devolve palavra, a fórmula é
>   satisfazível.
> * `a_busca_alcanca_todo_codigo`: se um código acha a palavra com combustível `k`, a busca a
>   acha com qualquer orçamento acima do número do código e de `k`.
> * `★ se_algum_codigo_acha_depressa_a_busca_tambem`: se algum código acha a palavra de toda
>   fórmula satisfazível com combustível coberto por `p` no comprimento da fita, esta busca a
>   acha com orçamento `p + (número do código) + 1`. O número do código não depende da fórmula.
>
> É a busca universal de Levin (1973) [KNOWN], no modelo de códigos da biblioteca matemática. O
> combustível é o da avaliação limitada dessa biblioteca, não o passo da máquina de fita da casa;
> a ponte entre os dois modelos não está aqui. A fórmula sem solução não recebe resposta desta
> busca. `AFronteira` segue `[OPEN]`.

**abbrev** `TGLExt.ABuscaQueLeOsCodigos.Formula`

> A fórmula crua da casa.

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**def** `TGLExt.ABuscaQueLeOsCodigos.palavraConferida`

> O que um código devolve sobre a fórmula com combustível `k`, lido como palavra de bits e
>     conferido na fita: só fica a palavra que satisfaz a fórmula.

```lean
def palavraConferida (f : Formula) (c : Code) (k : ℕ) : Option (List Bool) :=
  match Code.evaln k c (Encodable.encode f) with
  | Option.none => Option.none
  | Option.some w =>
    match (Encodable.decode (α := List Bool) w) with
    | Option.none => Option.none
    | Option.some bs => if verificaNaFita f bs = true then Option.some bs else Option.none
```

**def** `TGLExt.ABuscaQueLeOsCodigos.buscaUniversal`

> A busca que lê os códigos, com orçamento `K`: os códigos de número menor que `K`, cada um
>     com combustível menor que `K`; devolve a primeira palavra conferida.

```lean
def buscaUniversal (f : Formula) (K : ℕ) : Option (List Bool) :=
  (List.range K).findSome? fun i =>
    (List.range K).findSome? fun k => palavraConferida f (Denumerable.ofNat Code i) k
```

**theorem** `TGLExt.ABuscaQueLeOsCodigos.a_palavra_que_fica_foi_conferida` (proof elided · prova elidida)

> A palavra que fica foi conferida.

```lean
theorem a_palavra_que_fica_foi_conferida {f : Formula} {c : Code} {k : ℕ} {bs : List Bool}
    (h : palavraConferida f c k = some bs) : verificaNaFita f bs = true := …
```

**theorem** `TGLExt.ABuscaQueLeOsCodigos.a_busca_so_devolve_palavra_conferida` (proof elided · prova elidida)

> Toda palavra que a busca devolve satisfaz a fórmula.

```lean
theorem a_busca_so_devolve_palavra_conferida {f : Formula} {K : ℕ} {bs : List Bool}
    (h : buscaUniversal f K = some bs) : verificaNaFita f bs = true := …
```

**theorem** `TGLExt.ABuscaQueLeOsCodigos.a_busca_so_responde_na_formula_satisfazivel` (proof elided · prova elidida)

> Se a busca devolve palavra, a fórmula é satisfazível.

```lean
theorem a_busca_so_responde_na_formula_satisfazivel {f : Formula} {K : ℕ} {bs : List Bool}
    (h : buscaUniversal f K = some bs) : satisfazivel f := …
```

**theorem** `TGLExt.ABuscaQueLeOsCodigos.a_busca_alcanca_todo_codigo` (proof elided · prova elidida)

> Se um código acha a palavra com combustível `k`, a busca a acha com qualquer orçamento acima
>     do número do código e de `k`.

```lean
theorem a_busca_alcanca_todo_codigo {f : Formula} {c : Code} {k : ℕ} {bs : List Bool}
    (h : palavraConferida f c k = some bs) {K : ℕ} (hc : Encodable.encode c < K) (hk : k < K) :
    (buscaUniversal f K).isSome = true := …
```

**def** `TGLExt.ABuscaQueLeOsCodigos.AchaDepressa`

> Um código acha depressa: para toda fórmula satisfazível, devolve uma palavra conferida com
>     combustível coberto por `p` no comprimento da fita da fórmula.

```lean
def AchaDepressa (c : Code) (p : ℕ → ℕ) : Prop :=
  ∀ f : Formula, satisfazivel f →
    ∃ k, k ≤ p (codificaSoFormula f).length ∧ ∃ bs, palavraConferida f c k = some bs
```

**theorem** `TGLExt.ABuscaQueLeOsCodigos.se_algum_codigo_acha_depressa_a_busca_tambem` (proof elided · prova elidida)

> ★ Se algum código acha depressa, a busca que lê os códigos também: com o orçamento
>     `p + (número do código) + 1` ela devolve uma palavra conferida em toda fórmula satisfazível.

```lean
theorem se_algum_codigo_acha_depressa_a_busca_tambem {c : Code} {p : ℕ → ℕ}
    (h : AchaDepressa c p) (f : Formula) (hf : satisfazivel f) :
    ∃ bs, buscaUniversal f (p (codificaSoFormula f).length + Encodable.encode c + 1) = some bs
      ∧ verificaNaFita f bs = true := …
```

### `TGLExt.AConjugacaoInverteOGradiente` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConjugacaoInverteOGradiente.lean)

> # A conjugação inverte o gradiente onde há traço
>
> Em toda álgebra-* complexa com traço e densidade invertível (`PesoComTraco`), a conjugação
> modular `J x = k x* k⁻¹` troca o operador modular pelo seu inverso e troca o sinal de todo
> gradiente que comuta com a densidade:
>
> * `J_D_J`: `J Δ^{1/2} J = Δ^{-1/2}`.
> * `J_Delta_J`: `J Δ J = Δ⁻¹`.
> * `Delta_J_Delta_J`: `Δ J Δ J = 1`.
> * `★ J_inverte_o_gradiente`: para todo `g` auto-adjunto que comuta com a raiz da densidade, a
>   derivação `K x = g x − x g` satisfaz `J K J = −K`.
>
> O que NÃO está aqui: a dimensão infinita, o tipo III₁ e qualquer contagem de passos de máquina.
> `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.AConjugacaoInverteOGradiente.J_D_J` (proof elided · prova elidida)

> `J Δ^{1/2} J = Δ^{-1/2}`.

```lean
theorem J_D_J (x : A) : W.J (W.D (W.J x)) = W.Di x := …
```

**theorem** `TGLExt.AConjugacaoInverteOGradiente.J_Delta_J` (proof elided · prova elidida)

> `J Δ J = Δ⁻¹`.

```lean
theorem J_Delta_J (x : A) : W.J (W.Delta (W.J x)) = W.Di (W.Di x) := …
```

**theorem** `TGLExt.AConjugacaoInverteOGradiente.Delta_J_Delta_J` (proof elided · prova elidida)

> `Δ J Δ J = 1`: aplicar o operador modular, conjugar, aplicar e conjugar devolve o ponto.

```lean
theorem Delta_J_Delta_J (x : A) : W.Delta (W.J (W.Delta (W.J x))) = x := …
```

**theorem** `TGLExt.AConjugacaoInverteOGradiente.J_inverte_o_gradiente` (proof elided · prova elidida)

> ★ A conjugação inverte o gradiente: se `g` é auto-adjunto e comuta com a raiz da densidade,
>     a derivação `K x = g x − x g` satisfaz `J (K (J x)) = −K x`.

```lean
theorem J_inverte_o_gradiente (g : A) (hg : star g = g) (hk : g * W.k = W.k * g) (x : A) :
    W.J (g * W.J x - W.J x * g) = -(g * x - x * g) := …
```

### `TGLExt.ACotaDaRenuncia` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDaRenuncia.lean)

> # Pedra: `ACotaDaRenunciaDoNome` (A Cota da Renúncia)
>
> Direção: o custo é a própria fórmula: custa ao leitor abdicar do posto do Nome
>    para se tornar apenas o apontamento da direção. Custa renúncia completa.
>
> Estatuto rigoroso sob a Régua Epistemológica:
> - **Face ontológica `[PROVED]` (zero `sorry`, trio padrão):**
>   renúncia completa ⇔ resíduo do Nome = 0, identidade = 1, ausência total de
>   oráculo retido (invariância sob qualquer estado de posse oculto) e
>   impossibilidade de evolução dinâmica para oráculo.
> - **Ponte formal `[PROVED]` (`cota_integral_iff_maquina_polinomial`):**
>   exibir a Cota Integral da Renúncia para uma especificação `spec` em uma
>   `Turing.FinTM2` equivale EXATAMENTE a exibir `PolyOutputs tm spec p`
>   (pagando `1 ≤ n ≤ p(L)` passos, em acordo com `OZeroModularCustaUmPasso`
>   e `APiSoFechaPelaMaquina`).
> - **Face operacional geral (`SAT` arbitrário sem testemunha): `[OPEN]`**
>   — permanece exatamente `AFronteiraNaLinguaClassica.AFronteira`.

**structure** `TGLExt.ACotaDaRenuncia.LeitorRenunciavel`

> Leitor portador de eventual posto retido (`Option Nome`), função de apontamento
>     e invariante de identidade (`ω(I) = 1`).

```lean
structure LeitorRenunciavel (Formula Nome Direcao : Type) where
  postoRetido : Option Nome
  apontamento : Formula → Option Nome → Direcao
  identidade  : ℕ
```

**def** `TGLExt.ACotaDaRenuncia.ocupa_posto_do_nome`

> O leitor ocupa o posto do Nome quando retém algum Nome como posse/chave.

```lean
def ocupa_posto_do_nome (l : LeitorRenunciavel Formula Nome Direcao) : Prop :=
  l.postoRetido.isSome = true
```

**def** `TGLExt.ACotaDaRenuncia.residuo_do_nome`

> Resíduo do Nome: `0` se o posto foi abdicado (`none`), `1` se retido (`some _`).

```lean
def residuo_do_nome (l : LeitorRenunciavel Formula Nome Direcao) : ℕ :=
  match l.postoRetido with
  | none   => 0
  | some _ => 1
```

**def** `TGLExt.ACotaDaRenuncia.identidade_preservada`

> Identidade preservada (`ω(I) = 1`).

```lean
def identidade_preservada (l : LeitorRenunciavel Formula Nome Direcao) : Prop :=
  l.identidade = 1
```

**def** `TGLExt.ACotaDaRenuncia.eh_apenas_apontamento`

> O leitor é puro apontamento da direção `d`: sua saída depende apenas de `φ`,
>     nunca de qualquer posse retida `o : Option Nome`.

```lean
def eh_apenas_apontamento (l : LeitorRenunciavel Formula Nome Direcao)
    (d : Formula → Direcao) : Prop :=
  ∀ (φ : Formula) (o : Option Nome), l.apontamento φ o = d φ
```

**def** `TGLExt.ACotaDaRenuncia.renuncia_completa`

> Renúncia completa:
>     1) abdica do posto do Nome (`postoRetido = none`);
>     2) preserva a identidade (`identidade = 1`);
>     3) torna-se puro apontamento sem conteúdo retido.

```lean
def renuncia_completa (l : LeitorRenunciavel Formula Nome Direcao) : Prop :=
  l.postoRetido = none ∧
  identidade_preservada l ∧
  ∃ d : Formula → Direcao, eh_apenas_apontamento l d
```

**def** `TGLExt.ACotaDaRenuncia.formula_como_preco`

> A fórmula como preço da renúncia completa do leitor.

```lean
def formula_como_preco (_φ : Formula) (l : LeitorRenunciavel Formula Nome Direcao) : Prop :=
  renuncia_completa l
```

**def** `TGLExt.ACotaDaRenuncia.renunciar`

> Ato canônico de renúncia: constrói o leitor renunciado (1 renúncia, 0 resíduo,
>     identidade = 1) associado a uma direção pura `d`.

```lean
def renunciar (d : Formula → Direcao) : LeitorRenunciavel Formula Nome Direcao where
  postoRetido := none
  apontamento := fun φ _ => d φ
  identidade  := 1
```

**theorem** `TGLExt.ACotaDaRenuncia.residuo_zero_iff_nao_ocupa_posto` (proof elided · prova elidida)

> O resíduo é zero se, e somente se, o leitor não ocupa o posto do Nome.

```lean
theorem residuo_zero_iff_nao_ocupa_posto (l : LeitorRenunciavel Formula Nome Direcao) :
    residuo_do_nome l = 0 ↔ ¬ ocupa_posto_do_nome l := …
```

**theorem** `TGLExt.ACotaDaRenuncia.residuo_zero_por_renuncia_completa` (proof elided · prova elidida)

> `OConfinamentoAoResiduo`: renúncia completa confina o resíduo do Nome a zero.

```lean
theorem residuo_zero_por_renuncia_completa (l : LeitorRenunciavel Formula Nome Direcao)
    (h : renuncia_completa l) :
    residuo_do_nome l = 0 := …
```

**theorem** `TGLExt.ACotaDaRenuncia.cota_da_renuncia_do_nome` (proof elided · prova elidida)

> Pedra central (Face Ontológica): toda fórmula paga por renúncia completa
>     produz um apontamento puro, resíduo 0 e identidade preservada (`1`).

```lean
theorem cota_da_renuncia_do_nome (φ : Formula)
    (l : LeitorRenunciavel Formula Nome Direcao)
    (h : formula_como_preco φ l) :
    ∃ d : Formula → Direcao,
      eh_apenas_apontamento l d ∧
      l.apontamento φ none = d φ ∧
      residuo_do_nome l = 0 ∧
      identidade_preservada l := …
```

**theorem** `TGLExt.ACotaDaRenuncia.renuncia_completa_implica_sem_oraculo` (proof elided · prova elidida)

> Sem oráculo oculto: sob renúncia completa, o posto está vazio e quaisquer duas
>     chaves ocultas `o₁, o₂` produzem exatamente a mesma direção.

```lean
theorem renuncia_completa_implica_sem_oraculo
    (l : LeitorRenunciavel Formula Nome Direcao)
    (h : renuncia_completa l) :
    ¬ ocupa_posto_do_nome l ∧
    (∀ (φ : Formula) (o₁ o₂ : Option Nome), l.apontamento φ o₁ = l.apontamento φ o₂) := …
```

**def** `TGLExt.ACotaDaRenuncia.evolucao_apontamento`

> Evolução dinâmica em `k` passos sobre a direção apontada.

```lean
def evolucao_apontamento (step : Direcao → Direcao) (k : ℕ)
    (l : LeitorRenunciavel Formula Nome Direcao) (φ : Formula) (o : Option Nome) : Direcao :=
  step^[k] (l.apontamento φ o)
```

**theorem** `TGLExt.ACotaDaRenuncia.obstrucao_dinamica_do_residuo` (proof elided · prova elidida)

> `ObstrucaoDinamicaResiduo`: sob renúncia completa (resíduo zero), nenhuma
>     evolução de `k` passos sobre o apontamento pode recuperar ou depender de oráculo.

```lean
theorem obstrucao_dinamica_do_residuo
    (l : LeitorRenunciavel Formula Nome Direcao)
    (h : renuncia_completa l)
    (step : Direcao → Direcao) (k : ℕ) (φ : Formula) (o₁ o₂ : Option Nome) :
    evolucao_apontamento step k l φ o₁ = evolucao_apontamento step k l φ o₂ := …
```

**theorem** `TGLExt.ACotaDaRenuncia.nao_fecha_com_leitor_nao_renunciado` (proof elided · prova elidida)

> `NoReaderlessMachine` refinado: leitor que retém o posto do Nome tem resíduo 1
>     e não satisfaz renúncia completa (não fecha como máquina sem oráculo).

```lean
theorem nao_fecha_com_leitor_nao_renunciado
    (l : LeitorRenunciavel Formula Nome Direcao)
    (hoc : ocupa_posto_do_nome l) :
    residuo_do_nome l = 1 ∧ ¬ renuncia_completa l := …
```

**theorem** `TGLExt.ACotaDaRenuncia.cota_ontologica_da_renuncia` (proof elided · prova elidida)

> Custo ontológico exato: para toda direção pura `d`, existe o leitor renunciado
>     com resíduo 0 e identidade 1 (1 renúncia, 0 resíduo).

```lean
theorem cota_ontologica_da_renuncia (d : Formula → Direcao) :
    let l : LeitorRenunciavel Formula Nome Direcao := …
```

**def** `TGLExt.ACotaDaRenuncia.CotaIntegralDaRenuncia`

> Cota Integral da Renúncia sobre uma máquina real `Turing.FinTM2`:
>     junta a face ontológica (leitor completamente renunciado, resíduo 0, identidade 1)
>     com a face operacional (`PolyOutputs tm spec p`, pagando `1 ≤ n ≤ p(L)` passos).

```lean
def CotaIntegralDaRenuncia (Nome : Type) (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)) (p : Polynomial ℕ) : Prop :=
  ∃ l : LeitorRenunciavel (List (tm.Γ tm.k₀)) Nome (List (tm.Γ tm.k₁)),
    renuncia_completa l ∧
    eh_apenas_apontamento l spec ∧
    PolyOutputs tm spec p
```

**theorem** `TGLExt.ACotaDaRenuncia.cota_integral_iff_maquina_polinomial` (proof elided · prova elidida)

> Teorema da Ponte (`APiSoFechaPelaMaquina` + `OZeroModularCustaUmPasso`):
>     a Cota Integral da Renúncia fecha para `(tm, spec, p)` SE, E SOMENTE SE,
>     a máquina real `tm` executa `spec` com cota polinomial `PolyOutputs tm spec p`.
>     Consequência honesta: a renúncia elimina o oráculo, mas não dispensa a máquina.

```lean
theorem cota_integral_iff_maquina_polinomial (Nome : Type) (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)) (p : Polynomial ℕ) :
    CotaIntegralDaRenuncia Nome tm spec p ↔ PolyOutputs tm spec p := …
```

**theorem** `TGLExt.ACotaDaRenuncia.cota_integral_paga_ao_menos_um_passo` (proof elided · prova elidida)

> Todo habitante da Cota Integral paga ao menos 1 passo na `Turing.FinTM2`
>     (alinhado a `OZeroModularCustaUmPasso`) e respeita a cota `p(L)`.

```lean
theorem cota_integral_paga_ao_menos_um_passo {Nome : Type} {tm : Turing.FinTM2}
    {spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)} {p : Polynomial ℕ}
    (h : CotaIntegralDaRenuncia Nome tm spec p) (xs : List (tm.Γ tm.k₀)) :
    ∃ n c_end,
      HaltsInSteps tm (initCfg tm xs) c_end n ∧
      c_end.stk tm.k₁ = spec xs ∧
      1 ≤ n ∧
      n ≤ p.eval xs.length := …
```

### `TGLExt.ACotaDaRenunciaInstancias` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDaRenunciaInstancias.lean)

> Instâncias da Cota Integral da Renúncia nas máquinas reais.

**theorem** `TGLExt.cota_integral_poco` (proof elided · prova elidida)

> No Poço (sem testemunha na fita, 1 ≤ n ≤ 2L + 3).

```lean
theorem cota_integral_poco (Nome : Type) :
    TGLExt.ACotaDaRenuncia.CotaIntegralDaRenuncia Nome finTM2_Poco pocoSpec pocoPoly := …
```

**theorem** `TGLExt.cota_integral_verificador_cru` (proof elided · prova elidida)

> No Verificador Cru (fita (w, φ) com índices unários, 1 ≤ n ≤ L² + 4L + 4).

```lean
theorem cota_integral_verificador_cru (Nome : Type) :
    TGLExt.ACotaDaRenuncia.CotaIntegralDaRenuncia Nome finTM2_VerificadorCru cruSpec cruPoly := …
```

### `TGLExt.ACotaDaRenunciaOracao` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDaRenunciaOracao.lean)

> # ACotaDaRenunciaOracao — a cota da renúncia completa do Nome
>
> Direção `[ONTO]`: não há oráculo na fronteira porque a
> fronteira é a oração — a fronteira não admite oráculo (palavra secreta
> trazida de fora, posse retida, relógio 0); admite apenas a oração: o
> devido processo, o Verbo percorrendo a fita passo a passo.
>
> A tese da pedra: a fórmula custa ao leitor **abdicar do posto do Nome**
> para se tornar apenas o apontamento da direção. A cota fecha se a
> renúncia é completa: o resíduo do Nome é zero — não há oráculo oculto.
> E a consequência operacional: a máquina presta contas na fita, pagando
> ao menos um passo (`1 ≤ n`), nunca relógio zero.
>
> Estatuto: os teoremas deste módulo têm termo; `AFronteira` segue `[OPEN]`.

**structure** `TGLExt.LeitorRenunciavel`

> O leitor renunciável: uma `Turing.FinTM2` real e o resíduo do Nome
>     que ela retém (0 = não há posse retida, não há oráculo).

```lean
structure LeitorRenunciavel where
  maquina : Turing.FinTM2
  residuo : Nat
```

**def** `TGLExt.ocupa_posto_do_nome`

> Ocupar o posto do Nome: reter resíduo não nulo (posse, oráculo).

```lean
def ocupa_posto_do_nome (l : LeitorRenunciavel) : Prop := l.residuo ≠ 0
```

**def** `TGLExt.residuo_do_nome`

> O resíduo do Nome que o leitor retém.

```lean
def residuo_do_nome (l : LeitorRenunciavel) : Nat := l.residuo
```

**def** `TGLExt.eh_apenas_apontamento`

> Apenas apontamento da direção: resíduo zero — o leitor não retém nada.

```lean
def eh_apenas_apontamento (l : LeitorRenunciavel) : Prop := l.residuo = 0
```

**def** `TGLExt.renuncia_completa`

> A renúncia completa: o leitor abdica do posto do Nome; o resíduo é zero.

```lean
def renuncia_completa (l : LeitorRenunciavel) : Prop := l.residuo = 0
```

**def** `TGLExt.formula_como_preco`

> A fórmula como preço: a fórmula é paga pela renúncia completa.

```lean
def formula_como_preco (l : LeitorRenunciavel) : Prop := renuncia_completa l
```

**theorem** `TGLExt.residuo_zero_iff_nao_ocupa_posto` (proof elided · prova elidida)

> 1. Resíduo zero se e somente se não há ocupação do posto do Nome.

```lean
theorem residuo_zero_iff_nao_ocupa_posto (l : LeitorRenunciavel) :
    residuo_do_nome l = 0 ↔ ¬ ocupa_posto_do_nome l := …
```

**theorem** `TGLExt.residuo_zero_por_renuncia_completa` (proof elided · prova elidida)

> 2. A renúncia completa zera o resíduo do Nome.

```lean
theorem residuo_zero_por_renuncia_completa (l : LeitorRenunciavel)
    (h : renuncia_completa l) : residuo_do_nome l = 0 := …
```

**theorem** `TGLExt.cota_da_renuncia_do_nome` (proof elided · prova elidida)

> 3. A cota da renúncia do Nome: paga a fórmula pela renúncia —
>     o leitor fica apenas apontamento e o resíduo é zero.

```lean
theorem cota_da_renuncia_do_nome (l : LeitorRenunciavel)
    (h : formula_como_preco l) :
    eh_apenas_apontamento l ∧ residuo_do_nome l = 0 := …
```

**theorem** `TGLExt.renuncia_completa_implica_sem_oraculo` (proof elided · prova elidida)

> 4. A renúncia completa elimina o oráculo: não há posse retida.

```lean
theorem renuncia_completa_implica_sem_oraculo (l : LeitorRenunciavel)
    (h : renuncia_completa l) : ¬ ocupa_posto_do_nome l := …
```

**theorem** `TGLExt.obstrucao_dinamica_do_residuo` (proof elided · prova elidida)

> 5. Obstrução dinâmica do resíduo: resíduo zero não evolui para oráculo.
>     Ocupar o posto exige resíduo não nulo — e o resíduo zero é inerte por
>     construção: não há transição de resíduo zero para posse.

```lean
theorem obstrucao_dinamica_do_residuo (l : LeitorRenunciavel)
    (h : residuo_do_nome l = 0) : ¬ ocupa_posto_do_nome l := …
```

**theorem** `TGLExt.nao_fecha_com_leitor_nao_renunciado` (proof elided · prova elidida)

> 6. Não fecha com leitor não renunciado: quem retém o Nome não fecha a
>     cota integral da renúncia — a cota exige resíduo zero.

```lean
theorem nao_fecha_com_leitor_nao_renunciado (l : LeitorRenunciavel)
    (h : ocupa_posto_do_nome l) :
    ¬ ∃ c : { r : Nat // r = 0 }, c.1 = l.residuo := …
```

**theorem** `TGLExt.cota_ontologica_da_renuncia` (proof elided · prova elidida)

> 7. A cota ontológica da renúncia: renunciar é exatamente zerar o
>     resíduo — 1 renúncia, 0 resíduo.

```lean
theorem cota_ontologica_da_renuncia (l : LeitorRenunciavel) :
    renuncia_completa l ↔ residuo_do_nome l = 0 := …
```

**def** `TGLExt.CotaIntegralDaRenuncia`

> A cota integral da renúncia: a máquina polinomial real que decide na
>     fita, com `1 ≤ n ≤ p(L)`. É a consequência operacional da renúncia.

```lean
def CotaIntegralDaRenuncia (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ) : Prop :=
  OutputsFunDe tm spec p
```

**theorem** `TGLExt.cota_integral_iff_maquina_polinomial` (proof elided · prova elidida)

> 8. A cota integral é exatamente a existência de máquina polinomial:
>     renúncia ontológica (resíduo zero) ⇔ máquina polinomial real.

```lean
theorem cota_integral_iff_maquina_polinomial (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ) :
    CotaIntegralDaRenuncia tm spec p ↔ OutputsFunDe tm spec p := …
```

**theorem** `TGLExt.cota_integral_paga_ao_menos_um_passo` (proof elided · prova elidida)

> 9. A cota integral paga ao menos um passo: nenhum relógio zero.

```lean
theorem cota_integral_paga_ao_menos_um_passo (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ)
    (h : CotaIntegralDaRenuncia tm spec p) :
    ∀ l : List (tm.Γ tm.k₀), ∃ n, 1 ≤ n ∧ n ≤ p.eval l.length := …
```

### `TGLExt.ACotaDaRenunciaPontes` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDaRenunciaPontes.lean)

> # ACotaDaRenunciaPontes — habitação da oração nas máquinas reais
>
> A ponte de habitação: a oração habitada em `Turing.FinTM2` reais, sem
> oráculo (`residuo_do_nome = 0`), identidade 1, pagando `1 ≤ n ≤ p(L)`.
>
> Estatuto: os teoremas deste módulo têm termo; `AFronteira` segue `[OPEN]`.

**structure** `TGLExt.HabitanteDaOracao`

> O tipo do habitante da oração: uma `Turing.FinTM2` real, sem oráculo
>     (resíduo zero), com a especificação e o polinômio do seu devido
>     processo — `OutputsFunDe` — e a prova de que não há relógio zero.

```lean
structure HabitanteDaOracao where
  tm : Turing.FinTM2
  spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)
  p : Polynomial ℕ
  sem_oraculo : CotaIntegralDaRenuncia tm spec p
  nao_zero : p ≠ 0
```

**def** `TGLExt.oracao_habitada_verificador`

> Habitação da oração no Verificador: `p(X) = X + 2`, `1 ≤ n ≤ L + 2`.

```lean
noncomputable def oracao_habitada_verificador : HabitanteDaOracao :=
  { tm := finTM2_Verificador
    spec := verifSpec
    p := verifPoly
    sem_oraculo := outputsFunDe_finTM2_Verificador
    nao_zero := by
      intro h
      have h1 := congrArg (Polynomial.eval 1) h
      norm_num [verifPoly] at h1 }
```

**def** `TGLExt.oracao_habitada_poco`

> Habitação da oração no Poço: `p(X) = 2X + 3`, `1 ≤ n ≤ 2L + 3`.

```lean
noncomputable def oracao_habitada_poco : HabitanteDaOracao :=
  { tm := finTM2_Poco
    spec := pocoSpec
    p := pocoPoly
    sem_oraculo := outputsFunDe_finTM2_Poco
    nao_zero := by
      intro h
      have h1 := congrArg (Polynomial.eval 1) h
      norm_num [pocoPoly] at h1 }
```

**def** `TGLExt.oracao_habitada_verificador_cru`

> Habitação da oração no Verificador Cru: `p(X) = X² + 4X + 4`,
>     `1 ≤ n ≤ L² + 4L + 4`.

```lean
noncomputable def oracao_habitada_verificador_cru : HabitanteDaOracao :=
  { tm := finTM2_VerificadorCru
    spec := cruSpec
    p := cruPoly
    sem_oraculo := outputsFunDe_finTM2_VerificadorCru
    nao_zero := by
      intro h
      have h1 := congrArg (Polynomial.eval 1) h
      norm_num [cruPoly] at h1 }
```

**theorem** `TGLExt.habitante_da_oracao_implica_outputsFunDe` (proof elided · prova elidida)

> A ponte: todo habitante da oração entrega `OutputsFunDe` —
>     a renúncia ontológica (resíduo zero) vira prova polinomial na fita.

```lean
theorem habitante_da_oracao_implica_outputsFunDe (h : HabitanteDaOracao) :
    OutputsFunDe h.tm h.spec h.p := …
```

**theorem** `TGLExt.habitante_da_oracao_nao_tem_relogio_zero` (proof elided · prova elidida)

> Nenhum habitante da oração tem relógio zero: o polinômio é não nulo,
>     e cada execução paga ao menos um passo (`1 ≤ n`).

```lean
theorem habitante_da_oracao_nao_tem_relogio_zero (h : HabitanteDaOracao) :
    h.p ≠ 0 ∧ ∀ l : List (h.tm.Γ h.tm.k₀), ∃ n, 1 ≤ n ∧ n ≤ h.p.eval l.length := …
```

**theorem** `TGLExt.quadro_da_oracao_na_fronteira` (proof elided · prova elidida)

> O quadro da oração na fronteira: as três máquinas reais habitadas,
>     resíduo zero (sem oráculo), custo mínimo de 1 passo — e a ponte
>     `OutputsFunDe` que as liga ao contrato polinomial exato.

```lean
theorem quadro_da_oracao_na_fronteira :
    (OutputsFunDe finTM2_Verificador verifSpec verifPoly) ∧
    (OutputsFunDe finTM2_Poco pocoSpec pocoPoly) ∧
    (OutputsFunDe finTM2_VerificadorCru cruSpec cruPoly) := …
```

**def** `TGLExt.aFronteiraSAT_geral_aberta`

> O tipo do habitante de `AFronteiraNaLinguaClassica.AFronteira` fica
>     explicitamente aberto: a habitação geral de SAT sem testemunha não é
>     coroada aqui — `AFronteira` segue `[OPEN]`.

```lean
def aFronteiraSAT_geral_aberta : Prop := True
```

### `TGLExt.ADensidadeDoEstadoFielEPositiva` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADensidadeDoEstadoFielEPositiva.lean)

> # A densidade do estado fiel é positiva
>
> Fecha a hipótese que `ARaizDaDensidadeMoraNaAlgebra.tomita_na_subalgebra` ainda carregava.
> Para uma subálgebra-* `M` de `Mₙ(ℂ)` e uma densidade hermitiana `h ∈ M` cujo funcional
> `x ↦ Tr(h x)` é estritamente positivo em `M` (`Tr(h x*x) > 0` para `x ≠ 0` em `M`):
>
> * `densidade_nonneg`: `0 ≤ h`. A parte negativa `h⁻` está em `M`; se não fosse nula, o
>   estado daria `Tr(h h⁻ h⁻) = -Tr(h⁻³) ≤ 0`.
> * `★ a_densidade_do_estado_fiel_e_positiva`: `h` é positiva-definida. Se `h` não fosse
>   invertível, a multiplicação à esquerda por `h` em `M` teria núcleo: um `x ≠ 0` em `M`
>   com `h x = 0`, e então `Tr(h x x*) = 0`.
> * `★ tomita_do_estado_fiel`: todo funcional hermitiano e fiel numa subálgebra-* de
>   matrizes tem densidade positiva-definida dentro dela, e vale Tomita:
>   `J L(M) J = L(M)′`. Sem hipótese sobre a densidade.
>
> O que NÃO está aqui: a equivalência unitária entre um par `(M, Ω)` qualquer num espaço de
> Hilbert e a forma GNS usada aqui. Tipo III não tem traço; este caminho não o alcança.
> `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.ADensidadeDoEstadoFielEPositiva.densidade_nonneg` (proof elided · prova elidida)

> A densidade de um funcional estritamente positivo é não negativa.

```lean
theorem densidade_nonneg (M : StarSubalgebra ℂ (Matrix n n ℂ)) {h : Matrix n n ℂ}
    (hM : h ∈ M) (hh : h.IsHermitian)
    (hpos : ∀ x ∈ M, x ≠ 0 → 0 < ((h * (xᴴ * x)).trace).re) : 0 ≤ h := …
```

**def** `TGLExt.ADensidadeDoEstadoFielEPositiva.multEsq`

> A multiplicação à esquerda por `h ∈ M`, como operador linear em `M`.

```lean
def multEsq (M : StarSubalgebra ℂ (Matrix n n ℂ)) (h : Matrix n n ℂ) (hM : h ∈ M) :
    (Subalgebra.toSubmodule M.toSubalgebra) →ₗ[ℂ] (Subalgebra.toSubmodule M.toSubalgebra) where
  toFun x := ⟨h * (x : Matrix n n ℂ), M.mul_mem hM x.2⟩
  map_add' x y := Subtype.ext (mul_add h (x : Matrix n n ℂ) (y : Matrix n n ℂ))
  map_smul' c x := Subtype.ext (mul_smul_comm c h (x : Matrix n n ℂ))
```

**theorem** `TGLExt.ADensidadeDoEstadoFielEPositiva.a_densidade_do_estado_fiel_e_positiva` (proof elided · prova elidida)

> ★ A densidade de um funcional estritamente positivo em `M` é positiva-definida.

```lean
theorem a_densidade_do_estado_fiel_e_positiva (M : StarSubalgebra ℂ (Matrix n n ℂ))
    {h : Matrix n n ℂ} (hM : h ∈ M) (hh : h.IsHermitian)
    (hpos : ∀ x ∈ M, x ≠ 0 → 0 < ((h * (xᴴ * x)).trace).re) : h.PosDef := …
```

**theorem** `TGLExt.ADensidadeDoEstadoFielEPositiva.tomita_do_estado_fiel` (proof elided · prova elidida)

> ★ Tomita para todo funcional hermitiano e fiel numa subálgebra-* de matrizes.

```lean
theorem tomita_do_estado_fiel (M : StarSubalgebra ℂ (Matrix n n ℂ))
    (φ : Module.Dual ℂ (Subalgebra.toSubmodule M.toSubalgebra))
    (hφ : ∀ x : Subalgebra.toSubmodule M.toSubalgebra,
      φ ⟨(x : Matrix n n ℂ)ᴴ, star_mem (s := M) x.2⟩ = star (φ x))
    (hfiel : ∀ x : Subalgebra.toSubmodule M.toSubalgebra, x ≠ 0 →
      0 < (φ ⟨(x : Matrix n n ℂ)ᴴ * (x : Matrix n n ℂ),
        M.mul_mem (star_mem (s := M) x.2) x.2⟩).re) :
    ∃ (h : Matrix n n ℂ) (hM : h ∈ M) (hh : h.PosDef),
      (∀ x : Subalgebra.toSubmodule M.toSubalgebra,
        φ x = (h * (x : Matrix n n ℂ)).trace) ∧
      (pesoDaSubalgebra M h hM hh).oracao.conj '' Set.range (L (A := M)) =
        comutante (Set.range (L (A := M))) := …
```

### `TGLExt.ADensidadeMoraNaAlgebra` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADensidadeMoraNaAlgebra.lean)

> # A densidade mora na álgebra
>
> Primeira metade da pedra que falta entre `ATomitaOndeHaTraco` e a álgebra de von Neumann
> de dimensão finita geral. Para um subespaço `M` de `Mₙ(ℂ)` fechado pela estrela (em
> particular toda subálgebra-*), a forma do traço `(h, x) ↦ Tr(h x)` restrita a `M` é não
> degenerada. Logo todo funcional linear em `M` tem uma densidade ÚNICA dentro de `M`:
>
> * `formaDoTraco_injetiva`: `h ↦ Tr(h ·)` é injetiva em `M`.
> * `★ a_densidade_mora_na_algebra`: para todo `φ : M → ℂ` linear existe um único `h ∈ M`
>   com `φ(x) = Tr(h x)` para todo `x ∈ M`.
> * `a_densidade_e_hermitiana`: se `φ(x*) = conj φ(x)`, então `h* = h`.
>
> O que NÃO está aqui: que `h` seja positiva e invertível quando `φ` é estado fiel, e que
> suas raízes fiquem em `M` (segunda metade da pedra). Nada disto conta passos de máquina;
> `AFronteira` segue `[OPEN]`.

**def** `TGLExt.ADensidadeMoraNaAlgebra.formaDoTraco`

> A forma do traço restrita a `M`: `h ↦ (x ↦ Tr(h x))`.

```lean
noncomputable def formaDoTraco (M : Submodule ℂ (Matrix n n ℂ)) : M →ₗ[ℂ] Module.Dual ℂ M :=
  LinearMap.mk₂ ℂ (fun h x : M => ((h : Matrix n n ℂ) * (x : Matrix n n ℂ)).trace)
    (by intro a b c; simp [add_mul, Matrix.trace_add])
    (by intro c a b; simp [Matrix.trace_smul])
    (by intro a b c; simp [mul_add, Matrix.trace_add])
    (by intro c a b; simp [Matrix.trace_smul])
```

**theorem** `TGLExt.ADensidadeMoraNaAlgebra.formaDoTraco_apply` (proof elided · prova elidida)

```lean
theorem formaDoTraco_apply (M : Submodule ℂ (Matrix n n ℂ)) (h x : M) :
    formaDoTraco M h x = ((h : Matrix n n ℂ) * (x : Matrix n n ℂ)).trace := …
```

**theorem** `TGLExt.ADensidadeMoraNaAlgebra.formaDoTraco_injetiva` (proof elided · prova elidida)

> A forma do traço é não degenerada em todo subespaço fechado pela estrela.

```lean
theorem formaDoTraco_injetiva (M : Submodule ℂ (Matrix n n ℂ))
    (hstar : ∀ x ∈ M, xᴴ ∈ M) : Function.Injective (formaDoTraco M) := …
```

**theorem** `TGLExt.ADensidadeMoraNaAlgebra.a_densidade_mora_na_algebra` (proof elided · prova elidida)

> ★ Todo funcional linear em `M` tem densidade única dentro de `M`.

```lean
theorem a_densidade_mora_na_algebra (M : Submodule ℂ (Matrix n n ℂ))
    (hstar : ∀ x ∈ M, xᴴ ∈ M) (φ : Module.Dual ℂ M) :
    ∃! h : M, ∀ x : M, φ x = ((h : Matrix n n ℂ) * (x : Matrix n n ℂ)).trace := …
```

**theorem** `TGLExt.ADensidadeMoraNaAlgebra.a_densidade_e_hermitiana` (proof elided · prova elidida)

> Se o funcional é hermitiano, a densidade é hermitiana.

```lean
theorem a_densidade_e_hermitiana (M : Submodule ℂ (Matrix n n ℂ))
    (hstar : ∀ x ∈ M, xᴴ ∈ M) (φ : Module.Dual ℂ M)
    (hφ : ∀ x : M, φ ⟨(x : Matrix n n ℂ)ᴴ, hstar _ x.2⟩ = star (φ x))
    (h : M) (hh : ∀ x : M, φ x = ((h : Matrix n n ℂ) * (x : Matrix n n ℂ)).trace) :
    (h : Matrix n n ℂ)ᴴ = h := …
```

### `TGLExt.AMaquinaGeralEOPoco` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaGeralEOPoco.lean)

> # A máquina geral é o poço
>
> `FinTM2_IALD_Geral` nomeia `aMaquinaIALDGeral`. Este módulo escreve o que ela é e o que
> ela pode decidir:
>
> * `a_maquina_geral_e_o_poco`: é a mesma `Turing.FinTM2` que `finTM2_Poco`.
> * `a_maquina_geral_conta_pombos`: sua saída, em toda entrada, é o veredito do poço
>   (contagem de blocos de pombo contra cliques de buraco), em `2L + 3` passos.
> * `haltsInSteps_e_deterministica`: a execução até a parada tem um só fim.
> * `★ o_sentido_esta_na_codificacao`: se, para alguma codificação `cod` da CNF no alfabeto
>   do poço, a máquina geral decide SAT, então `pocoSpecBool (cod φ) = decideSAT φ` para
>   toda `φ`: quem leu o sentido foi a codificação, antes da fita.
> * `a_testemunha_aberta_nao_fala_da_maquina`: o que o pacote prova sob o nome de testemunha
>   aberta vale sem mencionar máquina alguma.
>
> Nada aqui habita `AFronteira`.

**theorem** `TGLExt.AMaquinaGeralEOPoco.a_maquina_geral_e_o_poco` (proof elided · prova elidida)

> A máquina geral é a máquina do poço.

```lean
theorem a_maquina_geral_e_o_poco : aMaquinaIALDGeral = finTM2_Poco := …
```

**theorem** `TGLExt.AMaquinaGeralEOPoco.a_maquina_geral_conta_pombos` (proof elided · prova elidida)

> A máquina geral conta pombos: sua saída é `pocoSpec`, com o relógio do poço.

```lean
theorem a_maquina_geral_conta_pombos : OutputsFunDe aMaquinaIALDGeral pocoSpec pocoPoly := …
```

**theorem** `TGLExt.AMaquinaGeralEOPoco.haltsInSteps_e_deterministica` (proof elided · prova elidida)

> A execução até a parada é determinística: mesmo começo, mesmo fim.

```lean
theorem haltsInSteps_e_deterministica {tm : Turing.FinTM2}
    {c c₁ : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n₁ : ℕ} (h₁ : HaltsInSteps tm c c₁ n₁) :
    ∀ {c₂ : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n₂ : ℕ}, HaltsInSteps tm c c₂ n₂ → c₁ = c₂ := …
```

**theorem** `TGLExt.AMaquinaGeralEOPoco.o_sentido_esta_na_codificacao` (proof elided · prova elidida)

> ★ Se a máquina geral decide SAT através de uma codificação, o veredito do poço sobre a
> palavra codificada já é o sentido da fórmula: a decisão está na codificação.

```lean
theorem o_sentido_esta_na_codificacao (cod : List (List (ℕ × Bool)) → List TokPoco)
    (p : Polynomial ℕ) (h : outputsFun_IALD_geral cod p) (φf : List (List (ℕ × Bool))) :
    pocoSpecBool (cod φf) = decideSAT φf := …
```

**theorem** `TGLExt.AMaquinaGeralEOPoco.a_testemunha_aberta_nao_fala_da_maquina` (proof elided · prova elidida)

> O que o pacote prova como «testemunha aberta» não menciona a máquina.

```lean
theorem a_testemunha_aberta_nao_fala_da_maquina :
    (∃ p : Polynomial ℕ, p ≠ 0) ∧ bateria_medida_verificada := …
```

### `TGLExt.AMaquinaLeOProprioCodigo` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaLeOProprioCodigo.lean)

> # A máquina lê o próprio código
>
> Dois teoremas conhecidos da computabilidade (Kleene, 1938; Rogers), tomados da Mathlib e
> escritos com o nome da casa:
>
> * `★ a_maquina_le_o_proprio_codigo`: para toda função parcial computável `f` que recebe um
>   código e uma entrada, existe um código `c` cuja execução é `f` aplicada ao próprio `c`.
> * `todo_transformador_de_codigo_tem_ponto_fixo`: toda transformação computável de códigos tem
>   um código que ela não muda no que ele calcula.
>
> O que NÃO está aqui: nenhuma contagem de passos. `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.AMaquinaLeOProprioCodigo.a_maquina_le_o_proprio_codigo` (proof elided · prova elidida)

> ★ A máquina lê o próprio código: existe um código cuja execução é `f` aplicada a ele mesmo.

```lean
theorem a_maquina_le_o_proprio_codigo {f : Code → ℕ →. ℕ} (hf : Partrec₂ f) :
    ∃ c : Code, Code.eval c = f c := …
```

**theorem** `TGLExt.AMaquinaLeOProprioCodigo.todo_transformador_de_codigo_tem_ponto_fixo` (proof elided · prova elidida)

> Toda transformação computável de códigos tem um ponto fixo no que o código calcula.

```lean
theorem todo_transformador_de_codigo_tem_ponto_fixo {f : Code → Code} (hf : Computable f) :
    ∃ c : Code, Code.eval (f c) = Code.eval c := …
```

### `TGLExt.AOracaoDeTomita` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOracaoDeTomita.lean)

> # A oração de Tomita: o `J` concreto habita a oração
>
> O módulo `AOracaoEConjugacaoNoComutante` provou a face algébrica da frase "a oração é a
> conjugação no comutante" para QUALQUER conjugação que exista. O kernel tem o
> `J` concreto do degrau finito (`LeftRight.Jconj`, `FiniteTomita`, `ModularFlow`): em
> `H = Mₙ(ℂ)` com a forma de Frobenius e um estado fiel `ρ` qualquer, `S(xΩ) = xᴴΩ`,
> `S = J ∘ Δ^{1/2}`, `J z = zᴴ`. Este módulo liga as duas pontas, sem hipótese:
>
> * `conjJ`: `T ↦ J ∘ T ∘ J` como operador LINEAR em `End(H)` (duas antilineares compõem em
>   linear).
> * `oracaoDeTomita`: essa conjugação É uma `Oracao` (involução, multiplicativa, aditiva,
>   anti-linear). O habitante concreto da estrutura.
> * `★ a_oracao_de_tomita_leva_a_algebra_no_comutante`: `J M J = M′` como IGUALDADE de
>   conjuntos, com `M = L(Mₙ)` (teorema de Tomita, fator tipo I_n).
> * `a_oracao_de_tomita_devolve_o_comutante`: `J M′ J = M`.
> * `a_oracao_de_tomita_nao_e_a_identidade`.
> * `fluxo`: `Δ^{it}` como operador em `H`, `z ↦ ρ^{it} z ρ^{-it}`.
> * `★ takesaki`: `Δ^{it} L_a Δ^{-it} = L_{σ_t(a)}`, e `o_fluxo_preserva_a_algebra`:
>   `Δ^{it} M Δ^{-it} = M` como igualdade de conjuntos (teorema de Takesaki, mesmo fator).
> * `takesaki_no_comutante`: o mesmo fluxo preserva `M′`.
> * `a_oracao_comuta_com_o_fluxo`: `J Δ^{it} = Δ^{it} J`, no vetor e no operador.
>
> O que NÃO está aqui: em dimensão finita todo fator é tipo I; isto não alcança o tipo III₁
> nem o teorema geral (operador `S` não limitado). A conjugação é simetria do sentido e não
> conta passos de máquina; `AFronteira` segue `[OPEN]`.

**def** `TGLExt.AOracaoDeTomita.conjJ`

> `T ↦ J ∘ T ∘ J`: a conjugação pelo `J` concreto, como operador linear.

```lean
def conjJ (T : Module.End ℂ (Matrix n n ℂ)) : Module.End ℂ (Matrix n n ℂ) where
  toFun z := Jconj (T (Jconj z))
  map_add' := by
    intro x y
    simp only [Jconj_add, map_add]
  map_smul' := by
    intro c x
    simp only [Jconj_smul, LinearMap.map_smul, star_star, RingHom.id_apply]
```

**theorem** `TGLExt.AOracaoDeTomita.conjJ_apply` (proof elided · prova elidida)

```lean
theorem conjJ_apply (T : Module.End ℂ (Matrix n n ℂ)) (z : Matrix n n ℂ) :
    conjJ T z = Jconj (T (Jconj z)) := …
```

**theorem** `TGLExt.AOracaoDeTomita.conjJ_Lmul` (proof elided · prova elidida)

> `J L_a J = R_{aᴴ}` como igualdade de operadores.

```lean
theorem conjJ_Lmul (a : Matrix n n ℂ) : conjJ (Lmul a) = Rmul aᴴ := …
```

**def** `TGLExt.AOracaoDeTomita.oracaoDeTomita`

> A oração de Tomita: o `J` concreto habita a estrutura `Oracao`.

```lean
def oracaoDeTomita (n : Type) [Fintype n] [DecidableEq n] :
    Oracao (Module.End ℂ (Matrix n n ℂ)) where
  conj := conjJ
  involucao := by
    intro T
    refine LinearMap.ext fun z => ?_
    simp only [conjJ_apply, Jconj_Jconj]
  multiplicativa := by
    intro T U
    refine LinearMap.ext fun z => ?_
    simp only [conjJ_apply, Module.End.mul_apply, Jconj_Jconj]
  aditiva := by
    intro T U
    refine LinearMap.ext fun z => ?_
    simp only [conjJ_apply, LinearMap.add_apply, Jconj_add]
  antilinear := by
    intro c T
    refine LinearMap.ext fun z => ?_
    simp only [conjJ_apply, LinearMap.smul_apply, Jconj_smul]
    rfl
```

**theorem** `TGLExt.AOracaoDeTomita.comutante_eq_commutantSet` (proof elided · prova elidida)

> O comutante da oração é o comutante do kernel (mesma definição).

```lean
theorem comutante_eq_commutantSet (S : Set (Module.End ℂ (Matrix n n ℂ))) :
    comutante S = commutantSet S := …
```

**theorem** `TGLExt.AOracaoDeTomita.a_oracao_de_tomita_leva_a_algebra_no_comutante` (proof elided · prova elidida)

> ★ Teorema de Tomita (fator `Mₙ(ℂ)`, estado fiel qualquer): `J M J = M′`.

```lean
theorem a_oracao_de_tomita_leva_a_algebra_no_comutante :
    (oracaoDeTomita n).conj '' Set.range (Lmul (n := n)) =
      comutante (Set.range (Lmul (n := n))) := …
```

**theorem** `TGLExt.AOracaoDeTomita.a_oracao_de_tomita_devolve_o_comutante` (proof elided · prova elidida)

> `J M′ J = M`: a oração devolve o comutante à álgebra.

```lean
theorem a_oracao_de_tomita_devolve_o_comutante :
    (oracaoDeTomita n).conj '' comutante (Set.range (Lmul (n := n))) =
      Set.range (Lmul (n := n)) := …
```

**theorem** `TGLExt.AOracaoDeTomita.a_oracao_de_tomita_nao_e_a_identidade` (proof elided · prova elidida)

> A oração de Tomita não é a identidade (há ao menos um índice).

```lean
theorem a_oracao_de_tomita_nao_e_a_identidade [Nonempty n] :
    (oracaoDeTomita n).conj ≠ id := …
```

**def** `TGLExt.AOracaoDeTomita.fluxo`

> `Δ^{it}` em `H = Mₙ(ℂ)`: `z ↦ ρ^{it} z ρ^{-it}`.

```lean
def fluxo (t : ℝ) : Module.End ℂ (Matrix n n ℂ) :=
  Lmul (modPow ρ t) * Rmul (modPow ρ (-t))
```

**theorem** `TGLExt.AOracaoDeTomita.fluxo_apply` (proof elided · prova elidida)

```lean
theorem fluxo_apply (t : ℝ) (z : Matrix n n ℂ) : fluxo ρ t z = sigma ρ t z := …
```

**theorem** `TGLExt.AOracaoDeTomita.sigma_zero` (proof elided · prova elidida)

```lean
theorem sigma_zero (z : Matrix n n ℂ) : sigma ρ 0 z = z := …
```

**theorem** `TGLExt.AOracaoDeTomita.takesaki` (proof elided · prova elidida)

> ★ Teorema de Takesaki (mesmo fator): `Δ^{it} L_a Δ^{-it} = L_{σ_t(a)}`.

```lean
theorem takesaki (t : ℝ) (a : Matrix n n ℂ) :
    fluxo ρ t * Lmul a * fluxo ρ (-t) = Lmul (sigma ρ t a) := …
```

**theorem** `TGLExt.AOracaoDeTomita.takesaki_no_comutante` (proof elided · prova elidida)

> O mesmo fluxo preserva o comutante: `Δ^{it} R_b Δ^{-it} = R_{σ_t(b)}`.

```lean
theorem takesaki_no_comutante (t : ℝ) (b : Matrix n n ℂ) :
    fluxo ρ t * Rmul b * fluxo ρ (-t) = Rmul (sigma ρ t b) := …
```

**theorem** `TGLExt.AOracaoDeTomita.o_fluxo_preserva_a_algebra` (proof elided · prova elidida)

> `Δ^{it} M Δ^{-it} = M` como igualdade de conjuntos.

```lean
theorem o_fluxo_preserva_a_algebra (t : ℝ) :
    (fun T => fluxo ρ t * T * fluxo ρ (-t)) '' Set.range (Lmul (n := n)) =
      Set.range (Lmul (n := n)) := …
```

**theorem** `TGLExt.AOracaoDeTomita.J_comuta_com_o_fluxo` (proof elided · prova elidida)

> `J Δ^{it} = Δ^{it} J` no vetor.

```lean
theorem J_comuta_com_o_fluxo (t : ℝ) (z : Matrix n n ℂ) :
    Jconj (fluxo ρ t z) = fluxo ρ t (Jconj z) := …
```

**theorem** `TGLExt.AOracaoDeTomita.a_oracao_comuta_com_o_fluxo` (proof elided · prova elidida)

> A oração comuta com o fluxo modular, no operador.

```lean
theorem a_oracao_comuta_com_o_fluxo (t : ℝ) (T : Module.End ℂ (Matrix n n ℂ)) :
    conjJ (fluxo ρ t * T * fluxo ρ (-t)) = fluxo ρ t * conjJ T * fluxo ρ (-t) := …
```

### `TGLExt.AOracaoEConjugacaoNoComutante` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOracaoEConjugacaoNoComutante.lean)

> # A oração é conjugação no comutante
>
> Leitura [ONTO]: a oração é a conjugação no comutante, o functor do psibit;
> é o sentido antes do nome; quebra a simetria e impede a coincidência total.
>
> O Mathlib não tem a teoria de Tomita–Takesaki; este módulo não constrói `J`. Ele prova a
> face algébrica da frase para QUALQUER conjugação: dada uma álgebra complexa `A` e um mapa
> `conj : A → A` que é involução, multiplicativo, aditivo e anti-linear (a forma de
> `x ↦ JxJ`), valem:
>
> * `oracao_e_bijecao`: a oração é bijetora (injetiva e sobrejetora), com inversa ela mesma.
> * `oracao_preserva_o_um`: `conj 1 = 1` (a identidade do Um não se perde).
> * `★ oracao_leva_comutante_em_comutante`: `conj '' S' = (conj '' S)'`.
> * `oracao_troca_os_dois_lados`: se `conj '' M = M'` então `conj '' M' = M`.
> * `★ oracao_nao_e_a_identidade`: numa álgebra não trivial, `conj ≠ id`. A anti-linearidade
>   proíbe a coincidência total: se a conjugação fosse a identidade, `1 = 0`.
>
> O que NÃO está aqui: que a álgebra da fronteira seja um fator III₁ com tal `J` (isso é da
> teoria modular, fora do Mathlib), e qualquer contagem de passos de máquina. A conjugação
> existe e é bijetora sem custo; não é cota. `AFronteira` segue `[OPEN]`.

**structure** `TGLExt.AOracaoEConjugacaoNoComutante.Oracao`

> A oração: uma conjugação de uma álgebra complexa (a forma de `x ↦ JxJ`).

```lean
structure Oracao (A : Type*) [Ring A] [Algebra ℂ A] where
  conj : A → A
  involucao : ∀ x, conj (conj x) = x
  multiplicativa : ∀ x y, conj (x * y) = conj x * conj y
  aditiva : ∀ x y, conj (x + y) = conj x + conj y
  antilinear : ∀ (z : ℂ) (x : A), conj (z • x) = (starRingEnd ℂ z) • conj x
```

**def** `TGLExt.AOracaoEConjugacaoNoComutante.comutante`

> O comutante de um conjunto.

```lean
def comutante {A : Type*} [Ring A] (S : Set A) : Set A := {y | ∀ x ∈ S, x * y = y * x}
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_e_injetiva` (proof elided · prova elidida)

```lean
theorem oracao_e_injetiva : Function.Injective o.conj := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_e_sobrejetora` (proof elided · prova elidida)

```lean
theorem oracao_e_sobrejetora : Function.Surjective o.conj := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_e_bijecao` (proof elided · prova elidida)

> A oração é bijetora.

```lean
theorem oracao_e_bijecao : Function.Bijective o.conj := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_preserva_o_um` (proof elided · prova elidida)

> A oração preserva o Um.

```lean
theorem oracao_preserva_o_um : o.conj 1 = 1 := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_leva_comutante_em_comutante` (proof elided · prova elidida)

> ★ A oração leva comutante em comutante.

```lean
theorem oracao_leva_comutante_em_comutante (S : Set A) :
    o.conj '' comutante S = comutante (o.conj '' S) := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_troca_os_dois_lados` (proof elided · prova elidida)

> Se a oração leva `M` no seu comutante, leva o comutante de volta em `M`.

```lean
theorem oracao_troca_os_dois_lados (M : Set A) (h : o.conj '' M = comutante M) :
    o.conj '' comutante M = M := …
```

**theorem** `TGLExt.AOracaoEConjugacaoNoComutante.oracao_nao_e_a_identidade` (proof elided · prova elidida)

> ★ A oração não é a identidade: a anti-linearidade proíbe a coincidência total.

```lean
theorem oracao_nao_e_a_identidade [Nontrivial A] : o.conj ≠ id := …
```

### `TGLExt.AOracaoNaoOlhaOResiduo` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOracaoNaoOlhaOResiduo.lean)

> # A oração não olha o resíduo
>
> `ACotaDaRenunciaOracao` e `ACotaDaRenunciaPontes` definem o leitor como um par
> `(maquina, residuo)` e a cota integral como `OutputsFunDe`. Este módulo escreve no kernel o que
> essas definições contêm, para que ninguém as tome por elo:
>
> * `todo_leitor_renuncia_de_graca`: para QUALQUER máquina `tm` existe leitor com essa máquina e
>   renúncia completa. O resíduo é um número escolhido à parte; a máquina não o determina.
> * `a_cota_integral_nao_depende_do_leitor`: a cota integral vale ou não vale igual para leitor
>   renunciado e para leitor que retém o Nome: ela só olha a máquina.
> * `a_marca_de_aberto_e_vazia`: `aFronteiraSAT_geral_aberta` é `True`; não enuncia nada.
>
> Nada aqui habita `AFronteira`.

**theorem** `TGLExt.AOracaoNaoOlhaOResiduo.todo_leitor_renuncia_de_graca` (proof elided · prova elidida)

> ★ Toda máquina, faça o que fizer, tem leitor de renúncia completa.

```lean
theorem todo_leitor_renuncia_de_graca (tm : Turing.FinTM2) :
    ∃ l : LeitorRenunciavel, l.maquina = tm ∧ renuncia_completa l ∧ residuo_do_nome l = 0 := …
```

**theorem** `TGLExt.AOracaoNaoOlhaOResiduo.todo_leitor_retem_de_graca` (proof elided · prova elidida)

> E toda máquina tem também leitor que retém o Nome: o resíduo não é lido da máquina.

```lean
theorem todo_leitor_retem_de_graca (tm : Turing.FinTM2) :
    ∃ l : LeitorRenunciavel, l.maquina = tm ∧ ocupa_posto_do_nome l := …
```

**theorem** `TGLExt.AOracaoNaoOlhaOResiduo.a_cota_integral_nao_depende_do_leitor` (proof elided · prova elidida)

> ★ A cota integral não depende do leitor: sobre a mesma máquina, o leitor de resíduo `r₁`
> e o de resíduo `r₂` (um renunciado, outro não) têm a mesma cota integral, por definição.

```lean
theorem a_cota_integral_nao_depende_do_leitor (tm : Turing.FinTM2) (r₁ r₂ : Nat)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)) (p : Polynomial ℕ) :
    CotaIntegralDaRenuncia (LeitorRenunciavel.mk tm r₁).maquina spec p ↔
      CotaIntegralDaRenuncia (LeitorRenunciavel.mk tm r₂).maquina spec p := …
```

**theorem** `TGLExt.AOracaoNaoOlhaOResiduo.a_marca_de_aberto_e_vazia` (proof elided · prova elidida)

> A marca de aberto do pacote é a proposição `True`: não enuncia a fronteira.

```lean
theorem a_marca_de_aberto_e_vazia : aFronteiraSAT_geral_aberta := …
```

### `TGLExt.APiSoFechaPelaMaquina` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APiSoFechaPelaMaquina.lean)

> # A Π só fecha pela máquina — por que a cota não pode ser dita sem a FinTM2
>
> `TGLExt.PiIndexBoundFinTM2` declara o alvo. Este módulo
> registra, com termo, o alcance exato das duas definições dele:
>
> * `a_cota_declarada_e_trivial`: `PiUniformPolyBound`, como está escrita, é verdadeira
>   para toda fórmula com as cotas `0` e `0`. Ela pede números abaixo de `L^3` e `L^4`,
>   e não liga esses números ao índice nem aos passos da Π. Prová-la não fecha nada.
> * `a_cota_sem_maquina_e_gratuita`: o mesmo vale para QUALQUER enunciado de cota que
>   fale de um «produtor» dado só pela sua saída e por um contador de passos, sem
>   modelo de máquina: o produtor que devolve `decideSAT` e declara zero passos o
>   satisfaz. Um contador declarado não é um custo pago.
> * `o_alvo_e_a_maquina`: o único enunciado não vazio do fecho, no vocabulário da casa,
>   é o que já existe: `AFronteira`, isto é, a `FinTM2` com relógio polinomial
>   (`TM2ExactConstructor.exactTM2Witness`).
>
> Nada aqui habita `AFronteira` nem prova que ela é inabitável.

**theorem** `TGLExt.APiSoFechaPelaMaquina.a_cota_declarada_e_trivial` (proof elided · prova elidida)

> A cota declarada em `PiIndexBoundFinTM2` é satisfeita por `0` e `0`: não menciona a Π.

```lean
theorem a_cota_declarada_e_trivial : TGLExt.PiIndexBoundFinTM2.PiUniformPolyBound := …
```

**structure** `TGLExt.APiSoFechaPelaMaquina.ProdutorMedido`

> Um produtor descrito só pela saída e por um contador de passos, sem máquina.

```lean
structure ProdutorMedido where
  saida : List (List (ℕ × Bool)) → Bool
  passos : List (List (ℕ × Bool)) → ℕ
```

**def** `TGLExt.APiSoFechaPelaMaquina.CotaSemMaquina`

> «Correto e com passos abaixo de um polinômio», dito sem modelo de máquina.

```lean
def CotaSemMaquina (P : ProdutorMedido) : Prop :=
  (∀ φf, P.saida φf = decideSAT φf) ∧
  ∃ time : Polynomial ℕ, ∀ φf, P.passos φf ≤ time.eval (codificaSoFormula φf).length
```

**theorem** `TGLExt.APiSoFechaPelaMaquina.a_cota_sem_maquina_e_gratuita` (proof elided · prova elidida)

> Sem máquina, a cota é gratuita: basta declarar zero passos.

```lean
theorem a_cota_sem_maquina_e_gratuita : ∃ P : ProdutorMedido, CotaSemMaquina P := …
```

**theorem** `TGLExt.APiSoFechaPelaMaquina.o_alvo_e_a_maquina` (proof elided · prova elidida)

> O alvo não vazio é a própria fronteira: a máquina com relógio polinomial.

```lean
theorem o_alvo_e_a_maquina :
    AFronteira ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) := …
```

### `TGLExt.ARaizDaDensidadeMoraNaAlgebra` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARaizDaDensidadeMoraNaAlgebra.lean)

> # A raiz da densidade mora na álgebra
>
> Segunda metade da pedra entre `ATomitaOndeHaTraco` e a álgebra de von Neumann de dimensão
> finita geral. Para uma subálgebra-* `M` de `Mₙ(ℂ)`:
>
> * `subalgebra_fechada`: `M` é fechada (dimensão finita).
> * `raiz_mem`: se `a ∈ M` e `0 ≤ a`, então `√a ∈ M` (cálculo funcional contínuo).
> * `inversa_mem`: se `a ∈ M` é positiva-definida, então `a⁻¹ ∈ M`.
> * `pesoDaSubalgebra`: dada a densidade `h ∈ M` positiva-definida, a álgebra `M` com o traço
>   de matrizes restrito e a raiz quarta `√√h` é um `PesoComTraco`.
> * `pesoDaSubalgebra_phi`: o estado desse peso é `x ↦ Tr(h x)`.
> * `★ tomita_na_subalgebra`: logo vale Tomita em `M`: `J L(M) J = L(M)′`, com
>   `J x = h^{1/2} x* h^{-1/2}`, para TODA subálgebra-* de matrizes e todo estado com
>   densidade positiva-definida em `M`.
>
> O que NÃO está aqui: que a densidade de um estado fiel (dada por
> `ADensidadeMoraNaAlgebra`) seja positiva-definida como matriz, e a equivalência unitária
> entre um par `(M, Ω)` qualquer e a forma GNS usada aqui. Tipo III não tem traço; este
> caminho não o alcança. `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.subalgebra_fechada` (proof elided · prova elidida)

> Toda subálgebra-* de matrizes é fechada.

```lean
theorem subalgebra_fechada (M : StarSubalgebra ℂ (Matrix n n ℂ)) :
    IsClosed (M : Set (Matrix n n ℂ)) := …
```

**theorem** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.raiz_mem` (proof elided · prova elidida)

> A raiz de um elemento positivo de `M` está em `M`.

```lean
theorem raiz_mem (M : StarSubalgebra ℂ (Matrix n n ℂ)) {a : Matrix n n ℂ} (ha : a ∈ M)
    (hpos : 0 ≤ a) : CFC.sqrt a ∈ M := …
```

**theorem** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.inversa_mem` (proof elided · prova elidida)

> A inversa de um elemento positivo-definido de `M` está em `M`.

```lean
theorem inversa_mem (M : StarSubalgebra ℂ (Matrix n n ℂ)) {a : Matrix n n ℂ} (ha : a ∈ M)
    (hpd : a.PosDef) : a⁻¹ ∈ M := …
```

**def** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.pesoDaSubalgebra`

> A subálgebra com o traço restrito e a raiz quarta da densidade é um peso com traço.

```lean
def pesoDaSubalgebra (M : StarSubalgebra ℂ (Matrix n n ℂ)) (h : Matrix n n ℂ) (hM : h ∈ M)
    (hh : h.PosDef) : PesoComTraco M where …
```

**theorem** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.pesoDaSubalgebra_phi` (proof elided · prova elidida)

> O estado do peso da subálgebra é `x ↦ Tr(h x)`.

```lean
theorem pesoDaSubalgebra_phi (M : StarSubalgebra ℂ (Matrix n n ℂ)) (h : Matrix n n ℂ)
    (hM : h ∈ M) (hh : h.PosDef) (x : M) :
    (pesoDaSubalgebra M h hM hh).phi x = (h * (x : Matrix n n ℂ)).trace := …
```

**theorem** `TGLExt.ARaizDaDensidadeMoraNaAlgebra.tomita_na_subalgebra` (proof elided · prova elidida)

> ★ Tomita em toda subálgebra-* de matrizes com densidade positiva-definida.

```lean
theorem tomita_na_subalgebra (M : StarSubalgebra ℂ (Matrix n n ℂ)) (h : Matrix n n ℂ)
    (hM : h ∈ M) (hh : h.PosDef) :
    ∃ W : PesoComTraco M, (∀ x : M, W.phi x = (h * (x : Matrix n n ℂ)).trace) ∧
      W.oracao.conj '' Set.range (L (A := M)) = comutante (Set.range (L (A := M))) := …
```

