<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 205 of 224 · parte 205 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_204.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_206.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    dentroDaVariavelMemo t v raizes = dentroDaVariavel t v raizes := …
```

**theorem** `TGLExt.ODAGDaEliminacao.foraDaVariavelMemo_e` (proof elided · prova elidida)

> Nos fatores válidos, a partição externa memoizada é a partição original.

```lean
theorem foraDaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    foraDaVariavelMemo t v raizes = foraDaVariavel t v raizes := …
```

**def** `TGLExt.ODAGDaEliminacao.dentroComSuporte`

> Partição interna por uma tabela de suporte explicitamente compartilhada.

```lean
def dentroComSuporte (suporte : List Bool) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => suporte[i]?.getD false)
```

**def** `TGLExt.ODAGDaEliminacao.foraComSuporte`

> Partição externa pela mesma tabela de suporte compartilhada.

```lean
def foraComSuporte (suporte : List Bool) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !(suporte[i]?.getD false))
```

**theorem** `TGLExt.ODAGDaEliminacao.dentroComSuporte_e` (proof elided · prova elidida)

> A partição interna compartilhada coincide com a especificação nos IDs válidos.

```lean
theorem dentroComSuporte_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    dentroComSuporte (suporteTabela t v) raizes = dentroDaVariavel t v raizes := …
```

**theorem** `TGLExt.ODAGDaEliminacao.foraComSuporte_e` (proof elided · prova elidida)

> A partição externa compartilhada coincide com a especificação nos IDs válidos.

```lean
theorem foraComSuporte_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    foraComSuporte (suporteTabela t v) raizes = foraDaVariavel t v raizes := …
```

**def** `TGLExt.ODAGDaEliminacao.passoVariavelMemo`

> Passo por suporte com UMA tabela bottom-up compartilhada pelas duas partições.

```lean
def passoVariavelMemo (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelMemo_e` (proof elided · prova elidida)

> A otimização por memoização produz exatamente o mesmo estado que o passo especificado.

```lean
theorem passoVariavelMemo_e (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    passoVariavelMemo s hv v = passoVariavel s hv v := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelMemo_validaID` (proof elided · prova elidida)

> A versão memoizada preserva a validade global da tabela.

```lean
theorem passoVariavelMemo_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelMemo s hv v).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavelMemo` (proof elided · prova elidida)

> A versão memoizada realiza a mesma eliminação existencial.

```lean
theorem leituraPendente_passoVariavelMemo (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelMemo s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoValidoMemo`

> Passo válido com uma única tabela de suporte compartilhada.

```lean
def passoValidoMemo (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelMemo s.estado s.valida v
  valida := passoVariavelMemo_validaID s.estado s.valida v
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValidoMemo_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValidoMemo_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoMemo s v).estado = passoVariavelMemo s.estado s.valida v := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValidoMemo_e` (proof elided · prova elidida)

> O passo válido memoizado é o passo válido original.

```lean
theorem passoValidoMemo_e (s : EstadoValido n) (v : Fin n) :
    passoValidoMemo s v = passoValido s v := …
```

**def** `TGLExt.ODAGDaEliminacao.iteraSuporteMemo`

> Iteração que compartilha uma tabela de suporte por variável.

```lean
def iteraSuporteMemo : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteMemo vs (passoValidoMemo s v)
```

**theorem** `TGLExt.ODAGDaEliminacao.iteraSuporteMemo_e` (proof elided · prova elidida)

> Toda a iteração memoizada produz exatamente o estado da iteração original.

```lean
theorem iteraSuporteMemo_e (vs : List (Fin n)) (s : EstadoValido n) :
    iteraSuporteMemo vs s = iteraSuporte vs s := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporteMemo`

> Decisor SAT com suporte bottom-up compartilhado em cada passo.

```lean
def decideSuporteMemo (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteMemo (List.finRange n) (inicialSuporte f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteMemo_e` (proof elided · prova elidida)

> A otimização não muda o bit do decisor.

```lean
theorem decideSuporteMemo_e (f : CNF n) : decideSuporteMemo f = decideSuporte f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteMemo_e_sat` (proof elided · prova elidida)

> O decisor memoizado é exatamente SAT.

```lean
theorem decideSuporteMemo_e_sat (f : CNF n) : decideSuporteMemo f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteMemo_paraCNF` (proof elided · prova elidida)

> Na entrada crua da fronteira, o decisor memoizado também é `decideSAT`.

```lean
theorem decideSuporteMemo_paraCNF (f : FormulaCrua) :
    decideSuporteMemo (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoSuporteNo`

> Custo abstrato de um nó no modelo de células de lista: avaliação e acessos aos filhos.

```lean
def trabalhoSuporteNo : No n → ℕ
  | .falso => 1
  | .verdadeiro => 1
  | .letra _ => 1
  | .e a b => 1 + (a + 1) + (b + 1)
  | .ou a b => 1 + (a + 1) + (b + 1)
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoSuporteAte`

> Custo da construção bottom-up no modelo de listas: acesso à entrada, `append` do prefixo
>  e avaliação do nó. Não é uma contagem de transições TM2.

```lean
def trabalhoSuporteAte (t : List (No n)) (v : Fin n) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
      trabalhoSuporteAte t v k + (k + 1) + (suporteAte t v k).length +
        trabalhoSuporteNo (t[k]?.getD .falso)
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoSuporteNo_limitado` (proof elided · prova elidida)

> Numa tabela válida, o trabalho do nó `k` é limitado pelos dois IDs dos filhos.

```lean
theorem trabalhoSuporteNo_limitado (t : List (No n)) (hv : ValidaID t) (k : ℕ)
    (hk : k < t.length) :
    trabalhoSuporteNo (t[k]?.getD .falso) ≤ 2 * k + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoSuporteAte_cota` (proof elided · prova elidida)

> A construção do suporte até `k` custa no máximo `2k²` no modelo declarado de listas.

```lean
theorem trabalhoSuporteAte_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → trabalhoSuporteAte t v k ≤ 2 * k ^ 2 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoSuporteTabela_cota` (proof elided · prova elidida)

> Custo quadrático da tabela completa de suporte no modelo declarado de listas.

```lean
theorem trabalhoSuporteTabela_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    trabalhoSuporteAte t v t.length ≤ 2 * t.length ^ 2 := …
```

**structure** `TGLExt.ODAGDaEliminacao.EstadoRestricao`

> Estado da restrição topológica: nova tabela e destinos dos IDs do prefixo antigo.

```lean
structure EstadoRestricao (n : ℕ) where
  tabela : List (No n)
  mapa : List ℕ
```

**def** `TGLExt.ODAGDaEliminacao.noRestritoCom`

> Nó restringido usando os destinos já calculados para os filhos.

```lean
def noRestritoCom (v : Fin n) (b : Bool) (mapa : List ℕ) (no : No n) : No n :=
  match no with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => if l.var = v then (if b = l.pos then .verdadeiro else .falso) else .letra l
  | .e a c => .e (mapa[a]?.getD 0) (mapa[c]?.getD 0)
  | .ou a c => .ou (mapa[a]?.getD 0) (mapa[c]?.getD 0)
```

**def** `TGLExt.ODAGDaEliminacao.passoRestricao`

> Um passo processa uma única posição antiga e registra o destino da sua restrição.

```lean
def passoRestricao (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : EstadoRestricao n :=
  let r := internoNo (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
  { tabela := r.1, mapa := s.mapa ++ [r.2] }
```

**def** `TGLExt.ODAGDaEliminacao.restringeAte`

> Processa as primeiras `k` posições antigas, começando numa tabela-base arbitrária.

```lean
def restringeAte (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) : ℕ → EstadoRestricao n
  | 0 => ⟨base, []⟩
  | k + 1 => passoRestricao t v b k (restringeAte t v b base k)
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeAte_mapa_length` (proof elided · prova elidida)

> O mapa produzido tem uma posição por nó processado.

```lean
theorem restringeAte_mapa_length (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) :
    ∀ k : ℕ, (restringeAte t v b base k).mapa.length = k := …
```

**def** `TGLExt.ODAGDaEliminacao.BomEstadoRestricao`

> Validade da tabela, extensão da base e destinos válidos do mapa.

```lean
def BomEstadoRestricao (base : List (No n)) (s : EstadoRestricao n) : Prop :=
  ValidaID s.tabela ∧ Extensao base s.tabela ∧ ∀ i ∈ s.mapa, i < s.tabela.length
```

**theorem** `TGLExt.ODAGDaEliminacao.getD_mapa_mem` (proof elided · prova elidida)

> Um ID dentro do domínio do mapa denota um membro da lista de destinos.

```lean
theorem getD_mapa_mem (mapa : List ℕ) (i : ℕ) (hi : i < mapa.length) :
    mapa[i]?.getD 0 ∈ mapa := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoRestricao_bom` (proof elided · prova elidida)

> Um passo preserva a boa estrutura quando o mapa cobre exatamente o prefixo atual.

```lean
theorem passoRestricao_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    BomEstadoRestricao base (passoRestricao t v b k s) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeAte_bom` (proof elided · prova elidida)

> Toda a restrição topológica preserva validade, extensão e destinos.

```lean
theorem restringeAte_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ k : ℕ, BomEstadoRestricao base (restringeAte t v b base k) := …
```

**def** `TGLExt.ODAGDaEliminacao.restringeIDMemo`

> Restrição de um ID depois de processar a tabela antiga inteira.

```lean
def restringeIDMemo (t : List (No n)) (_hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (i : ℕ) : List (No n) × ℕ :=
  let r := restringeAte t v b base t.length
  (r.tabela, r.mapa[i]?.getD 0)
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeIDMemo_propriedades` (proof elided · prova elidida)

> A restrição memoizada produz tabela válida, extensão da base e raiz válida.

```lean
theorem restringeIDMemo_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_restringeAte` (proof elided · prova elidida)

> Correção da restrição topológica: o destino mapeado lê a tabela antiga após atualizar a letra.

```lean
theorem avaliaID_restringeAte (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ) (x : Fin n → Bool) (f : ℕ),
      i < k → i < f → (restringeAte t v b base k).mapa[i]?.getD 0 < f →
      avaliaID (restringeAte t v b base k).tabela x f
        ((restringeAte t v b base k).mapa[i]?.getD 0) =
        avaliaID t (Function.update x v b) f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_restringeIDMemo` (proof elided · prova elidida)

> Correção da restrição memoizada de um ID depois da tabela inteira.

```lean
theorem avaliaID_restringeIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length)
    (x : Fin n → Bool) (f : ℕ) (hif : i < f)
    (hrf : (restringeIDMemo t hv v b base i).2 < f) :
    avaliaID (restringeIDMemo t hv v b base i).1 x f
      (restringeIDMemo t hv v b base i).2 = avaliaID t (Function.update x v b) f i := …
```

**def** `TGLExt.ODAGDaEliminacao.eliminaIDMemo`

> Eliminação existencial com as duas restrições topológicas. A primeira face parte da própria
>  tabela, preservando todos os IDs externos; a segunda usa a tabela da primeira como base.

```lean
def eliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  internoNo (.ou a.2 b.2) b.1
```

**theorem** `TGLExt.ODAGDaEliminacao.eliminaIDMemo_propriedades` (proof elided · prova elidida)

> A eliminação topológica preserva validade, todos os IDs antigos e produz raiz válida.

```lean
theorem eliminaIDMemo_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemo` (proof elided · prova elidida)

> A eliminação topológica lê exatamente a disjunção das duas faces da tabela original.

```lean
theorem avaliaID_eliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaIDMemo t hv v i).2 < f) :
    avaliaID (eliminaIDMemo t hv v i).1 x f (eliminaIDMemo t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemo_existe` (proof elided · prova elidida)

> A eliminação topológica realiza o quantificador existencial booleano.

```lean
theorem avaliaID_eliminaIDMemo_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaIDMemo t hv v i).2 < f) :
    avaliaID (eliminaIDMemo t hv v i).1 x f (eliminaIDMemo t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoVariavelTop`

> Passo por suporte com suporte compartilhado e eliminação inteiramente topológica.

```lean
def passoVariavelTop (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelTop_validaID` (proof elided · prova elidida)

> O passo inteiramente topológico preserva a validade.

```lean
theorem passoVariavelTop_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelTop s hv v).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelTop_tamanho` (proof elided · prova elidida)

> O passo inteiramente topológico nunca diminui a tabela.

```lean
theorem passoVariavelTop_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavelTop s hv v).tabela.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavelTop` (proof elided · prova elidida)

> O passo inteiramente topológico realiza a mesma eliminação existencial na leitura conjunta.

```lean
theorem leituraPendente_passoVariavelTop (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelTop s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoValidoTop`

> Estado válido depois de um passo inteiramente topológico.

```lean
def passoValidoTop (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelTop s.estado s.valida v
  valida := passoVariavelTop_validaID s.estado s.valida v
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValidoTop_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValidoTop_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoTop s v).estado = passoVariavelTop s.estado s.valida v := …
```

**def** `TGLExt.ODAGDaEliminacao.iteraSuporteTop`

> Iteração inteiramente topológica na ordem fornecida.

```lean
def iteraSuporteTop : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteTop vs (passoValidoTop s v)
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteTop` (proof elided · prova elidida)

> A iteração topológica abre exatamente as variáveis da lista e preserva as demais.

```lean
theorem leitura_iteraSuporteTop (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteTop vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteTop_todas` (proof elided · prova elidida)

> Depois de todas as variáveis, a palavra inicial é irrelevante também na versão topológica.

```lean
theorem leitura_iteraSuporteTop_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteTop (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporteTop`

> Decisor SAT com suporte e ambas as restrições calculados topologicamente.

```lean
def decideSuporteTop (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteTop (List.finRange n) (inicialSuporte f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteTop_e_sat` (proof elided · prova elidida)

> O decisor inteiramente topológico é exatamente SAT.

```lean
theorem decideSuporteTop_e_sat (f : CNF n) : decideSuporteTop f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteTop_e` (proof elided · prova elidida)

> O decisor topológico tem o mesmo bit que o decisor original.

```lean
theorem decideSuporteTop_e (f : CNF n) : decideSuporteTop f = decideSuporte f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteTop_paraCNF` (proof elided · prova elidida)

> Na entrada crua da fronteira, o decisor topológico é `decideSAT`.

```lean
theorem decideSuporteTop_paraCNF (f : FormulaCrua) :
    decideSuporteTop (paraCNF f) = decideSAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoSuporteNo_global` (proof elided · prova elidida)

> O custo de leitura de um nó vale fora da tabela também: fora do domínio, é o terminal falso.

```lean
theorem trabalhoSuporteNo_global (t : List (No n)) (hv : ValidaID t) (k : ℕ) :
    trabalhoSuporteNo (t[k]?.getD .falso) ≤ 2 * k + 1 := …
```

**def** `TGLExt.ODAGDaEliminacao.orcamentoPassoRestricao`

> Orçamento conservador de um passo da restrição, no modelo de células de lista:
>  lê o nó antigo, consulta os destinos dos filhos, procura o nó novo e admite os dois appends.

```lean
def orcamentoPassoRestricao (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : ℕ :=
  (k + 1) + trabalhoSuporteNo (t[k]?.getD .falso) + s.mapa.length + s.tabela.length +
    trabalhoProcura (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoPassoRestricao_limitado` (proof elided · prova elidida)

> Um passo da restrição é limitado pela posição antiga e pela tabela atual.

```lean
theorem orcamentoPassoRestricao_limitado (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (k : ℕ) (s : EstadoRestricao n) (hml : s.mapa.length = k) :
    orcamentoPassoRestricao t v b k s ≤ 4 * k + 2 * s.tabela.length + 3 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeAte_length_passo` (proof elided · prova elidida)

> Cada passo da restrição só pode acrescentar nós.

```lean
theorem restringeAte_length_passo (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) (k : ℕ) :
    (restringeAte t v b base k).tabela.length ≤ (restringeAte t v b base (k + 1)).tabela.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeAte_length_mono` (proof elided · prova elidida)

> O tamanho da tabela é monotônico entre quaisquer dois prefixos.

```lean
theorem restringeAte_length_mono (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) :
    ∀ j k : ℕ, j ≤ k →
      (restringeAte t v b base j).tabela.length ≤ (restringeAte t v b base k).tabela.length := …
```

**def** `TGLExt.ODAGDaEliminacao.orcamentoRestricaoAte`

> Orçamento acumulado da restrição dos primeiros `k` nós.

```lean
def orcamentoRestricaoAte (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) : ℕ → ℕ
  | 0 => 0
  | k + 1 => orcamentoRestricaoAte t v b base k +
      orcamentoPassoRestricao t v b k (restringeAte t v b base k)
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoRestricaoAte_cota` (proof elided · prova elidida)

> O orçamento dos primeiros `k` nós depende de `k` e da tabela final desse prefixo.

```lean
theorem orcamentoRestricaoAte_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    ∀ k : ℕ, k ≤ t.length → orcamentoRestricaoAte t v b base k ≤
      k * (4 * k + 2 * (restringeAte t v b base k).tabela.length + 3) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoRestricaoCompleta_cota` (proof elided · prova elidida)

> Restrição completa: `|t|·(4|t| + 2|tFinal| + 3)` no modelo conservador declarado.

```lean
theorem orcamentoRestricaoCompleta_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    orcamentoRestricaoAte t v b base t.length ≤
      t.length * (4 * t.length + 2 * (restringeAte t v b base t.length).tabela.length + 3) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoRestricaoCompleta_polinomial` (proof elided · prova elidida)

> Se a entrada e a saída da restrição são limitadas por `p.eval L`, o orçamento é `(6p²+3p).eval L`.

```lean
theorem orcamentoRestricaoCompleta_polinomial (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (L : ℕ) (p : Polynomial ℕ)
    (ht : t.length ≤ p.eval L)
    (hf : (restringeAte t v b base t.length).tabela.length ≤ p.eval L) :
    orcamentoRestricaoAte t v b base t.length ≤ (6 * p ^ 2 + 3 * p).eval L := …
```

**theorem** `TGLExt.ODAGDaEliminacao.iteraSuporteTop_append` (proof elided · prova elidida)

> Iterar uma concatenação é iterar o segundo bloco depois do primeiro.

```lean
theorem iteraSuporteTop_append (a b : List (Fin n)) (s : EstadoValido n) :
    iteraSuporteTop (a ++ b) s = iteraSuporteTop b (iteraSuporteTop a s) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.iteraSuporteTop_tamanho` (proof elided · prova elidida)

> A tabela produzida pela iteração topológica nunca diminui.

```lean
theorem iteraSuporteTop_tamanho (vs : List (Fin n)) (s : EstadoValido n) :
    s.estado.tabela.length ≤ (iteraSuporteTop vs s).estado.tabela.length := …
```

**def** `TGLExt.ODAGDaEliminacao.CotaPolinomialDosEstadosTop`

> CONDIÇÃO EM ABERTO, sem habitante construído: todos os estados alcançados pela iteração,
> para toda lista de variáveis, têm tabela mais raízes limitadas por um polinômio da entrada crua.

```lean
def CotaPolinomialDosEstadosTop : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (vs : List (Fin (nomesDaFita f))),
    let s := (iteraSuporteTop vs (inicialSuporte (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoRestricaoCompleta_por_barreira` (proof elided · prova elidida)

> Forma natural da cota da restrição sob uma barreira comum `B`.

```lean
theorem orcamentoRestricaoCompleta_por_barreira (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (b : Bool) (base : List (No n)) (B : ℕ)
    (ht : t.length ≤ B) (hf : (restringeAte t v b base t.length).tabela.length ≤ B) :
    orcamentoRestricaoAte t v b base t.length ≤ 6 * B ^ 2 + 3 * B := …
```

**def** `TGLExt.ODAGDaEliminacao.orcamentoEliminaIDMemo`

> Orçamento da eliminação topológica: as duas restrições e a procura do nó OU.

```lean
def orcamentoEliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  1 + orcamentoRestricaoAte t v false t t.length + orcamentoRestricaoAte t v true a.1 t.length +
    trabalhoProcura (.ou a.2 b.2) b.1
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoEliminaIDMemo_limitado` (proof elided · prova elidida)

> Sob uma barreira `B` para a tabela inicial e as duas faces, a eliminação é quadrática.

```lean
theorem orcamentoEliminaIDMemo_limitado (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (_hi : i < t.length) (B : ℕ)
    (ht : t.length ≤ B)
    (ha : (restringeAte t v false t t.length).tabela.length ≤ B)
    (hb : (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela.length ≤ B) :
    orcamentoEliminaIDMemo t hv v i ≤ 12 * B ^ 2 + 7 * B + 2 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.orcamentoEliminaIDMemo_polinomial` (proof elided · prova elidida)

> Forma polinomial da cota da eliminação sob a barreira `p.eval L`.

```lean
theorem orcamentoEliminaIDMemo_polinomial (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (L : ℕ) (p : Polynomial ℕ)
    (ht : t.length ≤ p.eval L)
    (ha : (restringeAte t v false t t.length).tabela.length ≤ p.eval L)
    (hb : (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela.length ≤ p.eval L) :
    orcamentoEliminaIDMemo t hv v i ≤ (12 * p ^ 2 + 7 * p + 2).eval L := …
```

**def** `TGLExt.ODAGDaEliminacao.internoE`

> Conjunção canônica por IDs: constantes falsas anulam, verdadeiras desaparecem e ramos iguais
>  são compartilhados. Só cria um nó `E` quando nenhuma dessas regras se aplica.

```lean
def internoE (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  if t[a]? = some .falso ∨ t[b]? = some .falso then internoNo .falso t
  else if t[a]? = some .verdadeiro then (t, b)
  else if t[b]? = some .verdadeiro then (t, a)
  else if a = b then (t, a)
  else internoNo (.e a b) t
```

**def** `TGLExt.ODAGDaEliminacao.internoOU`

> Disjunção canônica por IDs: constantes verdadeiras anulam, falsas desaparecem e ramos iguais
>  são compartilhados. Só cria um nó `OU` quando nenhuma dessas regras se aplica.

```lean
def internoOU (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  if t[a]? = some .verdadeiro ∨ t[b]? = some .verdadeiro then internoNo .verdadeiro t
  else if t[a]? = some .falso then (t, b)
  else if t[b]? = some .falso then (t, a)
  else if a = b then (t, a)
  else internoNo (.ou a b) t
```

**theorem** `TGLExt.ODAGDaEliminacao.internoE_propriedades` (proof elided · prova elidida)

> A conjunção canônica preserva validade, estende a tabela e devolve ID válido.

```lean
theorem internoE_propriedades (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) :
    let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoOU_propriedades` (proof elided · prova elidida)

> A disjunção canônica preserva validade, estende a tabela e devolve ID válido.

```lean
theorem internoOU_propriedades (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) :
    let r := …
```

**def** `TGLExt.ODAGDaEliminacao.eOpcao`

> Conjunção de leituras opcionais, na mesma forma da avaliação dos nós.

```lean
def eOpcao : Option Bool → Option Bool → Option Bool
  | a, b => a.bind fun va => b.map fun vb => va && vb
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_internoNo_e` (proof elided · prova elidida)

> Avaliação de um `E` internado sem simplificação.

```lean
theorem avaliaID_internoNo_e (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoNo (.e a b) t).2 < f) :
    avaliaID (internoNo (.e a b) t).1 x f (internoNo (.e a b) t).2 =
      eOpcao (avaliaID t x f a) (avaliaID t x f b) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_internoE` (proof elided · prova elidida)

> A conjunção canônica por IDs preserva exatamente a leitura booleana.

```lean
theorem avaliaID_internoE (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoE a b t).2 < f) :
    avaliaID (internoE a b t).1 x f (internoE a b t).2 =
      eOpcao (avaliaID t x f a) (avaliaID t x f b) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_internoNo_ou` (proof elided · prova elidida)

> Avaliação de um `OU` internado sem simplificação.

```lean
theorem avaliaID_internoNo_ou (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoNo (.ou a b) t).2 < f) :
    avaliaID (internoNo (.ou a b) t).1 x f (internoNo (.ou a b) t).2 =
      ouOpcao (avaliaID t x f a) (avaliaID t x f b) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_internoOU` (proof elided · prova elidida)

> A disjunção canônica por IDs preserva exatamente a leitura booleana.

```lean
theorem avaliaID_internoOU (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoOU a b t).2 < f) :
    avaliaID (internoOU a b t).1 x f (internoOU a b t).2 =
      ouOpcao (avaliaID t x f a) (avaliaID t x f b) := …
```

**def** `TGLExt.ODAGDaEliminacao.juntaIDsCanonica`

> Junção de fatores já usando a conjunção canônica por IDs.

```lean
def juntaIDsCanonica (t : List (No n)) : List ℕ → List (No n) × ℕ
  | [] => internoNo .verdadeiro t
  | i :: is =>
      let r := juntaIDsCanonica t is
      internoE i r.2 r.1
```

**theorem** `TGLExt.ODAGDaEliminacao.juntaIDsCanonica_propriedades` (proof elided · prova elidida)

> A junção canônica produz tabela válida, extensão e raiz válida.

```lean
theorem juntaIDsCanonica_propriedades (t : List (No n)) (hv : ValidaID t) :
    ∀ (is : List ℕ), (∀ i ∈ is, i < t.length) →
      let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_juntaIDsCanonica` (proof elided · prova elidida)

> A junção canônica lê a conjunção exata dos fatores, com combustível para toda a tabela final.

```lean
theorem avaliaID_juntaIDsCanonica (t : List (No n)) (hv : ValidaID t) (is : List ℕ)
    (hb : ∀ i ∈ is, i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ is, i + 1 < f) (hfl : (juntaIDsCanonica t is).1.length ≤ f) :
    avaliaID (juntaIDsCanonica t is).1 x f (juntaIDsCanonica t is).2 =
      some (is.all fun i => (avaliaID t x f i).getD false) := …
```

**def** `TGLExt.ODAGDaEliminacao.eliminaIDMemoCanonica`

> Eliminação topológica já usando a disjunção canônica por IDs.

```lean
def eliminaIDMemoCanonica (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  internoOU a.2 b.2 b.1
```

**theorem** `TGLExt.ODAGDaEliminacao.eliminaIDMemoCanonica_propriedades` (proof elided · prova elidida)

> A eliminação canônica preserva validade e todos os IDs antigos.

```lean
theorem eliminaIDMemoCanonica_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemoCanonica` (proof elided · prova elidida)

> A disjunção canônica das duas faces, com combustível explícito para ambas.

```lean
theorem avaliaID_eliminaIDMemoCanonica (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f)
    (haf : (restringeIDMemo t hv v false t i).2 < f)
    (hbf : (restringeIDMemo t hv v true (restringeIDMemo t hv v false t i).1 i).2 < f)
    (hrf : (eliminaIDMemoCanonica t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x f (eliminaIDMemoCanonica t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemoCanonica_existe` (proof elided · prova elidida)

> O existencial canônico, com as mesmas margens explícitas.

```lean
theorem avaliaID_eliminaIDMemoCanonica_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f)
    (haf : (restringeIDMemo t hv v false t i).2 < f)
    (hbf : (restringeIDMemo t hv v true (restringeIDMemo t hv v false t i).1 i).2 < f)
    (hrf : (eliminaIDMemoCanonica t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x f (eliminaIDMemoCanonica t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemoCanonica_canonico` (proof elided · prova elidida)

> Forma canônica: basta o ID antigo ser válido; a tabela final fornece todos os combustíveis.

```lean
theorem avaliaID_eliminaIDMemoCanonica_canonico (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x ((eliminaIDMemoCanonica t hv v i).1.length + 1)
      (eliminaIDMemoCanonica t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) ((eliminaIDMemoCanonica t hv v i).1.length + 1) i = some true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoVariavelCanonico`

> Passo completo com suporte compartilhado, junção canônica e eliminação canônica.

```lean
def passoVariavelCanonico (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelCanonico_validaID` (proof elided · prova elidida)

> O passo canônico preserva a validade global.

```lean
theorem passoVariavelCanonico_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelCanonico s hv v).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelCanonico_tamanho` (proof elided · prova elidida)

> O passo canônico nunca diminui a tabela.

```lean
theorem passoVariavelCanonico_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavelCanonico s hv v).tabela.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavelCanonico` (proof elided · prova elidida)

> O passo canônico realiza exatamente a eliminação existencial da variável.

```lean
theorem leituraPendente_passoVariavelCanonico (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonico s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoValidoCanonico`

> Passo canônico no estado que transporta validade.

```lean
def passoValidoCanonico (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonico s.estado s.valida v
  valida := passoVariavelCanonico_validaID s.estado s.valida v
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValidoCanonico_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValidoCanonico_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCanonico s v).estado = passoVariavelCanonico s.estado s.valida v := …
```

**def** `TGLExt.ODAGDaEliminacao.iteraSuporteCanonico`

> Iteração inteiramente canônica por suporte.

```lean
def iteraSuporteCanonico : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCanonico vs (passoValidoCanonico s v)
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteCanonico` (proof elided · prova elidida)

> A iteração canônica abre exatamente as variáveis da lista.

```lean
theorem leitura_iteraSuporteCanonico (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCanonico vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteCanonico_todas` (proof elided · prova elidida)

> Depois de todas as variáveis, a leitura canônica não depende da palavra inicial.

```lean
theorem leitura_iteraSuporteCanonico_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCanonico (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporteCanonico`

> Decisor SAT com suporte, junção e eliminação canônicos.

```lean
def decideSuporteCanonico (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCanonico (List.finRange n) (inicialSuporte f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCanonico_e_sat` (proof elided · prova elidida)

> O decisor canônico é exatamente SAT.

```lean
theorem decideSuporteCanonico_e_sat (f : CNF n) : decideSuporteCanonico f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCanonico_e` (proof elided · prova elidida)

> O decisor canônico tem o mesmo bit que o decisor original.

```lean
theorem decideSuporteCanonico_e (f : CNF n) : decideSuporteCanonico f = decideSuporte f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCanonico_paraCNF` (proof elided · prova elidida)

> Na entrada crua da fronteira, o decisor canônico é `decideSAT`.

```lean
theorem decideSuporteCanonico_paraCNF (f : FormulaCrua) :
    decideSuporteCanonico (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.Crescente`

> Ordem estrita local: cada cabeça é menor que todos os elementos da cauda.

```lean
def Crescente : List ℕ → Prop
  | [] => True
  | a :: as => (∀ b ∈ as, a < b) ∧ Crescente as
```

**def** `TGLExt.ODAGDaEliminacao.idsAte`

> IDs de zero até `k`, já em ordem crescente.

```lean
def idsAte : ℕ → List ℕ
  | 0 => []
  | k + 1 => idsAte k ++ [k]
```

**theorem** `TGLExt.ODAGDaEliminacao.idsAte_mem` (proof elided · prova elidida)

```lean
@[simp] theorem idsAte_mem (i k : ℕ) : i ∈ idsAte k ↔ i < k := …
```

**theorem** `TGLExt.ODAGDaEliminacao.crescente_concat` (proof elided · prova elidida)

> Crescente é preservada ao acrescentar um maior que todos.

```lean
theorem crescente_concat (l : List ℕ) (k : ℕ) (hc : Crescente l) (hk : ∀ i ∈ l, i < k) :
    Crescente (l ++ [k]) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.crescente_idsAte` (proof elided · prova elidida)

> Os IDs produzidos por `idsAte` são estritamente crescentes.

```lean
theorem crescente_idsAte (k : ℕ) : Crescente (idsAte k) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.crescente_filter`

> Filtrar preserva a ordem estrita.

```lean
theorem crescente_filter (p : ℕ → Bool) : ∀ (l : List ℕ), Crescente l → Crescente (l.filter p)
  | [], _ => trivial
  | a :: as, h => by
      by_cases hp : p a = true
      · simp only [List.filter, hp, Crescente]
        exact ⟨fun b hb => h.1 b (List.mem_filter.mp hb).1, crescente_filter p as h.2⟩
      · simp only [List.filter, hp]
        exact crescente_filter p as h.2
```

**theorem** `TGLExt.ODAGDaEliminacao.crescente_nodup`

> Uma lista estritamente crescente não tem duplicatas.

```lean
theorem crescente_nodup : ∀ (l : List ℕ), Crescente l → l.Nodup
  | [], _ => List.nodup_nil
  | a :: as, h => by
      apply List.nodup_cons.mpr
      exact ⟨fun ha => Nat.lt_irrefl a (h.1 a ha), crescente_nodup as h.2⟩
```

**theorem** `TGLExt.ODAGDaEliminacao.indiceNat_lt_of_crescente` (proof elided · prova elidida)

> Numa lista crescente, a ordem dos IDs coincide com a ordem das posições.

```lean
theorem indiceNat_lt_of_crescente (l : List ℕ) (hc : Crescente l) {a b : ℕ}
    (ha : a ∈ l) (hb : b ∈ l) (hab : a < b) : indiceNat a l < indiceNat b l := …
```

**def** `TGLExt.ODAGDaEliminacao.ordenaVivos`

> Os IDs vivos em ordem estrita da tabela original.

```lean
def ordenaVivos (vivos : List ℕ) (origem : List (No n)) : List ℕ :=
  (idsAte origem.length).filter (fun i => decide (i ∈ vivos))
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_ordenaVivos` (proof elided · prova elidida)

> A ordenação filtra exatamente os vivos dentro do domínio da tabela.

```lean
@[simp] theorem mem_ordenaVivos (vivos : List ℕ) (origem : List (No n)) (i : ℕ) :
    i ∈ ordenaVivos vivos origem ↔ i < origem.length ∧ i ∈ vivos := …
```

**theorem** `TGLExt.ODAGDaEliminacao.crescente_ordenaVivos` (proof elided · prova elidida)

> Os vivos ordenados são estritamente crescentes.

```lean
theorem crescente_ordenaVivos (vivos : List ℕ) (origem : List (No n)) :
    Crescente (ordenaVivos vivos origem) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.ordenaVivos_nodup` (proof elided · prova elidida)

> Os vivos ordenados não têm duplicatas.

```lean
theorem ordenaVivos_nodup (vivos : List ℕ) (origem : List (No n)) :
    (ordenaVivos vivos origem).Nodup := …
```

**theorem** `TGLExt.ODAGDaEliminacao.indiceNat_eq_getElem` (proof elided · prova elidida)

> Numa lista sem duplicatas, a posição recuperada por `getElem?` é `indiceNat`.

```lean
theorem indiceNat_eq_getElem (l : List ℕ) (hn : l.Nodup) {i p : ℕ}
    (hp : l[p]? = some i) : indiceNat i l = p := …
```

**def** `TGLExt.ODAGDaEliminacao.compactacaoOrdenada`

> Compactação dos vivos em ordem estrita dos seus IDs originais.

```lean
def compactacaoOrdenada (vivos : List ℕ) (origem : List (No n)) : List (No n) :=
  compactacaoDosVivos (ordenaVivos vivos origem) origem
```

**theorem** `TGLExt.ODAGDaEliminacao.compactacaoOrdenada_validaID` (proof elided · prova elidida)

> A compactação ordenada produz uma tabela válida por IDs.

```lean
theorem compactacaoOrdenada_validaID (origem : List (No n)) (hv : ValidaID origem)
    (vivos : List ℕ) (_hb : ∀ i ∈ vivos, i < origem.length) (hf : Fechado vivos origem) :
    ValidaID (compactacaoOrdenada vivos origem) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.fechado_ordenaVivos` (proof elided · prova elidida)

> O fechamento original também fecha a lista ordenada dos vivos.

```lean
theorem fechado_ordenaVivos (origem : List (No n)) (hv : ValidaID origem)
    (vivos : List ℕ) (hf : Fechado vivos origem) : Fechado (ordenaVivos vivos origem) origem := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_compactacaoOrdenada` (proof elided · prova elidida)

> A compactação ordenada preserva a leitura de todo ID vivo.

```lean
theorem avaliaID_compactacaoOrdenada {origem : List (No n)} {vivos : List ℕ}
    (hv : ValidaID origem) (hf : Fechado vivos origem) (x : Fin n → Bool)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID (compactacaoOrdenada vivos origem) x f (indiceNat i (ordenaVivos vivos origem)) =
      avaliaID origem x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compactacaoOrdenada_nao_aumenta` (proof elided · prova elidida)

> A compactação ordenada nunca excede a tabela original.

```lean
theorem compactacaoOrdenada_nao_aumenta (vivos : List ℕ) (origem : List (No n)) :
    (compactacaoOrdenada vivos origem).length ≤ origem.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.raizesCompactadasOrdenadas_validas` (proof elided · prova elidida)

> As raízes reindexadas pela coleta ordenada são válidas na tabela compactada.

```lean
theorem raizesCompactadasOrdenadas_validas (origem : List (No n)) (hv : ValidaID origem)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < origem.length) :
    let vivos := …
```

**def** `TGLExt.ODAGDaEliminacao.compactaPendenteOrdenado`

> Estado pendente compactado, com validade global provada.

```lean
def compactaPendenteOrdenado (s : EstadoPendente n) (hv : ValidaID s.tabela) : EstadoPendente n :=
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  { tabela := compactacaoOrdenada vivos s.tabela
    raizes := s.raizes.map fun i => indiceNat i (ordenaVivos vivos s.tabela)
    hb := raizesCompactadasOrdenadas_validas s.tabela hv s.raizes s.hb }
```

**theorem** `TGLExt.ODAGDaEliminacao.compactaPendenteOrdenado_validaID` (proof elided · prova elidida)

> A compactação do estado preserva validade global.

```lean
theorem compactaPendenteOrdenado_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) :
    ValidaID (compactaPendenteOrdenado s hv).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaPendente_compactaOrdenado` (proof elided · prova elidida)

> A leitura conjunta é preservada pela compactação ordenada das raízes.

```lean
theorem avaliaPendente_compactaOrdenado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (x : Fin n → Bool) (f : ℕ) (hf : ∀ i ∈ s.raizes, i < f) :
    avaliaPendente f (compactaPendenteOrdenado s hv) x = avaliaPendente f s x := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compactaPendenteOrdenado_nao_aumenta` (proof elided · prova elidida)

> A compactação do estado nunca aumenta a tabela.

```lean
theorem compactaPendenteOrdenado_nao_aumenta (s : EstadoPendente n) (hv : ValidaID s.tabela) :
    (compactaPendenteOrdenado s hv).tabela.length ≤ s.tabela.length := …
```

**def** `TGLExt.ODAGDaEliminacao.passoVariavelCanonicoCompactado`

> Passo canônico seguido de coleta, ordenação e compactação dos nós vivos.

```lean
def passoVariavelCanonicoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    EstadoPendente n :=
  compactaPendenteOrdenado (passoVariavelCanonico s hv v) (passoVariavelCanonico_validaID s hv v)
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelCanonicoCompactado_validaID` (proof elided · prova elidida)

> O passo compactado preserva validade global.

```lean
theorem passoVariavelCanonicoCompactado_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : ValidaID (passoVariavelCanonicoCompactado s hv v).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavelCanonicoCompactado` (proof elided · prova elidida)

> A compactação depois do passo preserva exatamente a leitura existencial.

```lean
theorem leituraPendente_passoVariavelCanonicoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoCompactado s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoValidoCompactado`

> Passo compactado no estado que transporta validade.

```lean
def passoValidoCompactado (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonicoCompactado s.estado s.valida v
  valida := passoVariavelCanonicoCompactado_validaID s.estado s.valida v
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValidoCompactado_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValidoCompactado_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCompactado s v).estado = passoVariavelCanonicoCompactado s.estado s.valida v := …
```

**def** `TGLExt.ODAGDaEliminacao.iteraSuporteCompactado`

> Iteração canônica com compactação após cada variável.

```lean
def iteraSuporteCompactado : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCompactado vs (passoValidoCompactado s v)
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteCompactado` (proof elided · prova elidida)

> A iteração compactada abre exatamente as variáveis da lista.

```lean
theorem leitura_iteraSuporteCompactado (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactado vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporteCompactado_todas` (proof elided · prova elidida)

> Depois de todas as variáveis, a leitura compactada não depende da palavra inicial.

```lean
theorem leitura_iteraSuporteCompactado_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactado (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporteCompactado`

> Decisor SAT com canonização e compactação após cada eliminação.

```lean
def decideSuporteCompactado (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactado (List.finRange n) (inicialSuporte f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCompactado_e_sat` (proof elided · prova elidida)

> O decisor canônico compactado é exatamente SAT.

```lean
theorem decideSuporteCompactado_e_sat (f : CNF n) : decideSuporteCompactado f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCompactado_e` (proof elided · prova elidida)

> O decisor compactado tem o mesmo bit que o original.

```lean
theorem decideSuporteCompactado_e (f : CNF n) : decideSuporteCompactado f = decideSuporte f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCompactado_paraCNF` (proof elided · prova elidida)

> Na entrada crua da fronteira, o decisor compactado é `decideSAT`.

```lean
theorem decideSuporteCompactado_paraCNF (f : FormulaCrua) :
    decideSuporteCompactado (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.internoDAGCanonica`

> Interning de um DAG já usando os construtores canônicos `E` e `OU`.

```lean
def internoDAGCanonica : Dag n → List (No n) → List (No n) × ℕ
  | .falso, t => internoNo .falso t
  | .verdadeiro, t => internoNo .verdadeiro t
  | .letra l, t => internoNo (.letra l) t
  | .e a b, t =>
      let ra := internoDAGCanonica a t
      let rb := internoDAGCanonica b ra.1
      internoE ra.2 rb.2 rb.1
  | .ou a b, t =>
      let ra := internoDAGCanonica a t
      let rb := internoDAGCanonica b ra.1
      internoOU ra.2 rb.2 rb.1
```

**theorem** `TGLExt.ODAGDaEliminacao.internoE_tamanho_tabela` (proof elided · prova elidida)

> A conjunção canônica também acrescenta no máximo um registro.

```lean
theorem internoE_tamanho_tabela (a b : ℕ) (t : List (No n)) :
    (internoE a b t).1.length ≤ t.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoOU_tamanho_tabela` (proof elided · prova elidida)

> A disjunção canônica também acrescenta no máximo um registro.

```lean
theorem internoOU_tamanho_tabela (a b : ℕ) (t : List (No n)) :
    (internoOU a b t).1.length ≤ t.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAGCanonica_tamanho_tabela` (proof elided · prova elidida)

> O interning canônico tem a mesma cota linear no tamanho sintático do DAG.

```lean
theorem internoDAGCanonica_tamanho_tabela (d : Dag n) (t : List (No n)) :
    (internoDAGCanonica d t).1.length ≤ t.length + tamanho d := …
```

**theorem** `TGLExt.ODAGDaEliminacao.juntaIDs_tamanho_tabela` (proof elided · prova elidida)

> Juntar `k` IDs sem simplificação acrescenta no máximo `k + 1` registros.

```lean
theorem juntaIDs_tamanho_tabela (t : List (No n)) (is : List ℕ) :
    (juntaIDs t is).1.length ≤ t.length + is.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.juntaIDsCanonica_tamanho_tabela` (proof elided · prova elidida)

> A junção canônica tem a mesma cota `k + 1`.

```lean
theorem juntaIDsCanonica_tamanho_tabela (t : List (No n)) (is : List ℕ) :
    (juntaIDsCanonica t is).1.length ≤ t.length + is.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAGCanonica_propriedades` (proof elided · prova elidida)

> O interning canônico produz validade, extensão e raiz válida.

```lean
theorem internoDAGCanonica_propriedades (d : Dag n) :
    ∀ t : List (No n), ValidaID t →
      let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_internoDAGCanonica` (proof elided · prova elidida)

> O interning canônico avalia exatamente o DAG original com combustível para a tabela final.

```lean
theorem avaliaID_internoDAGCanonica (d : Dag n) (x : Fin n → Bool) :
    ∀ (t : List (No n)) (f : ℕ), ValidaID t → (internoDAGCanonica d t).1.length ≤ f →
      avaliaID (internoDAGCanonica d t).1 x f (internoDAGCanonica d t).2 = some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.inicialSuporteCanonico`

> Estado inicial já inteiramente canônico.

```lean
def inicialSuporteCanonico (f : CNF n) : EstadoValido n :=
  let r := internoDAGCanonica (dagFormula f) []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact (internoDAGCanonica_propriedades (dagFormula f) [] (by intro i no h; simp at h)).2.2 }
    valida := (internoDAGCanonica_propriedades (dagFormula f) [] (by intro i no h; simp at h)).1 }
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_inicialSuporteCanonico` (proof elided · prova elidida)

> A inicialização canônica lê exatamente a fórmula.

```lean
theorem leitura_inicialSuporteCanonico (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporteCanonico f).estado x = true ↔ avalia x (dagFormula f) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporteCompactadoCanonico`

> Decisor compactado com inicialização também canônica.

```lean
def decideSuporteCompactadoCanonico (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactado (List.finRange n) (inicialSuporteCanonico f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCompactadoCanonico_e_sat` (proof elided · prova elidida)

> O decisor com canonização desde a entrada é exatamente SAT.

```lean
theorem decideSuporteCompactadoCanonico_e_sat (f : CNF n) :
    decideSuporteCompactadoCanonico f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporteCompactadoCanonico_paraCNF` (proof elided · prova elidida)

> Na entrada crua, a versão inteiramente canônica é `decideSAT`.

```lean
theorem decideSuporteCompactadoCanonico_paraCNF (f : FormulaCrua) :
    decideSuporteCompactadoCanonico (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.FronteiraDoCompactadoCanonico`

> A fronteira escrita para o decisor canônico e compactado: uma TM2 polinomial que o compute.

```lean
def FronteiraDoCompactadoCanonico : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporteCompactadoCanonico (paraCNF f)))
```

**theorem** `TGLExt.ODAGDaEliminacao.fronteiraDoCompactadoCanonico_e_fronteira` (proof elided · prova elidida)

> Existir uma TM2 polinomial para o decisor canônico e compactado é exatamente `AFronteira`.

```lean
theorem fronteiraDoCompactadoCanonico_e_fronteira : FronteiraDoCompactadoCanonico ↔ AFronteira := …
```

**theorem** `TGLExt.ODAGDaEliminacao.fronteira_se_relogio_do_compactadoCanonico` (proof elided · prova elidida)

> A forma de tempo isolada para o decisor canônico e compactado: uma TM2 que o execute com relógio polinomial
> dá `AFronteira`, sem usar outro decisor.

```lean
theorem fronteira_se_relogio_do_compactadoCanonico
    (h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida
      (fun f => decideSuporteCompactadoCanonico (paraCNF f)))
    (hp : RelogioPolinomial h.time) : AFronteira := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelCanonico_raizes_length` (proof elided · prova elidida)

> O passo canônico acrescenta no máximo uma raiz pendente.

```lean
theorem passoVariavelCanonico_raizes_length (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonico s hv v).raizes.length ≤ s.raizes.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavelCanonicoCompactado_raizes_length` (proof elided · prova elidida)

> A compactação preserva o número de raízes, logo o passo compactado tem a mesma cota.

```lean
theorem passoVariavelCanonicoCompactado_raizes_length (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) :
    (passoVariavelCanonicoCompactado s hv v).raizes.length ≤ s.raizes.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.iteraSuporteCompactado_raizes_length` (proof elided · prova elidida)

> Depois de `k` variáveis, há no máximo `k` raízes além das iniciais.

```lean
theorem iteraSuporteCompactado_raizes_length (vs : List (Fin n)) (s : EstadoValido n) :
    (iteraSuporteCompactado vs s).estado.raizes.length ≤ s.estado.raizes.length + vs.length := …
```

**def** `TGLExt.ODAGDaEliminacao.CotaPolinomialDosEstadosCompactadoCanonico`

> Condição global: tabela mais raízes do decisor canônico e compactado limitadas por um polinômio da entrada
> crua, para toda fórmula e toda lista de letras (refutada em `ACotaDosEstadosCanonicosNaoExiste`).

```lean
def CotaPolinomialDosEstadosCompactadoCanonico : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (vs : List (Fin (nomesDaFita f))),
    let s := (iteraSuporteCompactado vs (inicialSuporteCanonico (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length
```

**def** `TGLExt.TM2ProcuraNo.encodeNo`

> Código finito e terminado dos nós do DAG.

```lean
def encodeNo {n : ℕ} : No n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e a b => .andMark :: (encNat a ++ encNat b)
  | .ou a b => .orMark :: (encNat a ++ encNat b)
```

**theorem** `TGLExt.TM2ProcuraNo.encNat_injective` (proof elided · prova elidida)

> O codec unário terminado é injetivo.

```lean
theorem encNat_injective {a b : ℕ} (h : encNat a = encNat b) : a = b := …
```

**theorem** `TGLExt.TM2ProcuraNo.encNat_append_injective` (proof elided · prova elidida)

> Duas sequências de dois números terminados só coincidem componente a componente.

```lean
theorem encNat_append_injective {a b c d : ℕ}
    (h : encNat a ++ encNat b = encNat c ++ encNat d) : a = c ∧ b = d := …
```

**theorem** `TGLExt.TM2ProcuraNo.encodeNo_injective` (proof elided · prova elidida)

> Nós diferentes nunca recebem o mesmo código.

```lean
theorem encodeNo_injective {n : ℕ} : Function.Injective (@encodeNo n) := …
```

**def** `TGLExt.TM2ProcuraNo.primeiroIndice`

> Procura da primeira ocorrência de um código numa lista de registros.

```lean
def primeiroIndice {Γ : Type} [DecidableEq Γ] (q : List Γ) : List (List Γ) → Option ℕ
  | [] => none
  | a :: as => if a = q then some 0 else (primeiroIndice q as).map fun i => i + 1
```

**def** `TGLExt.TM2ProcuraNo.encodeCodeRow`

> Um registro é uma sequência de símbolos presentes terminada por `none`.

```lean
def encodeCodeRow {Γ : Type} (row : List Γ) : List (Option Γ) :=
  row.map some ++ [none]
```

**def** `TGLExt.TM2ProcuraNo.encodeCodeRows`

> A tabela é a concatenação dos seus registros terminados.

```lean
def encodeCodeRows {Γ : Type} (rows : List (List Γ)) : List (Option Γ) :=
  rows.flatMap encodeCodeRow
```

**def** `TGLExt.TM2ProcuraNo.lookupInput`

> Entrada total: consulta terminada, separador externo e registros da tabela.

```lean
def lookupInput {Γ : Type} (q : List Γ) (rows : List (List Γ)) : List (Option (Option Γ)) :=
  (encodeCodeRow q).map some ++ [none] ++ (encodeCodeRows rows).map some
```

**def** `TGLExt.TM2ProcuraNo.encodeOptionNat`

> Saída da procura: ausência e presença têm códigos booleanos distintos.

```lean
def encodeOptionNat : Option ℕ → List Bool
  | none => [false]
  | some i => true :: List.replicate i false
```

**theorem** `TGLExt.TM2ProcuraNo.primeiroIndice_encodeNo` (proof elided · prova elidida)

> A procura sobre os códigos é exatamente a procura estrutural já provada no DAG.

```lean
theorem primeiroIndice_encodeNo {n : ℕ} (no : No n) (t : List (No n)) :
    primeiroIndice (encodeNo no) (t.map encodeNo) = procuraNo no t := …
```

**inductive** `TGLExt.TM2ProcuraCodigos.Simbolo`

> Símbolo externo: payload, fim de registro ou separador consulta/tabela.

```lean
inductive Simbolo (Γ : Type) where
  | dado (a : Γ) | fimRegistro | separador
  deriving DecidableEq, Fintype, Inhabited
```

**inductive** `TGLExt.TM2ProcuraCodigos.Fita`

> Pilhas da máquina.

```lean
inductive Fita where
  | entrada | consulta | reserva | cursor | candidato | saida | indice
  deriving DecidableEq, Fintype, Inhabited
```

**abbrev** `TGLExt.TM2ProcuraCodigos.Alfabeto`

> Alfabeto de cada pilha.

```lean
abbrev Alfabeto (Γ : Type) : Fita → Type
  | .entrada | .consulta | .reserva | .cursor | .candidato | .indice => Simbolo Γ
  | .saida => Bool
```

**structure** `TGLExt.TM2ProcuraCodigos.Memoria`

> Memória finita para os dois valores de uma comparação.

```lean
structure Memoria (Γ : Type) where
  esquerda : Option (Simbolo Γ)
  direita : Option (Simbolo Γ)
```

**def** `TGLExt.TM2ProcuraCodigos.memoriaEquiv`

```lean
private def memoriaEquiv {Γ : Type} :
    (Option (Simbolo Γ) × Option (Simbolo Γ)) ≃ Memoria Γ where
  toFun m := ⟨m.1, m.2⟩
  invFun m := (m.esquerda, m.direita)
  left_inv m := by cases m; rfl
  right_inv m := by cases m; rfl
```

**instance** `(instance)`

```lean
noncomputable instance {Γ : Type} [Fintype Γ] : Fintype (Memoria Γ) :=
  Fintype.ofEquiv (Option (Simbolo Γ) × Option (Simbolo Γ)) memoriaEquiv
```

**instance** `(instance)`

```lean
instance {Γ : Type} : Inhabited (Memoria Γ) := ⟨⟨none, none⟩⟩
```

**inductive** `TGLExt.TM2ProcuraCodigos.Rotulo`

> Fases da máquina de procura.

```lean
inductive Rotulo where
  | inicio | separador | novaLinha
  | copiaCursor | carregaCandidato
  | comparaCursor | comparaCandidato
  | limpaCursor | limpaCandidato | restauraConsulta | incrementa
  | limpaEntradaEncontrado | limpaReservaEncontrado
  | emiteIndice | emitePresente
  | limpaConsultaAusente | limpaIndiceAusente | respondeAusente
  | fim
  deriving DecidableEq, Fintype, Inhabited
```

**def** `TGLExt.TM2ProcuraCodigos.programa`

> Programa direto da procura.

```lean
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Rotulo → Turing.TM2.Stmt (Alfabeto Γ) Rotulo (Memoria Γ)
  | .inicio =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .inicio)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .separador
            | _ => .limpaConsultaAusente)
  | .separador =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda = some .separador then .novaLinha else .limpaConsultaAusente
  | .novaLinha =>
      .peek .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .copiaCursor else .limpaConsultaAusente
  | .copiaCursor =>
      .pop .consulta (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .cursor (fun v => v.esquerda.getD .fimRegistro) <|
            .push .reserva (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .copiaCursor)
          (.goto fun _ => .carregaCandidato)
  | .carregaCandidato =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .candidato (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .carregaCandidato)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .comparaCursor
            | _ => .limpaConsultaAusente)
  | .comparaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun _ => .comparaCandidato
  | .comparaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        match v.esquerda, v.direita with
        | none, none => .limpaEntradaEncontrado
        | some a, some b => if a = b then .comparaCursor else .limpaCursor
        | _, _ => .limpaCursor
  | .limpaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaCursor else .limpaCandidato
  | .limpaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        if v.direita.isSome then .limpaCandidato else .restauraConsulta
  | .restauraConsulta =>
      .pop .reserva (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .restauraConsulta)
          (.goto fun _ => .incrementa)
  | .incrementa => .push .indice (fun _ => .fimRegistro) <| .goto fun _ => .novaLinha
  | .limpaEntradaEncontrado =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaEntradaEncontrado else .limpaReservaEncontrado
  | .limpaReservaEncontrado =>
      .pop .reserva (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaReservaEncontrado else .emiteIndice
  | .emiteIndice =>
      .pop .indice (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .saida (fun _ => false) <| .goto fun _ => .emiteIndice)
          (.goto fun _ => .emitePresente)
  | .emitePresente => .push .saida (fun _ => true) <| .goto fun _ => .fim
  | .limpaConsultaAusente =>
      .pop .consulta (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaConsultaAusente else .limpaIndiceAusente
  | .limpaIndiceAusente =>
      .pop .indice (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaIndiceAusente else .respondeAusente
  | .respondeAusente => .push .saida (fun _ => false) <| .goto fun _ => .fim
  | .fim => .load (fun _ => ⟨none, none⟩) .halt
```

**abbrev** `TGLExt.TM2ProcuraCodigos.maquina`

> A TM2 finita associada ao programa.

```lean
noncomputable abbrev maquina (Γ : Type) [Fintype Γ] [DecidableEq Γ] : Turing.FinTM2 where
  K := Fita
  k₀ := .entrada
  k₁ := .saida
  Γ := Alfabeto Γ
  Λ := Rotulo
  main := .inicio
  σ := Memoria Γ
  initialState := ⟨none, none⟩
  m := programa Γ
```

**def** `TGLExt.TM2ProcuraCodigos.pilhas`

> Atribuição das listas às pilhas, sem esconder nenhum estado auxiliar.

```lean
noncomputable def pilhas {Γ : Type} (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) : ∀ k, List (Alfabeto Γ k)
  | .entrada => entrada
  | .consulta => consulta
  | .reserva => reserva
  | .cursor => cursor
  | .candidato => candidato
  | .saida => saida
  | .indice => indice
```

**def** `TGLExt.TM2ProcuraCodigos.cfg`

> Configuração nomeada usada nas provas de fase.

```lean
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo) (memoria : Memoria Γ)
    (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool := []) (indice : List (Simbolo Γ) := []) : (maquina Γ).Cfg :=
  ⟨some rotulo, memoria, pilhas entrada consulta reserva cursor candidato saida indice⟩
```

**theorem** `TGLExt.TM2ProcuraCodigos.update_mesma` (proof elided · prova elidida)

```lean
private theorem update_mesma {K : Type} [DecidableEq K] {A : K → Type}
    (S : ∀ k, A k) (k : K) : Function.update S k (S k) = S := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.copiaCursor_cons` (proof elided · prova elidida)

```lean
private theorem copiaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .copiaCursor memoria entrada (a :: consulta) reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := some a } entrada consulta
      (a :: reserva) (a :: cursor) candidato saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.copiaCursor_eval` (proof elided · prova elidida)

> Copiar a consulta consome a pilha original e produz duas cópias invertidas.

```lean
private theorem copiaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .copiaCursor memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := none } entrada []
      (consulta.reverse ++ reserva) (consulta.reverse ++ cursor) candidato saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.restauraConsulta_cons` (proof elided · prova elidida)

```lean
private theorem restauraConsulta_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .restauraConsulta memoria entrada consulta (a :: reserva) cursor candidato saida indice)) =
    some (cfg .restauraConsulta { memoria with esquerda := some a } entrada
      (a :: consulta) reserva cursor candidato saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.restauraConsulta_eval` (proof elided · prova elidida)

> A reserva devolve a consulta à sua orientação original, sem perdê-la.

```lean
private theorem restauraConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .restauraConsulta memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .incrementa { memoria with esquerda := none } entrada
      (reserva.reverse ++ consulta) [] cursor candidato saida indice) := …
```

**def** `TGLExt.TM2ProcuraCodigos.codigoLinha`

> Payload de um registro, antes do terminador.

```lean
def codigoLinha {Γ : Type} (linha : List Γ) : List (Simbolo Γ) := linha.map .dado
```

**theorem** `TGLExt.TM2ProcuraCodigos.carregaCandidato_cons` (proof elided · prova elidida)

```lean
private theorem carregaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .carregaCandidato memoria (.dado a :: (codigoLinha linha ++ .fimRegistro :: resto))
        consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := some (.dado a) }
      (codigoLinha linha ++ .fimRegistro :: resto) consulta reserva cursor
      (.dado a :: candidato) saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.carregaCandidato_eval` (proof elided · prova elidida)

> Carregar um registro conserva o resto da tabela e inverte apenas o registro.

```lean
private theorem carregaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[linha.length + 1]
      (some (cfg .carregaCandidato memoria (codigoLinha linha ++ .fimRegistro :: resto)
        consulta reserva cursor candidato saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some .fimRegistro } resto
      consulta reserva cursor ((codigoLinha linha).reverse ++ candidato) saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.comparaCursor_cons` (proof elided · prova elidida)

```lean
private theorem comparaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.comparaCandidato_cons_igual` (proof elided · prova elidida)

```lean
private theorem comparaCandidato_cons_igual {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (a :: ys) saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some a, direita := some a }
      entrada consulta reserva xs ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.compara_iguais_eval` (proof elided · prova elidida)

> A comparação de duas sequências idênticas alcança a fase de presença.

```lean
private theorem compara_iguais_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[2 * xs.length + 2]
      (some (cfg .comparaCursor memoria entrada consulta reserva xs xs saida indice)) =
    some (cfg .limpaEntradaEncontrado ⟨none, none⟩ entrada consulta reserva [] [] saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.comparaCursor_nil` (proof elided · prova elidida)

```lean
private theorem comparaCursor_nil {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva [] ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.comparaCandidato_nil_divergente` (proof elided · prova elidida)

```lean
private theorem comparaCandidato_nil_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs [] saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := none }
      entrada consulta reserva xs [] saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.comparaCandidato_cons_divergente` (proof elided · prova elidida)

```lean
private theorem comparaCandidato_cons_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ) (hab : a ≠ b)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := some b }
      entrada consulta reserva xs ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.compara_diferentes_eval` (proof elided · prova elidida)

> Se as sequências diferem, a comparação alcança a limpeza na primeira diferença.

```lean
private theorem compara_diferentes_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ))
    (hdif : xs ≠ ys) :
    ∃ n xr yr m,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .comparaCursor memoria entrada consulta reserva xs ys saida indice)) =
      some (cfg .limpaCursor m entrada consulta reserva xr yr saida indice) ∧
      n ≤ 2 * Nat.min xs.length ys.length + 2 ∧
      xr.length ≤ xs.length ∧ yr.length ≤ ys.length := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaCursor_cons` (proof elided · prova elidida)

```lean
private theorem limpaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaCursor_eval` (proof elided · prova elidida)

```lean
private theorem limpaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[xs.length + 1]
      (some (cfg .limpaCursor memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .limpaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaCandidato_cons` (proof elided · prova elidida)

```lean
private theorem limpaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCandidato { memoria with direita := some b } entrada consulta
