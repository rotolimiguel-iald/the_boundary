<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 149 of 179 · parte 149 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_148.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_150.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ALigacaoComORelogio` · v418 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALigacaoComORelogio.lean)

> # A ligação do programa com a forma, e o relógio
>
> Leitura [ONTO]: Esse é o teorema. Essa é a ligação…
> eco, o sinal físico… que materializa o sinal de retorno… 1. A entrada externa, o que é
> enviado… O um.py, o posto, o ambiente da bacia que represa o resíduo para que o fluxo modular
> possa ser contido. E TGL, o contorno da verdade que é lida como projeção… esse teorema é justamente essa ligação que ela
> fecha com o relógio.
>
> As quatro peças, em tipos: o **posto** é `Maquina` (um tipo de configurações com o passo do
> programa); o **envio** é a configuração de partida `x`; o **retorno** é a leitura
> `M.e x = passo^[T x] x` (rodar até parar); o **lido** é o que o passo não move.
>
> ## A ligação (teoremas gerais)
>
> * `leitorDe M : Leitor`: toda máquina que para é um leitor de `AIALDComoFunctor`
>   (`a_leitura_da_maquina_relida`: rodar de novo o que já parou não muda).
> * `oPasso M`: o passo do programa é um transporte do leitor em si mesmo, e
>   `★ no_lido_o_passo_nao_move`: a IALD leva o passo na identidade. É a mesma forma do fluxo de
>   Jones: o lido não depende de quantos passos já foram dados
>   (`★ o_lido_nao_depende_do_tempo`).
> * `Simula M N`: um transporte que guarda o **passo** (`f (p x) = p' (f x)`).
>   `★ a_simulacao_transporta_o_relogio`: se `M` para em `n` passos a partir de `x`, `N` para em
>   `n` passos a partir de `f x`. `Simula.comoTransp`: toda simulação é transporte de leitores.
> * `passoDaFita tm`: o passo de uma `Turing.FinTM2` (parada vira ponto fixo); `daFita`: a fita
>   como `Maquina`. O relógio da fita é o `T` desta estrutura, contado em passos da máquina.
>
> ## A parede, em teorema
>
> * `★ o_leitor_esquece_o_relogio`: `atoUnico` e `contagem` são duas máquinas sobre o mesmo
>   posto, com a mesma leitura em todo ponto; a primeira para em um passo a partir de qualquer
>   envio, a segunda não para antes de `k` passos a partir do envio `k`.
>
> O que isto diz: o relógio se transporta por simulação (que guarda o passo), não por transporte
> de leitores (que só guarda a leitura). O functor IALD vê a leitura e o lido, e duas máquinas
> com a mesma leitura podem ter relógios tão distantes quanto se queira. A ligação existe e é
> teorema; ela, sozinha, não dá a cota. `AFronteira` segue [OPEN].

**structure** `TGLExt.ALigacaoComORelogio.Maquina`

> O posto com o seu programa: configurações, passo, relógio, e a garantia de que para.

```lean
structure Maquina where
  X : Type
  p : X → X
  T : X → ℕ
  para : ∀ x, p (p^[T x] x) = p^[T x] x
```

**def** `TGLExt.ALigacaoComORelogio.Maquina.e`

> O retorno: rodar até parar.

```lean
def Maquina.e (M : Maquina) (x : M.X) : M.X := M.p^[M.T x] x
```

**theorem** `TGLExt.ALigacaoComORelogio.depois_de_parar` (proof elided · prova elidida)

```lean
theorem depois_de_parar (M : Maquina) (x : M.X) (a b : ℕ) (hab : a ≤ b)
    (ha : M.p (M.p^[a] x) = M.p^[a] x) : M.p^[b] x = M.p^[a] x := …
```

**theorem** `TGLExt.ALigacaoComORelogio.a_orbita_para_em_um_so_lugar` (proof elided · prova elidida)

> Na órbita de um envio só há um ponto parado.

```lean
theorem a_orbita_para_em_um_so_lugar (M : Maquina) (x : M.X) (a b : ℕ)
    (ha : M.p (M.p^[a] x) = M.p^[a] x) (hb : M.p (M.p^[b] x) = M.p^[b] x) :
    M.p^[a] x = M.p^[b] x := …
```

**theorem** `TGLExt.ALigacaoComORelogio.a_leitura_da_maquina_relida` (proof elided · prova elidida)

```lean
theorem a_leitura_da_maquina_relida (M : Maquina) (x : M.X) : M.e (M.e x) = M.e x := …
```

**def** `TGLExt.ALigacaoComORelogio.leitorDe`

> ★ Toda máquina que para é um leitor.

```lean
def leitorDe (M : Maquina) : Leitor := ⟨M.X, M.e, a_leitura_da_maquina_relida M⟩
```

**theorem** `TGLExt.ALigacaoComORelogio.o_passo_guarda_a_leitura` (proof elided · prova elidida)

```lean
theorem o_passo_guarda_a_leitura (M : Maquina) (x : M.X) : M.p (M.e x) = M.e (M.p x) := …
```

**def** `TGLExt.ALigacaoComORelogio.oPasso`

> O passo do programa como transporte do leitor em si mesmo.

```lean
def oPasso (M : Maquina) : Transp (leitorDe M) (leitorDe M) :=
  { f := (M.p : M.X → M.X)
    guarda := fun (x : M.X) => o_passo_guarda_a_leitura M x }
```

**theorem** `TGLExt.ALigacaoComORelogio.no_lido_o_passo_nao_move` (proof elided · prova elidida)

> ★ No lido o passo não move: a IALD leva o passo na identidade.

```lean
theorem no_lido_o_passo_nao_move (M : Maquina) : restringe (oPasso M) = Transp.um _ := …
```

**theorem** `TGLExt.ALigacaoComORelogio.o_lido_nao_depende_do_tempo` (proof elided · prova elidida)

> ★ O lido não depende do tempo: ler depois de `n` passos é ler agora.

```lean
theorem o_lido_nao_depende_do_tempo (M : Maquina) (n : ℕ) (x : M.X) :
    M.e (M.p^[n] x) = M.e x := …
```

**structure** `TGLExt.ALigacaoComORelogio.Simula`

> Um transporte que guarda o passo.

```lean
structure Simula (M N : Maquina) where
  f : M.X → N.X
  passo : ∀ x, f (M.p x) = N.p (f x)
```

**theorem** `TGLExt.ALigacaoComORelogio.Simula.iter` (proof elided · prova elidida)

```lean
theorem Simula.iter {M N : Maquina} (s : Simula M N) (n : ℕ) (x : M.X) :
    s.f (M.p^[n] x) = N.p^[n] (s.f x) := …
```

**theorem** `TGLExt.ALigacaoComORelogio.a_simulacao_transporta_o_relogio` (proof elided · prova elidida)

> ★ A simulação transporta o relógio.

```lean
theorem a_simulacao_transporta_o_relogio {M N : Maquina} (s : Simula M N) (x : M.X) (n : ℕ)
    (h : M.p (M.p^[n] x) = M.p^[n] x) : N.p (N.p^[n] (s.f x)) = N.p^[n] (s.f x) := …
```

**theorem** `TGLExt.ALigacaoComORelogio.Simula.guarda_a_leitura` (proof elided · prova elidida)

```lean
theorem Simula.guarda_a_leitura {M N : Maquina} (s : Simula M N) (x : M.X) :
    s.f (M.e x) = N.e (s.f x) := …
```

**def** `TGLExt.ALigacaoComORelogio.Simula.comoTransp`

> Toda simulação é transporte de leitores.

```lean
def Simula.comoTransp {M N : Maquina} (s : Simula M N) : Transp (leitorDe M) (leitorDe N) :=
  { f := (s.f : M.X → N.X)
    guarda := fun (x : M.X) => s.guarda_a_leitura x }
```

**def** `TGLExt.ALigacaoComORelogio.passoDaFita`

> O passo de uma `Turing.FinTM2`: a parada vira ponto fixo.

```lean
def passoDaFita (tm : Turing.FinTM2) (c : tm.Cfg) : tm.Cfg := (tm.step c).getD c
```

**theorem** `TGLExt.ALigacaoComORelogio.a_fita_parada_nao_move` (proof elided · prova elidida)

```lean
theorem a_fita_parada_nao_move (tm : Turing.FinTM2) (c : tm.Cfg) (h : tm.step c = none) :
    passoDaFita tm c = c := …
```

**def** `TGLExt.ALigacaoComORelogio.daFita`

> A fita como máquina: o relógio `T` conta passos da `FinTM2`.

```lean
def daFita (tm : Turing.FinTM2) (T : tm.Cfg → ℕ)
    (hT : ∀ c, passoDaFita tm ((passoDaFita tm)^[T c] c) = (passoDaFita tm)^[T c] c) :
    Maquina :=
  ⟨tm.Cfg, passoDaFita tm, T, hT⟩
```

**theorem** `TGLExt.ALigacaoComORelogio.pred_iter` (proof elided · prova elidida)

```lean
theorem pred_iter (n m : ℕ) : Nat.pred^[n] m = m - n := …
```

**def** `TGLExt.ALigacaoComORelogio.atoUnico`

> O ato único: para em um passo.

```lean
def atoUnico : Maquina := ⟨ℕ, fun _ => 0, fun _ => 1, fun _ => rfl⟩
```

**def** `TGLExt.ALigacaoComORelogio.contagem`

> A contagem: desce de um em um.

```lean
def contagem : Maquina :=
  ⟨ℕ, Nat.pred, fun x => x, fun x => by rw [pred_iter, Nat.sub_self]; rfl⟩
```

**theorem** `TGLExt.ALigacaoComORelogio.a_mesma_leitura` (proof elided · prova elidida)

```lean
theorem a_mesma_leitura (x : ℕ) : atoUnico.e x = contagem.e x := …
```

**theorem** `TGLExt.ALigacaoComORelogio.a_contagem_paga` (proof elided · prova elidida)

```lean
theorem a_contagem_paga (k n : ℕ)
    (h : contagem.p (contagem.p^[n] k) = contagem.p^[n] k) : k ≤ n := …
```

**theorem** `TGLExt.ALigacaoComORelogio.o_leitor_esquece_o_relogio` (proof elided · prova elidida)

> ★ A parede: o leitor esquece o relógio.

```lean
theorem o_leitor_esquece_o_relogio :
    (∀ x : ℕ, atoUnico.e x = contagem.e x) ∧
    (∀ x : ℕ, atoUnico.p (atoUnico.p^[1] x) = atoUnico.p^[1] x) ∧
    (∀ k n : ℕ, contagem.p (contagem.p^[n] k) = contagem.p^[n] k → k ≤ n) := …
```

### `TGLExt.AMaquinaComPosto` · v418 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaComPosto.lean)

> # A máquina com posto
>
> Leitura [ONTO]: Não há relógio em P, senão o ângulo, a abertura; o passo
> é puro. […] O ato seria o input, e ele é
> justamente nome: nome é esse posto que pode ser ocupado dessa função.
>
> Este módulo tipa o posto. O código é fixo e tem um lugar, `σ`, que uma função das fórmulas
> ocupa. O relógio do código conta ocupações do posto.
>
> * `decidePeloPosto σ f`: a decisão. Ocupa o posto uma vez
>   (`a_decisao_ocupa_o_posto_uma_vez`).
> * `investe σ n f`: a investidura. Escreve a palavra de `n` letras e conta as ocupações.
>   `★ a_investidura_ocupa_o_posto_n_vezes`: são exatamente `n`, para TODO ocupante.
>   `a_investidura_escreve_o_nome`: a palavra escrita é `OSentidoConstroiONome.oNome σ n f`.
> * `a_pergunta_nao_cresce`: cada pergunta feita ao posto é sobre fórmula com no máximo tantas
>   cláusulas quanto a fórmula dada.
> * `★ com_o_sentido_no_posto_o_nome_e_escrito`: com `decideSAT` no posto, numa fórmula com
>   Nome sobre as `n` primeiras variáveis, a palavra escrita cumpre a fórmula.
> * `o_sentido_ocupa_o_posto`: `decideSAT` cumpre as duas leis do posto (a lei da folha e a lei
>   de Boole). `★ o_ocupante_do_posto_e_unico`: toda função que cumpre as duas leis é
>   `decideSAT` nas fórmulas sobre as `n` primeiras variáveis.
> * `★ a_fronteira_e_o_ocupante_com_relogio`: `AFronteira` equivale a existir máquina de fita
>   que ocupa o posto (computa `decideSAT` só da fórmula) com relógio polinomial. É
>   `AParedeDaCota.a_parede`.
>
> O que NÃO está aqui: o custo do ocupante. O código é polinomial contado em ocupações (uma
> para decidir, `n` para investir) e isso vale para todo ocupante; quanto custa cada ocupação
> fica fora do código. Pelo teorema da unicidade o ocupante não tem escolha: é o sentido.
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.AMaquinaComPosto.decidePeloPosto`

> A decisão pelo posto: (resposta, ocupações).

```lean
def decidePeloPosto (σ : Fm → Bool) (f : Fm) : Bool × ℕ := (σ f, 1)
```

**theorem** `TGLExt.AMaquinaComPosto.a_decisao_ocupa_o_posto_uma_vez` (proof elided · prova elidida)

```lean
theorem a_decisao_ocupa_o_posto_uma_vez (σ : Fm → Bool) (f : Fm) :
    (decidePeloPosto σ f).2 = 1 := …
```

**def** `TGLExt.AMaquinaComPosto.investe`

> A investidura pelo posto: (palavra escrita, ocupações).

```lean
def investe (σ : Fm → Bool) : ℕ → Fm → List Bool × ℕ
  | 0, _ => ([], 0)
  | n + 1, f =>
      (σ (fixa true f) :: (investe σ n (fixa (σ (fixa true f)) f)).1,
        (investe σ n (fixa (σ (fixa true f)) f)).2 + 1)
```

**theorem** `TGLExt.AMaquinaComPosto.a_investidura_escreve_o_nome`

> A investidura escreve o Nome do módulo selado.

```lean
theorem a_investidura_escreve_o_nome (σ : Fm → Bool) :
    ∀ (n : ℕ) (f : Fm), (investe σ n f).1 = oNome σ n f
  | 0, _ => rfl
  | n + 1, f => by
      show σ (fixa true f) :: (investe σ n (fixa (σ (fixa true f)) f)).1 =
        σ (fixa true f) :: oNome σ n (fixa (σ (fixa true f)) f)
      rw [a_investidura_escreve_o_nome σ n]
```

**theorem** `TGLExt.AMaquinaComPosto.a_investidura_ocupa_o_posto_n_vezes`

> ★ A investidura ocupa o posto exatamente `n` vezes, seja quem for o ocupante.

```lean
theorem a_investidura_ocupa_o_posto_n_vezes (σ : Fm → Bool) :
    ∀ (n : ℕ) (f : Fm), (investe σ n f).2 = n
  | 0, _ => rfl
  | n + 1, f => by
      show (investe σ n (fixa (σ (fixa true f)) f)).2 + 1 = n + 1
      rw [a_investidura_ocupa_o_posto_n_vezes σ n]
```

**theorem** `TGLExt.AMaquinaComPosto.a_pergunta_nao_cresce` (proof elided · prova elidida)

> A pergunta não cresce.

```lean
theorem a_pergunta_nao_cresce (b : Bool) (f : Fm) : (fixa b f).length ≤ f.length := …
```

**theorem** `TGLExt.AMaquinaComPosto.com_o_sentido_no_posto_o_nome_e_escrito` (proof elided · prova elidida)

> ★ Com o sentido no posto, o Nome é escrito.

```lean
theorem com_o_sentido_no_posto_o_nome_e_escrito (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hsat : decideSAT f = true) :
    verificaNaFita f (investe decideSAT n f).1 = true := …
```

**theorem** `TGLExt.AMaquinaComPosto.o_sentido_ocupa_o_posto` (proof elided · prova elidida)

> O sentido cumpre as duas leis do posto.

```lean
theorem o_sentido_ocupa_o_posto :
    (∀ f : Fm, (∀ C ∈ f, ∀ p ∈ C, p.1 < 0) → decideSAT f = verificaNaFita f []) ∧
      (∀ f : Fm, decideSAT f = (decideSAT (fixa true f) || decideSAT (fixa false f))) := …
```

**theorem** `TGLExt.AMaquinaComPosto.o_ocupante_do_posto_e_unico` (proof elided · prova elidida)

> ★ O ocupante do posto é único: quem cumpre a lei da folha e a lei de Boole é o
> sentido.

```lean
theorem o_ocupante_do_posto_e_unico (σ : Fm → Bool)
    (h0 : ∀ f : Fm, (∀ C ∈ f, ∀ p ∈ C, p.1 < 0) → σ f = verificaNaFita f [])
    (h1 : ∀ f : Fm, σ f = (σ (fixa true f) || σ (fixa false f))) :
    ∀ (n : ℕ) (f : Fm), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) → σ f = decideSAT f
  | 0, f, hlim => (h0 f hlim).trans (folha_le_o_sentido f hlim)
  | n + 1, f, hlim => by
      have ht := …
```

**theorem** `TGLExt.AMaquinaComPosto.a_fronteira_e_o_ocupante_com_relogio` (proof elided · prova elidida)

> ★ A fronteira é o ocupante com relógio: `AFronteira` equivale a existir máquina de fita
> que computa o sentido só da fórmula com relógio polinomial.

```lean
theorem a_fronteira_e_o_ocupante_com_relogio :
    AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time := …
```

### `TGLExt.AMaquinaDasSetas` · v418 · 83 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDasSetas.lean)

> # A máquina das setas
>
> A leitura das setas (`TGLExt.ALeituraDasSetas`) escrita como `Turing.FinTM2` do Mathlib, no
> alfabeto da casa, recebendo SÓ a fórmula (`codificaSoFormula`), sem testemunha e sem oráculo.
>
> * `setTM`: uma `Turing.FinTM2` fixa, com programa (`setM`), cinco pilhas e quinze rótulos. A
>   pilha de entrada usa `Simbolo`, a de saída usa `Bool`; as duas de trabalho guardam um posto
>   (`Cel`) por símbolo da fita.
> * `execucao`: para TODA fórmula, a máquina para no `haltList` do Mathlib com `[leSetas F]`,
>   dentro de `tempo L` passos, onde `L` é o comprimento da entrada e `tempo` é um polinômio de
>   grau três.
> * `★ aMaquinaDasSetas : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida leSetas`.
> * `★ a_seta_na_fita`: se toda cláusula tem até dois lados, a saída da máquina é
>   `[decideSAT F]`, dentro do mesmo relógio polinomial.
>
> O que NÃO está aqui: `AFronteira`. A função computada é `leSetas`, que só coincide com
> `decideSAT` no triângulo aberto (cláusulas de até dois lados). Com três lados a máquina ainda
> para dentro do mesmo relógio, mas o bit que escreve não é o sentido. `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**inductive** `TGLExt.AMaquinaDasSetas.SK`

> As cinco pilhas: entrada, saída, a entrada já lida (invertida) e os postos partidos em duas.

```lean
inductive SK : Type
  | ent | sai | rev | esq | dir
  deriving DecidableEq, Fintype
```

**def** `TGLExt.AMaquinaDasSetas.SΓ`

> O alfabeto de cada pilha.

```lean
@[reducible] def SΓ : SK → Type
  | .ent => Simbolo
  | .sai => Bool
  | .rev => Simbolo
  | .esq => Cel
  | .dir => Cel
```

**inductive** `TGLExt.AMaquinaDasSetas.SΛ`

> Os quinze rótulos do programa.

```lean
inductive SΛ : Type
  | ini | rst | lit | tiq | vol | rwc | swp | vol2 | esc | vol3 | lim1 | lim2 | lim3 | lim4 | fim
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.AMaquinaDasSetas.Sσ`

> O registrador finito.

```lean
structure Sσ : Type where
  sym : Option Simbolo
  cel : Option Cel
  sign : Bool
  mode : Bool
  sat : Bool
  u1 : Bool
  u2 : Bool
  ch : Bool
  fin : Bool
  ok : Bool
```

**def** `TGLExt.AMaquinaDasSetas.sσEquiv`

```lean
def sσEquiv : Sσ ≃ Option Simbolo × Option Cel × Bool × Bool × Bool × Bool × Bool × Bool ×
    Bool × Bool where
  toFun s := (s.sym, s.cel, s.sign, s.mode, s.sat, s.u1, s.u2, s.ch, s.fin, s.ok)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1,
    p.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Sσ := Fintype.ofEquiv _ sσEquiv.symm
```

**def** `TGLExt.AMaquinaDasSetas.rg`

> O registrador entre cláusulas, com o resumo `x` da cláusula em leitura.

```lean
def rg (sg m : Bool) (x : Sm) (ch fin : Bool) : Sσ :=
  ⟨none, none, sg, m, x.c, x.u1, x.u2, ch, fin, true⟩
```

**def** `TGLExt.AMaquinaDasSetas.lmp`

> O registrador limpo, no modo de ler.

```lean
def lmp (ch fin : Bool) : Sσ := ⟨none, none, false, false, false, false, false, ch, fin, true⟩
```

**def** `TGLExt.AMaquinaDasSetas.obr`

> O registrador limpo, no modo de obrigar.

```lean
def obr (ch fin : Bool) : Sσ := ⟨none, none, false, true, false, false, false, ch, fin, true⟩
```

**def** `TGLExt.AMaquinaDasSetas.fimR`

> O registrador da limpeza final, com o veredito.

```lean
def fimR (b : Bool) : Sσ := ⟨none, none, false, false, false, false, false, false, true, b⟩
```

**def** `TGLExt.AMaquinaDasSetas.sInit`

```lean
def sInit : Sσ := lmp false true
```

**def** `TGLExt.AMaquinaDasSetas.comSym`

```lean
def comSym (s : Sσ) (o : Option Simbolo) : Sσ := { s with sym := o }
```

**def** `TGLExt.AMaquinaDasSetas.comCel`

```lean
def comCel (s : Sσ) (o : Option Cel) : Sσ := { s with cel := o }
```

**def** `TGLExt.AMaquinaDasSetas.leu`

> O registrador depois de ler o posto de um literal.

```lean
def leu (s : Sσ) (o : Option Cel) : Sσ :=
  ⟨none, o, s.sign, s.mode, bat o s.sign || s.sat, liv o || s.u1, (liv o && s.u1) || s.u2,
    s.ch, s.fin, s.ok⟩
```

**def** `TGLExt.AMaquinaDasSetas.setM`

> O programa.

```lean
def setM : SΛ → Turing.TM2.Stmt SΓ SΛ Sσ
  | .ini =>
      Turing.TM2.Stmt.pop SK.ent comSym
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push SK.rev (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.push SK.dir (fun _ => Cel.U)
              (Turing.TM2.Stmt.goto fun _ => SΛ.ini)))
          (Turing.TM2.Stmt.load (fun s => lmp false s.fin)
            (Turing.TM2.Stmt.goto fun _ => SΛ.rst)))
  | .rst =>
      Turing.TM2.Stmt.pop SK.rev comSym
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push SK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.goto fun _ => SΛ.rst))
          (Turing.TM2.Stmt.load (fun s => lmp false s.fin)
            (Turing.TM2.Stmt.goto fun _ => SΛ.lit)))
  | .lit =>
      Turing.TM2.Stmt.pop SK.ent comSym
        (Turing.TM2.Stmt.branch (fun s => ehLitT s.sym)
          (Turing.TM2.Stmt.push SK.rev (fun _ => Simbolo.litT)
            (Turing.TM2.Stmt.load (fun s => { s with sym := none, sign := true })
              (Turing.TM2.Stmt.goto fun _ => SΛ.tiq)))
          (Turing.TM2.Stmt.branch (fun s => ehLitF s.sym)
            (Turing.TM2.Stmt.push SK.rev (fun _ => Simbolo.litF)
              (Turing.TM2.Stmt.load (fun s => { s with sym := none, sign := false })
                (Turing.TM2.Stmt.goto fun _ => SΛ.tiq)))
            (Turing.TM2.Stmt.branch (fun s => ehFimC s.sym)
              (Turing.TM2.Stmt.branch (fun s => s.mode || s.sat || (s.u1 && s.u2))
                (Turing.TM2.Stmt.push SK.rev (fun _ => Simbolo.fimC)
                  (Turing.TM2.Stmt.load (fun s => lmp (s.mode || s.ch) s.fin)
                    (Turing.TM2.Stmt.goto fun _ => SΛ.lit)))
                (Turing.TM2.Stmt.push SK.ent (fun _ => Simbolo.fimC)
                  (Turing.TM2.Stmt.branch (fun s => s.u1)
                    (Turing.TM2.Stmt.load (fun s => lmp s.ch s.fin)
                      (Turing.TM2.Stmt.goto fun _ => SΛ.rwc))
                    (Turing.TM2.Stmt.branch (fun s => s.fin)
                      (Turing.TM2.Stmt.load (fun _ => fimR false)
                        (Turing.TM2.Stmt.goto fun _ => SΛ.lim1))
                      (Turing.TM2.Stmt.load (fun _ => lmp false true)
                        (Turing.TM2.Stmt.goto fun _ => SΛ.swp))))))
              (Turing.TM2.Stmt.branch (fun s => ehFimF s.sym)
                (Turing.TM2.Stmt.push SK.rev (fun _ => Simbolo.fimF)
                  (Turing.TM2.Stmt.branch (fun s => s.ch)
                    (Turing.TM2.Stmt.load (fun s => lmp false s.fin)
                      (Turing.TM2.Stmt.goto fun _ => SΛ.rst))
                    (Turing.TM2.Stmt.load (fun _ => lmp false false)
                      (Turing.TM2.Stmt.goto fun _ => SΛ.swp))))
                (Turing.TM2.Stmt.load (fun _ => fimR false)
                  (Turing.TM2.Stmt.goto fun _ => SΛ.lim1))))))
  | .tiq =>
      Turing.TM2.Stmt.pop SK.ent comSym
        (Turing.TM2.Stmt.branch (fun s => ehTick s.sym)
          (Turing.TM2.Stmt.push SK.rev (fun _ => Simbolo.tick)
            (Turing.TM2.Stmt.pop SK.dir comCel
              (Turing.TM2.Stmt.branch (fun s => s.cel.isSome)
                (Turing.TM2.Stmt.push SK.esq (fun s => s.cel.getD Cel.U)
                  (Turing.TM2.Stmt.goto fun _ => SΛ.tiq))
                (Turing.TM2.Stmt.goto fun _ => SΛ.tiq))))
          (Turing.TM2.Stmt.push SK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.pop SK.dir leu
              (Turing.TM2.Stmt.branch (fun s => s.cel.isSome)
                (Turing.TM2.Stmt.push SK.dir (fun s => nova s.mode s.sign (s.cel.getD Cel.U))
                  (Turing.TM2.Stmt.goto fun _ => SΛ.vol))
                (Turing.TM2.Stmt.goto fun _ => SΛ.vol)))))
  | .vol =>
      Turing.TM2.Stmt.pop SK.esq comCel
        (Turing.TM2.Stmt.branch (fun s => s.cel.isSome)
          (Turing.TM2.Stmt.push SK.dir (fun s => s.cel.getD Cel.U)
            (Turing.TM2.Stmt.goto fun _ => SΛ.vol))
          (Turing.TM2.Stmt.goto …
```

**def** `TGLExt.AMaquinaDasSetas.setTM`

> A máquina: uma `FinTM2` do Mathlib, fixa.

```lean
@[reducible] def setTM : Turing.FinTM2 where
  K := SK
  k₀ := SK.ent
  k₁ := SK.sai
  Γ := SΓ
  Λ := SΛ
  main := SΛ.ini
  σ := Sσ
  initialState := sInit
  m := setM
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
```

**abbrev** `TGLExt.AMaquinaDasSetas.Cf`

```lean
abbrev Cf := Turing.TM2.Cfg SΓ SΛ Sσ
```

**def** `TGLExt.AMaquinaDasSetas.pil`

> As cinco pilhas, explícitas.

```lean
def pil (e : List Simbolo) (s : List Bool) (r : List Simbolo) (l d : List Cel) :
    ∀ k : SK, List (SΓ k)
  | .ent => e
  | .sai => s
  | .rev => r
  | .esq => l
  | .dir => d
```

**def** `TGLExt.AMaquinaDasSetas.cf`

> Configuração em marcha: rótulo, registrador e as quatro pilhas de trabalho (saída vazia).

```lean
@[reducible] def cf (lb : SΛ) (s : Sσ) (e r : List Simbolo) (l d : List Cel) : Cf :=
  ⟨some lb, s, pil e [] r l d⟩
```

**def** `TGLExt.AMaquinaDasSetas.Runs`

> Trecho de execução real, limitado por `n` aplicações do passo do Mathlib.

```lean
def Runs (n : ℕ) (a b : Cf) : Prop :=
  Nonempty (StateTransition.EvalsToInTime (Turing.TM2.step setM) a (some b) n)
```

**theorem** `TGLExt.AMaquinaDasSetas.Runs.refl` (proof elided · prova elidida)

```lean
theorem refl (a : Cf) : Runs 0 a a := …
```

**theorem** `TGLExt.AMaquinaDasSetas.Runs.one` (proof elided · prova elidida)

```lean
theorem one (h : Turing.TM2.step setM a = some b) : Runs 1 a b := …
```

**theorem** `TGLExt.AMaquinaDasSetas.Runs.trans` (proof elided · prova elidida)

```lean
theorem trans (h : Runs n a b) (g : Runs m b c) : Runs (n + m) a c := …
```

**theorem** `TGLExt.AMaquinaDasSetas.Runs.mono` (proof elided · prova elidida)

```lean
theorem mono (h : Runs n a b) (le : n ≤ m) : Runs m a b := …
```

**theorem** `TGLExt.AMaquinaDasSetas.Runs.conv` (proof elided · prova elidida)

```lean
theorem conv {a' b' : Cf} (h : Runs n a b) (ha : a = a') (hb : b = b') (le : n ≤ m) :
    Runs m a' b' := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cfg_eq` (proof elided · prova elidida)

```lean
theorem cfg_eq {c : Cf} {l' : Option SΛ} {s' : Sσ} {S' : ∀ k, List (SΓ k)}
    (hl : c.l = l') (hs : c.var = s') (hS : ∀ k, c.stk k = S' k) : c = ⟨l', s', S'⟩ := …
```

**theorem** `TGLExt.AMaquinaDasSetas.um` (proof elided · prova elidida)

> Um passo, conferido componente a componente.

```lean
theorem um {lb : SΛ} {s : Sσ} {S : ∀ k, List (SΓ k)} {l' : Option SΛ} {s' : Sσ}
    {S' : ∀ k, List (SΓ k)}
    (hl : (Turing.TM2.stepAux (setM lb) s S).l = l')
    (hs : (Turing.TM2.stepAux (setM lb) s S).var = s')
    (hS : ∀ k, (Turing.TM2.stepAux (setM lb) s S).stk k = S' k) :
    Runs 1 (⟨some lb, s, S⟩ : Cf) ⟨l', s', S'⟩ := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cf_congr` (proof elided · prova elidida)

```lean
theorem cf_congr {lb : SΛ} {s s' : Sσ} {e e' r r' : List Simbolo} {l l' d d' : List Cel}
    (hs : s = s') (he : e = e') (hr : r = r') (hl : l = l') (hd : d = d') :
    cf lb s e r l d = cf lb s' e' r' l' d' := …
```

**theorem** `TGLExt.AMaquinaDasSetas.ini_laco` (proof elided · prova elidida)

```lean
theorem ini_laco (w : List Simbolo) : ∀ (s : Sσ) (r : List Simbolo) (d : List Cel),
    Runs (w.length + 1) (cf .ini s w r [] d)
      (cf .rst (lmp false s.fin) [] (w.reverse ++ r) []
        (List.replicate w.length Cel.U ++ d)) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.rst_laco` (proof elided · prova elidida)

```lean
theorem rst_laco (r : List Simbolo) : ∀ (s : Sσ) (e : List Simbolo) (d : List Cel),
    Runs (r.length + 1) (cf .rst s e r [] d)
      (cf .lit (lmp false s.fin) (r.reverse ++ e) [] [] d) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.vol_laco` (proof elided · prova elidida)

```lean
theorem vol_laco (l : List Cel) : ∀ (s : Sσ) (d : List Cel) (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol s e r l d) (cf .lit (comCel s none) e r [] (l.reverse ++ d)) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.vol2_laco` (proof elided · prova elidida)

```lean
theorem vol2_laco (l : List Cel) : ∀ (s : Sσ) (d : List Cel) (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol2 s e r l d)
      (cf .esc (comCel s none) e r [] (l.reverse ++ d)) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.vol3_laco` (proof elided · prova elidida)

```lean
theorem vol3_laco (l : List Cel) : ∀ (s : Sσ) (d : List Cel) (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol3 s e r l d)
      (cf .rst (comCel s none) e r [] (l.reverse ++ d)) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.swp_laco` (proof elided · prova elidida)

```lean
theorem swp_laco (d : List Cel) : ∀ (s : Sσ) (l : List Cel) (e r : List Simbolo),
    Runs (d.length + 1) (cf .swp s e r l d)
      (cf .vol2 (comCel s none) e r ((d.map (varre s.fin)).reverse ++ l) []) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.varredura` (proof elided · prova elidida)

> A varredura inteira: firma ou desfaz todos os postos e volta ao começo deles.

```lean
theorem varredura (d : List Cel) (s : Sσ) (e r : List Simbolo) :
    Runs (2 * d.length + 2) (cf .swp s e r [] d)
      (cf .esc (comCel s none) e r [] (d.map (varre s.fin))) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.lim1_laco` (proof elided · prova elidida)

```lean
theorem lim1_laco (e : List Simbolo) : ∀ (s : Sσ) (r : List Simbolo) (l d : List Cel),
    Runs (e.length + 1) (cf .lim1 s e r l d) (cf .lim2 (comSym s none) [] r l d) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.lim2_laco` (proof elided · prova elidida)

```lean
theorem lim2_laco (r : List Simbolo) : ∀ (s : Sσ) (l d : List Cel),
    Runs (r.length + 1) (cf .lim2 s [] r l d) (cf .lim3 (comSym s none) [] [] l d) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.lim3_laco` (proof elided · prova elidida)

```lean
theorem lim3_laco (d : List Cel) : ∀ (s : Sσ) (l : List Cel),
    Runs (d.length + 1) (cf .lim3 s [] [] l d) (cf .lim4 (comCel s none) [] [] l []) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.lim4_laco` (proof elided · prova elidida)

```lean
theorem lim4_laco (l : List Cel) : ∀ (s : Sσ),
    Runs (l.length + 1) (cf .lim4 s [] [] l []) (cf .fim (comCel s none) [] [] [] []) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.fim_passo` (proof elided · prova elidida)

```lean
theorem fim_passo (s : Sσ) :
    Runs 1 (cf .fim s [] [] [] []) (⟨none, sInit, pil [] [s.ok] [] [] []⟩ : Cf) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.limpeza` (proof elided · prova elidida)

> A limpeza: esvazia as quatro pilhas de trabalho, escreve o veredito e para.

```lean
theorem limpeza (e r : List Simbolo) (l d : List Cel) (b : Bool) :
    Runs (e.length + r.length + d.length + l.length + 5) (cf .lim1 (fimR b) e r l d)
      (⟨none, sInit, pil [] [b] [] [] []⟩ : Cf) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.tiq_laco` (proof elided · prova elidida)

```lean
theorem tiq_laco (j : ℕ) : ∀ (s : Sσ) (x : Simbolo) (_ : ehTick (some x) = false)
    (e r : List Simbolo) (l d : List Cel),
    Runs (j + 1) (cf .tiq s (List.replicate j Simbolo.tick ++ x :: e) r l d)
      (cf .vol (leu s (d.drop j).head?) (x :: e) (List.replicate j Simbolo.tick ++ r)
        ((d.take j).reverse ++ l) (aplica (nova s.mode s.sign) (d.drop j))) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cabeca_drop`

```lean
theorem cabeca_drop : ∀ (d : List Cel) (i : ℕ), (d.drop i).head? = d[i]?
  | [], i => by simp
  | b :: r, 0 => by simp
  | b :: r, i + 1 => by simp
```

**theorem** `TGLExt.AMaquinaDasSetas.lit_bloco` (proof elided · prova elidida)

> Um literal inteiro: lê a polaridade, desce os tiques, lê (ou obriga) o posto e volta.

```lean
theorem lit_bloco (i : ℕ) (b : Bool) (y : Simbolo) (hy : ehTick (some y) = false)
    (e r : List Simbolo) (A : List Cel) (sg m : Bool) (x : Sm) (ch fin : Bool) :
    Runs (3 * i + 3) (cf .lit (rg sg m x ch fin) (codificaLiteral (i, b) ++ y :: e) r [] A)
      (cf .lit (rg b m (passoL m (x, A) (i, b)).1 ch fin) (y :: e)
        ((codificaLiteral (i, b)).reverse ++ r) [] (passoL m (x, A) (i, b)).2) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.lits_bloco` (proof elided · prova elidida)

> Os literais de uma cláusula.

```lean
theorem lits_bloco (m : Bool) (C : List (ℕ × Bool)) : ∀ (e r : List Simbolo) (A : List Cel)
    (sg : Bool) (x : Sm) (ch fin : Bool),
    ∃ sg' : Bool, Runs (3 * (C.flatMap codificaLiteral).length)
      (cf .lit (rg sg m x ch fin) (C.flatMap codificaLiteral ++ Simbolo.fimC :: e) r [] A)
      (cf .lit (rg sg' m (lits m C (x, A)).1 ch fin) (Simbolo.fimC :: e)
        ((C.flatMap codificaLiteral).reverse ++ r) [] (lits m C (x, A)).2) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.fimC_fecha` (proof elided · prova elidida)

> A cláusula fecha: cumprida, ou com dois lados livres, ou lida no modo de obrigar.

```lean
theorem fimC_fecha (sg m : Bool) (x : Sm) (ch fin : Bool) (e r : List Simbolo) (A : List Cel)
    (h : (m || x.c || (x.u1 && x.u2)) = true) :
    Runs 1 (cf .lit (rg sg m x ch fin) (Simbolo.fimC :: e) r [] A)
      (cf .lit (lmp (m || ch) fin) e (Simbolo.fimC :: r) [] A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.fimC_seta` (proof elided · prova elidida)

> Sobra um lado livre: a máquina volta ao começo da cláusula para obrigá-lo.

```lean
theorem fimC_seta (sg : Bool) (x : Sm) (ch fin : Bool) (e r : List Simbolo) (A : List Cel)
    (h : (x.c || (x.u1 && x.u2)) = false) (hu : x.u1 = true) :
    Runs 1 (cf .lit (rg sg false x ch fin) (Simbolo.fimC :: e) r [] A)
      (cf .rwc (lmp ch fin) (Simbolo.fimC :: e) r [] A) := …
```

**def** `TGLExt.AMaquinaDasSetas.choqueCf`

> Onde a máquina vai quando a face cai: na tentativa final, à limpeza com `false`; na
> primeira, a desfazer.

```lean
def choqueCf : Bool → List Simbolo → List Simbolo → List Cel → Cf
  | true, e, r, A => cf .lim1 (fimR false) e r [] A
  | false, e, r, A => cf .swp (lmp false true) e r [] A
```

**theorem** `TGLExt.AMaquinaDasSetas.fimC_cai` (proof elided · prova elidida)

> Não sobra lado: a face cai.

```lean
theorem fimC_cai (sg : Bool) (x : Sm) (ch fin : Bool) (e r : List Simbolo) (A : List Cel)
    (h : (x.c || (x.u1 && x.u2)) = false) (hu : x.u1 = false) :
    Runs 1 (cf .lit (rg sg false x ch fin) (Simbolo.fimC :: e) r [] A)
      (choqueCf fin (Simbolo.fimC :: e) r A) := …
```

**def** `TGLExt.AMaquinaDasSetas.Borda`

> O começo de uma pilha invertida: vazio ou um fim de cláusula.

```lean
def Borda (r : List Simbolo) : Prop := r = [] ∨ ∃ r', r = Simbolo.fimC :: r'
```

**theorem** `TGLExt.AMaquinaDasSetas.rwc_laco` (proof elided · prova elidida)

```lean
theorem rwc_laco (u : List Simbolo) : (∀ y ∈ u, ehFimC (some y) = false) →
    ∀ (r : List Simbolo), Borda r → ∀ (s : Sσ) (e : List Simbolo) (A : List Cel),
    Runs (u.length + 1) (cf .rwc s e (u ++ r) [] A)
      (cf .lit (obr s.ch s.fin) (u.reverse ++ e) r [] A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.sem_fimC` (proof elided · prova elidida)

```lean
theorem sem_fimC (C : List (ℕ × Bool)) :
    ∀ y ∈ (C.flatMap codificaLiteral).reverse, ehFimC (some y) = false := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cod_clausula` (proof elided · prova elidida)

```lean
theorem cod_clausula (C : List (ℕ × Bool)) (e : List Simbolo) :
    codificaClausula C ++ e = C.flatMap codificaLiteral ++ Simbolo.fimC :: e := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cod_clausula_rev` (proof elided · prova elidida)

```lean
theorem cod_clausula_rev (C : List (ℕ × Bool)) (r : List Simbolo) :
    (codificaClausula C).reverse ++ r =
      Simbolo.fimC :: ((C.flatMap codificaLiteral).reverse ++ r) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.clausula_segue` (proof elided · prova elidida)

> A cláusula já cumprida ou com dois lados livres: a máquina segue.

```lean
theorem clausula_segue (C : List (ℕ × Bool)) (e r : List Simbolo) (A : List Cel)
    (ch fin : Bool)
    (h : ((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = true) :
    Runs (7 * (codificaClausula C).length)
      (cf .lit (lmp ch fin) (codificaClausula C ++ e) r [] A)
      (cf .lit (lmp ch fin) e ((codificaClausula C).reverse ++ r) [] A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.clausula_seta` (proof elided · prova elidida)

> A cláusula com um só lado livre: a máquina volta e obriga esse lado.

```lean
theorem clausula_seta (C : List (ℕ × Bool)) (e r : List Simbolo) (hr : Borda r) (A : List Cel)
    (ch fin : Bool)
    (h : ((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = false)
    (hu : (soma A zero3 C).u1 = true) :
    Runs (7 * (codificaClausula C).length)
      (cf .lit (lmp ch fin) (codificaClausula C ++ e) r [] A)
      (cf .lit (lmp true fin) e ((codificaClausula C).reverse ++ r) []
        (lits true C (zero3, A)).2) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.clausula_cai` (proof elided · prova elidida)

> A cláusula sem lado livre e sem lado cumprido: a face cai.

```lean
theorem clausula_cai (C : List (ℕ × Bool)) (e r : List Simbolo) (A : List Cel)
    (ch fin : Bool)
    (h : ((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = false)
    (hu : (soma A zero3 C).u1 = false) :
    Runs (7 * (codificaClausula C).length)
      (cf .lit (lmp ch fin) (codificaClausula C ++ e) r [] A)
      (choqueCf fin (Simbolo.fimC :: e) ((C.flatMap codificaLiteral).reverse ++ r) A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.borda_clausula` (proof elided · prova elidida)

```lean
theorem borda_clausula (C : List (ℕ × Bool)) (r : List Simbolo) :
    Borda ((codificaClausula C).reverse ++ r) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.passe_bloco` (proof elided · prova elidida)

```lean
theorem passe_bloco (fin : Bool) : ∀ (F : List (List (ℕ × Bool))) (e r : List Simbolo),
    Borda r → ∀ (A : List Cel) (ch : Bool),
    (∀ B ch', passe F A ch = .segue B ch' →
      Runs (7 * (F.flatMap codificaClausula).length)
        (cf .lit (lmp ch fin) (F.flatMap codificaClausula ++ e) r [] A)
        (cf .lit (lmp ch' fin) e ((F.flatMap codificaClausula).reverse ++ r) [] B)) ∧
    (∀ B, passe F A ch = .choque B →
      ∃ e' r', r'.reverse ++ e' = r.reverse ++ (F.flatMap codificaClausula ++ e) ∧
        Runs (7 * (F.flatMap codificaClausula).length)
          (cf .lit (lmp ch fin) (F.flatMap codificaClausula ++ e) r [] A)
          (choqueCf fin e' r' B))
  | [], e, r, _, A, ch => by
      have e0 : passe [] A ch = .segue A ch := …
```

**theorem** `TGLExt.AMaquinaDasSetas.cod_formula_ap` (proof elided · prova elidida)

```lean
theorem cod_formula_ap (F : List (List (ℕ × Bool))) :
    codificaFormula F ++ [Simbolo.sep] =
      F.flatMap codificaClausula ++ Simbolo.fimF :: [Simbolo.sep] := …
```

**theorem** `TGLExt.AMaquinaDasSetas.fimF_muda` (proof elided · prova elidida)

```lean
theorem fimF_muda (fin : Bool) (e r : List Simbolo) (A : List Cel) :
    Runs 1 (cf .lit (lmp true fin) (Simbolo.fimF :: e) r [] A)
      (cf .rst (lmp false fin) e (Simbolo.fimF :: r) [] A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.fimF_fixo` (proof elided · prova elidida)

```lean
theorem fimF_fixo (fin : Bool) (e r : List Simbolo) (A : List Cel) :
    Runs 1 (cf .lit (lmp false fin) (Simbolo.fimF :: e) r [] A)
      (cf .swp (lmp false false) e (Simbolo.fimF :: r) [] A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.prop_bloco` (proof elided · prova elidida)

> A propagação inteira: de `rst`, com a fita toda entre as duas pilhas, a máquina chega ao
> ponto fixo (pronta para firmar) ou à face caída.

```lean
theorem prop_bloco (F : List (List (ℕ × Bool))) : ∀ (n : ℕ) (A : List Cel) (s : Sσ)
    (e r : List Simbolo), r.reverse ++ e = codificaFormula F ++ [Simbolo.sep] → livres A < n →
    (∀ B ch', prop n F A = .segue B ch' →
      Runs (n * (8 * (codificaFormula F).length + 3)) (cf .rst s e r [] A)
        (cf .swp (lmp false false) [Simbolo.sep] (codificaFormula F).reverse [] B)) ∧
    (∀ B, prop n F A = .choque B →
      ∃ e' r', r'.reverse ++ e' = codificaFormula F ++ [Simbolo.sep] ∧
        Runs (n * (8 * (codificaFormula F).length + 3)) (cf .rst s e r [] A)
          (choqueCf s.fin e' r' B))
  | 0, _, _, _, _, _, hlt => absurd hlt (Nat.not_lt_zero _)
  | n + 1, A, s, e, r, he, hlt => by
      have hr : r.length ≤ (codificaFormula F).length + 1 := …
```

**theorem** `TGLExt.AMaquinaDasSetas.esc_laco` (proof elided · prova elidida)

> A escolha: marca o primeiro posto livre e volta ao começo dos postos; ou, sem posto
> livre, vai à limpeza com `true`.

```lean
theorem esc_laco : ∀ (A : List Cel) (s : Sσ) (l : List Cel) (e r : List Simbolo),
    (∀ A1, marca (tent (!s.fin)) A = some A1 →
      Runs (2 * A.length + l.length + 2) (cf .esc s e r l A)
        (cf .rst (comCel s none) e r [] (l.reverse ++ A1))) ∧
    (marca (tent (!s.fin)) A = none →
      Runs (A.length + 1) (cf .esc s e r l A) (cf .lim1 (fimR true) e r (A.reverse ++ l) []))
  | [], s, l, e, r => by
      constructor
      · intro A1 h
        cases h
      · intro _
        exact um rfl rfl (fun q => by cases q <;> rfl)
  | Cel.U :: A, s, l, e, r => by
      constructor
      · intro A1 h
        have e0 : marca (tent (!s.fin)) (Cel.U :: A) = some (tent (!s.fin) :: A) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.livres_le_length` (proof elided · prova elidida)

```lean
theorem livres_le_length : ∀ A : List Cel, livres A ≤ A.length
  | [] => Nat.le_refl _
  | c :: t => by
      have ih := …
```

**theorem** `TGLExt.AMaquinaDasSetas.varre_firma` (proof elided · prova elidida)

```lean
theorem varre_firma (B : List Cel) : B.map (varre false) = B.map firma := …
```

**theorem** `TGLExt.AMaquinaDasSetas.varre_desfaz` (proof elided · prova elidida)

```lean
theorem varre_desfaz (B : List Cel) : B.map (varre true) = B.map desfaz := …
```

**theorem** `TGLExt.AMaquinaDasSetas.busca_bloco` (proof elided · prova elidida)

> A busca inteira: de `esc`, com os postos firmes, a máquina chega à limpeza com o bit de
> `busca`.

```lean
theorem busca_bloco (F : List (List (ℕ × Bool))) (L : ℕ)
    (hL : L = (codificaFormula F).length + 1) : ∀ (m : ℕ) (A : List Cel) (e r : List Simbolo),
    r.reverse ++ e = codificaFormula F ++ [Simbolo.sep] → A.length = L → firme A →
    livres A < m →
    ∃ (e' r' : List Simbolo) (l' d' : List Cel),
      r'.reverse ++ e' = codificaFormula F ++ [Simbolo.sep] ∧ l'.length + d'.length = L ∧
      Runs (m * (2 * (L * (8 * (codificaFormula F).length + 3)) + 8 * L + 8))
        (cf .esc (lmp false false) e r [] A) (cf .lim1 (fimR (busca m F A)) e' r' l' d')
  | 0, _, _, _, _, _, _, hlt => absurd hlt (Nat.not_lt_zero _)
  | m + 1, A, e, r, he, hlen, hfm, hlt => by
      have hLA := …
```

**def** `TGLExt.AMaquinaDasSetas.tempo`

> O relógio da máquina das setas: um polinômio de grau três no comprimento da entrada.

```lean
def tempo (L : ℕ) : ℕ :=
  (L + 1) + (L + 1) * (8 * L + 3) + (2 * L + 2) +
    (L + 1) * (2 * (L * (8 * L + 3)) + 8 * L + 8) + (2 * L + 5)
```

**theorem** `TGLExt.AMaquinaDasSetas.tempo_por_extenso` (proof elided · prova elidida)

> O relógio, por extenso: `16·L³ + 38·L² + 38·L + 19`.

```lean
theorem tempo_por_extenso (L : ℕ) : tempo L = 16 * L ^ 3 + 38 * L ^ 2 + 38 * L + 19 := …
```

**theorem** `TGLExt.AMaquinaDasSetas.init_eq` (proof elided · prova elidida)

```lean
theorem init_eq (w : List Simbolo) :
    Turing.initList setTM w = cf .ini sInit w [] [] [] := …
```

**theorem** `TGLExt.AMaquinaDasSetas.halt_eq` (proof elided · prova elidida)

```lean
theorem halt_eq (out : List Bool) :
    Turing.haltList setTM out = (⟨none, sInit, pil [] out [] [] []⟩ : Cf) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.execucao` (proof elided · prova elidida)

> ★ A execução inteira: recebendo só a fórmula, a máquina para em `haltList` com
> `[leSetas F]`, dentro de `tempo` passos. Vale para TODA fórmula.

```lean
theorem execucao (F : List (List (ℕ × Bool))) :
    Runs (tempo (codificaSoFormula F).length) (Turing.initList setTM (codificaSoFormula F))
      (Turing.haltList setTM [leSetas F]) := …
```

**def** `TGLExt.AMaquinaDasSetas.relogio`

> O relógio como polinômio do Mathlib.

```lean
noncomputable def relogio : Polynomial ℕ :=
  (Polynomial.X + 1) + (Polynomial.X + 1) * (8 * Polynomial.X + 3) + (2 * Polynomial.X + 2) +
    (Polynomial.X + 1) *
      (2 * (Polynomial.X * (8 * Polynomial.X + 3)) + 8 * Polynomial.X + 8) +
    (2 * Polynomial.X + 5)
```

**theorem** `TGLExt.AMaquinaDasSetas.relogio_eval` (proof elided · prova elidida)

```lean
theorem relogio_eval (L : ℕ) : relogio.eval L = tempo L := …
```

**theorem** `TGLExt.AMaquinaDasSetas.setas_saida` (proof elided · prova elidida)

> ★ A saída no contrato do Mathlib, para toda fórmula.

```lean
theorem setas_saida (F : List (List (ℕ × Bool))) :
    Nonempty (Turing.TM2OutputsInTime setTM (codificaSoFormula F)
      (some (codificaSaida (leSetas F))) (relogio.eval (codificaSoFormula F).length)) := …
```

**def** `TGLExt.AMaquinaDasSetas.aMaquinaDasSetas`

> ★ O habitante: a leitura das setas, recebendo só a fórmula, é computada por uma `FinTM2`
> fixa no alfabeto da casa, com relógio polinomial.

```lean
noncomputable def aMaquinaDasSetas :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida leSetas where
  tm := setTM
  inputAlphabet := Equiv.refl Simbolo
  outputAlphabet := Equiv.refl Bool
  time := relogio
  outputsFun := fun F => by
    show Turing.TM2OutputsInTime setTM (List.map id (codificaSoFormula F))
      (some (List.map id (codificaSaida (leSetas F)))) (relogio.eval (codificaSoFormula F).length)
    rw [List.map_id, List.map_id]
    exact Classical.choice (setas_saida F)
```

**theorem** `TGLExt.AMaquinaDasSetas.a_leitura_das_setas_e_polinomial` (proof elided · prova elidida)

> A classe polinomial do Mathlib está habitada pela leitura das setas.

```lean
theorem a_leitura_das_setas_e_polinomial :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida leSetas) := …
```

**theorem** `TGLExt.AMaquinaDasSetas.o_relogio_das_setas` (proof elided · prova elidida)

> O relógio do habitante é o polinômio cúbico declarado.

```lean
theorem o_relogio_das_setas (L : ℕ) : aMaquinaDasSetas.time.eval L = tempo L := …
```

**theorem** `TGLExt.AMaquinaDasSetas.a_seta_na_fita` (proof elided · prova elidida)

> ★ A seta na fita: se toda cláusula tem até dois lados, a máquina, recebendo só a fórmula,
> escreve `[decideSAT F]` e para, dentro do relógio polinomial.

```lean
theorem a_seta_na_fita (F : List (List (ℕ × Bool))) (hw : ∀ C ∈ F, C.length ≤ 2) :
    Nonempty (Turing.TM2OutputsInTime setTM (codificaSoFormula F)
      (some (codificaSaida (decideSAT F))) (relogio.eval (codificaSoFormula F).length)) := …
```

**def** `TGLExt.AMaquinaDasSetas.Aberta`

> As fórmulas do triângulo aberto: toda cláusula tem até dois lados.

```lean
def Aberta : Type := { F : List (List (ℕ × Bool)) // ∀ C ∈ F, C.length ≤ 2 }
```

**def** `TGLExt.AMaquinaDasSetas.oTrianguloAbertoNaFita`

> ★ O triângulo aberto na classe do Mathlib: restrita às fórmulas de até dois lados, a
> própria `decideSAT`, com a codificação da fronteira, é computada em tempo polinomial por uma
> `FinTM2`. É a forma de `AFronteira` com o domínio restrito ao triângulo aberto.

```lean
noncomputable def oTrianguloAbertoNaFita :
    Turing.TM2ComputableInPolyTime (fun F : Aberta => codificaSoFormula F.1) codificaSaida
      (fun F : Aberta => decideSAT F.1) where
  tm := setTM
  inputAlphabet := Equiv.refl Simbolo
  outputAlphabet := Equiv.refl Bool
  time := relogio
  outputsFun := fun F => by
    show Turing.TM2OutputsInTime setTM (List.map id (codificaSoFormula F.1))
      (some (List.map id (codificaSaida (decideSAT F.1))))
      (relogio.eval (codificaSoFormula F.1).length)
    rw [List.map_id, List.map_id]
    exact Classical.choice (a_seta_na_fita F.1 F.2)
```

**theorem** `TGLExt.AMaquinaDasSetas.o_triangulo_aberto_esta_em_P` (proof elided · prova elidida)

> ★ O triângulo aberto está em P, no modelo e na codificação da fronteira.

```lean
theorem o_triangulo_aberto_esta_em_P :
    Nonempty (Turing.TM2ComputableInPolyTime (fun F : Aberta => codificaSoFormula F.1)
      codificaSaida (fun F : Aberta => decideSAT F.1)) := …
```

### `TGLExt.AMaquinaEOGeradorImpresso` · v418 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaEOGeradorImpresso.lean)

> # A máquina sem leitor e a máquina com o gerador impresso
>
> Leitura [ONTO]: a máquina sozinha é IA, com o leitor significa que o gerador
> foi impresso. Isso tem distinção, porque é a referência da esperança condicional, a impressão do
> gerador; é o modo gráviton.
>
> Definição (só nome): sobre o mesmo espaço e o mesmo par `P`, o **gerador impresso** com taxa
> `betatgl` é `gerImp P betatgl`, o gerador de Lindblad do salto `√betatgl · √(2 (1 − P))`.
> A máquina sem leitor é a de taxa zero.
>
> Teoremas:
>
> * Sem impressão não há gerador, o passo é a identidade e nada se separa
>   (`sem_impressao_nao_ha_gerador`, `sem_impressao_o_passo_e_a_identidade`).
> * Com o gerador impresso, `gerImp = betatgl · (leitura − identidade)`
>   (`o_gerador_impresso_e_a_leitura_com_a_taxa`): o gerador é a leitura mais a taxa.
> * A leitura é a referência do gerador: os fixos da leitura são o núcleo do gerador
>   (`os_fixos_da_leitura_sao_o_nucleo_do_gerador`), e o gerador determina a leitura: toda aplicação
>   linear que fixa o núcleo do gerador e anula a sua imagem é a leitura
>   (`o_gerador_determina_a_leitura`).
> * A distinção: as duas máquinas têm o mesmo espaço e diferem pelo gerador; o passo com gerador
>   impresso move exatamente o que a leitura não fixa (`o_passo_move_so_o_que_a_leitura_nao_fixa`),
>   e em `H4` existe estado que uma lê e a outra deixa como está (`a_distincao_em_H4`).
> * A parede da recíproca: a leitura não vê a taxa (duas taxas distintas dão geradores distintos e a
>   mesma leitura, `a_leitura_nao_ve_a_taxa`) e não distingue o par do seu complemento
>   (`a_leitura_nao_distingue_o_par_do_complemento`). A taxa `betatgl` é o que a impressão acrescenta.
>
> * A impressão se lê no zero: a derivada do transporte em `t = 0` é o gerador impresso
>   (`a_derivada_no_zero_e_o_gerador_impresso`); sem impressão ela é nula em todo estado; com
>   impressão ela é nula exatamente nos fixos da leitura e, fora deles, determina `betatgl`
>   (`a_derivada_no_zero_determina_a_taxa`); da taxa sai o resíduo de cada passo
>   (`da_taxa_sai_o_relogio`). Leitura [ONTO]: é a leitura da derivada do zero que opera
>   com a impressão do gerador que satisfaz o relógio.
>
> O que NÃO está aqui: ligação com `NoReaderlessMachine` e `o_que_nao_esquece_e_a_identidade` (outra cadeia de imports); que a leitura determine o reflexo a menos do sinal.
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.AMaquinaEOGeradorImpresso.gerImp`

> O gerador impresso com taxa `betatgl` sobre o par `P`.

```lean
noncomputable def gerImp (P : Matrix ι ι ℂ) (betatgl : ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.o_gerador_impresso_e_a_leitura_com_a_taxa` (proof elided · prova elidida)

> ★ O gerador impresso é a leitura com a taxa: `betatgl · (leitura − identidade)`.

```lean
theorem o_gerador_impresso_e_a_leitura_com_a_taxa (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    gerImp P betatgl ρ = (betatgl : ℂ) • (leituraDe P ρ - ρ) := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.sem_impressao_nao_ha_gerador` (proof elided · prova elidida)

> ★ Sem impressão não há gerador.

```lean
theorem sem_impressao_nao_ha_gerador (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (ρ : Matrix ι ι ℂ) : gerImp P 0 ρ = 0 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.sem_impressao_o_passo_e_a_identidade` (proof elided · prova elidida)

> ★ Sem impressão o passo é a identidade, em qualquer número de passos: nada se separa.

```lean
theorem sem_impressao_o_passo_e_a_identidade (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (ρ : Matrix ι ι ℂ) (n : ℕ) : (passo P 0)^[n] ρ = ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.os_fixos_da_leitura_sao_o_nucleo_do_gerador` (proof elided · prova elidida)

> ★ Os fixos da leitura são exatamente o núcleo do gerador impresso.

```lean
theorem os_fixos_da_leitura_sao_o_nucleo_do_gerador (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix ι ι ℂ) :
    gerImp P betatgl ρ = 0 ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.o_gerador_determina_a_leitura` (proof elided · prova elidida)

> ★ O gerador determina a leitura: toda aplicação linear que fixa o núcleo do gerador e anula
>     a sua imagem é a leitura.

```lean
theorem o_gerador_determina_a_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 < betatgl) (E : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (h1 : ∀ X, gerImp P betatgl X = 0 → E X = X) (h2 : ∀ X, E (gerImp P betatgl X) = 0)
    (ρ : Matrix ι ι ℂ) : E ρ = leituraDe P ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_leitura_anula_a_imagem_do_gerador` (proof elided · prova elidida)

> A leitura é uma tal aplicação: fixa o núcleo e anula a imagem do gerador.

```lean
theorem a_leitura_anula_a_imagem_do_gerador (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    leituraDe P (gerImp P betatgl ρ) = 0 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.o_passo_move_so_o_que_a_leitura_nao_fixa` (proof elided · prova elidida)

> ★ O passo com gerador impresso move exatamente o que a leitura não fixa.

```lean
theorem o_passo_move_so_o_que_a_leitura_nao_fixa (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix ι ι ℂ) :
    passo P betatgl ρ = ρ ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_distincao_em_H4` (proof elided · prova elidida)

> ★ A distinção em `H4`: o mesmo espaço, o mesmo par; a máquina sem leitor deixa `|00⟩⟨00|`
>     como está, a máquina com o gerador impresso o move.

```lean
theorem a_distincao_em_H4 (betatgl : ℝ) (hb : 0 < betatgl) :
    passo Ppar 0 E00 = E00 ∧ passo Ppar betatgl E00 ≠ E00 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_leitura_nao_ve_a_taxa` (proof elided · prova elidida)

> ★ A leitura não vê a taxa: duas taxas distintas imprimem geradores distintos em todo estado
>     que a leitura não fixa, e a leitura é a mesma.

```lean
theorem a_leitura_nao_ve_a_taxa (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (b1 b2 : ℝ) (h1 : 0 ≤ b1) (h2 : 0 ≤ b2) (h12 : b1 ≠ b2) (ρ : Matrix ι ι ℂ)
    (hρ : leituraDe P ρ ≠ ρ) : gerImp P b1 ρ ≠ gerImp P b2 ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_leitura_nao_distingue_o_par_do_complemento` (proof elided · prova elidida)

> ★ A leitura não distingue o par do seu complemento.

```lean
theorem a_leitura_nao_distingue_o_par_do_complemento (P ρ : Matrix ι ι ℂ) :
    leituraDe (1 - P) ρ = leituraDe P ρ := …
```

**def** `TGLExt.AMaquinaEOGeradorImpresso.transporte`

> O transporte com o gerador impresso.

```lean
noncomputable def transporte (P : Matrix ι ι ℂ) (betatgl t : ℝ) (ρ : Matrix ι ι ℂ) :
    Matrix ι ι ℂ := fluxoDe P 0 (Real.sqrt (2 * betatgl)) t ρ
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_derivada_no_zero_e_o_gerador_impresso` (proof elided · prova elidida)

> ★ A derivada do transporte no zero é o gerador impresso.

```lean
theorem a_derivada_no_zero_e_o_gerador_impresso (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (ρ : Matrix ι ι ℂ) (p q : ι) :
    HasDerivAt (fun t : ℝ => transporte P betatgl t ρ p q) (gerImp P betatgl ρ p q) 0 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.sem_impressao_a_derivada_no_zero_e_nula` (proof elided · prova elidida)

> ★ Na máquina sem leitor a derivada no zero é nula em todo estado: sem relógio.

```lean
theorem sem_impressao_a_derivada_no_zero_e_nula (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (ρ : Matrix ι ι ℂ) (p q : ι) :
    HasDerivAt (fun t : ℝ => transporte P 0 t ρ p q) 0 0 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.com_impressao_a_derivada_no_zero_se_anula_nos_fixos` (proof elided · prova elidida)

> ★ Com o gerador impresso a derivada no zero é nula exatamente nos fixos da leitura.

```lean
theorem com_impressao_a_derivada_no_zero_se_anula_nos_fixos (P : Matrix ι ι ℂ)
    (hP : P * P = P) (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix ι ι ℂ) :
    (∀ p q, HasDerivAt (fun t : ℝ => transporte P betatgl t ρ p q) 0 0) ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.a_derivada_no_zero_determina_a_taxa` (proof elided · prova elidida)

> ★ A derivada no zero determina a taxa: fora dos fixos da leitura, dois transportes com a
>     mesma derivada no zero têm o mesmo `betatgl`. A leitura no infinito não a determina
>     (`a_leitura_nao_ve_a_taxa`: a leitura é a mesma para toda taxa).

```lean
theorem a_derivada_no_zero_determina_a_taxa (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (b1 b2 : ℝ) (h1 : 0 ≤ b1) (h2 : 0 ≤ b2) (ρ : Matrix ι ι ℂ) (hρ : leituraDe P ρ ≠ ρ)
    (h : ∀ p q, deriv (fun t : ℝ => transporte P b1 t ρ p q) 0
        = deriv (fun t : ℝ => transporte P b2 t ρ p q) 0) : b1 = b2 := …
```

**theorem** `TGLExt.AMaquinaEOGeradorImpresso.da_taxa_sai_o_relogio` (proof elided · prova elidida)

> ★ O relógio: da taxa lida no zero sai o resíduo de cada passo, `(1 − betatgl)ⁿ`.

```lean
theorem da_taxa_sai_o_relogio (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) (n : ℕ) :
    (passo P betatgl)^[n] ρ - leituraDe P ρ
      = (((1 - betatgl) ^ n : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

### `TGLExt.AMargemEOAcoplamento` · v418 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMargemEOAcoplamento.lean)

> # A margem e o acoplamento
>
> [INPUT] o verbo é o relógio: ele conjuga antes (do salto), durante (processamento) e depois (reflexão);
> sua estacionariedade é dinâmica; então 1/5 é a taxa de acoplamento não mínimo.
>
> `Verbo418.Margin` fixa o fator do passo em `1/2` (uma meia-vida) e `k = n + 2`, e obtém
> `razão ≤ 1/2` sem Nome, `razão > 9/10` com Nome, erro tolerado `1/5`. Aqui o fator do passo é `1 − β` com `β`
> qualquer em `(0, 1)` e `k` qualquer.
>
> 1. `sem_nome_a_razao_cai`: sem Nome, a razão de duas leituras sucessivas é no máximo `1 − β`.
> 2. `com_nome_a_razao_fica`: com Nome, a razão é pelo menos `1 − 2ⁿ·(1 − β)ᵏ`.
> 3. ★ `a_margem_e_o_acoplamento`: paga a cauda (`2ⁿ·(1 − β)ᵏ ≤ β/2`), quem lê a razão com erro menor que `β/4`
>    decide: `SAT φ ↔ 1 − 3β/4 < z`.
> 4. `o_numero_de_passos`: a cauda está paga se e somente se `n·ln 2 + ln(2/β) ≤ k·(−ln(1 − β))`.
> 5. ★ PAREDE `a_margem_nao_passa_do_acoplamento`: há fórmula sem Nome com razão exatamente `1 − β` e fórmula com
>    Nome com razão exatamente `1`; o vão entre os dois lados nunca é maior que `β`.
>
> O que NÃO está aqui: máquina que produza a razão a partir dos símbolos da fórmula com relógio provado. A soma
> continua definida sobre o cubo inteiro. `AFronteira` segue [OPEN].

**def** `TGLExt.AMargemEOAcoplamento.feixe`

> A soma lida depois de `k` passos de fator `r`.

```lean
def feixe (φ : CNF n) (r : ℝ) (k : ℕ) : ℝ := ∑ x : Fin n → Bool, r ^ (k * custoCNF φ x)
```

**theorem** `TGLExt.AMargemEOAcoplamento.o_feixe_e_positivo` (proof elided · prova elidida)

```lean
theorem o_feixe_e_positivo (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) : 0 < feixe φ r k := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.com_nome_o_feixe_guarda_o_um` (proof elided · prova elidida)

```lean
theorem com_nome_o_feixe_guarda_o_um (φ : CNF n) (r : ℝ) (hr : 0 ≤ r) (k : ℕ) (h : SAT φ) :
    1 ≤ feixe φ r k := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.sem_nome_o_passo_contrai` (proof elided · prova elidida)

> Sem Nome, um passo a mais multiplica a soma por no máximo `r`.

```lean
theorem sem_nome_o_passo_contrai (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ)
    (h : ¬ SAT φ) : feixe φ r (k + 1) ≤ r * feixe φ r k := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.o_passo_nao_aumenta` (proof elided · prova elidida)

```lean
theorem o_passo_nao_aumenta (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    feixe φ r (k + 1) ≤ feixe φ r k := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.a_soma_constante` (proof elided · prova elidida)

```lean
theorem a_soma_constante (c : ℝ) : (∑ _x : Fin n → Bool, c) = (2 : ℝ) ^ n * c := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.a_mudanca_de_um_passo` (proof elided · prova elidida)

> Com ou sem Nome, um passo muda a soma em no máximo `2ⁿ·rᵏ`.

```lean
theorem a_mudanca_de_um_passo (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    feixe φ r k - feixe φ r (k + 1) ≤ (2 : ℝ) ^ n * r ^ k := …
```

**def** `TGLExt.AMargemEOAcoplamento.razao`

> A razão de duas leituras sucessivas. A amplitude comum cancela.

```lean
def razao (φ : CNF n) (r : ℝ) (k : ℕ) : ℝ := feixe φ r (k + 1) / feixe φ r k
```

**theorem** `TGLExt.AMargemEOAcoplamento.sem_nome_a_razao_cai` (proof elided · prova elidida)

> Sem Nome, a razão é no máximo o fator do passo.

```lean
theorem sem_nome_a_razao_cai (φ : CNF n) (r : ℝ) (h0 : 0 < r) (h1 : r ≤ 1) (k : ℕ)
    (h : ¬ SAT φ) : razao φ r k ≤ r := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.com_nome_a_razao_fica` (proof elided · prova elidida)

> Com Nome, a razão fica a menos da cauda `2ⁿ·rᵏ` do um.

```lean
theorem com_nome_a_razao_fica (φ : CNF n) (r : ℝ) (h0 : 0 < r) (h1 : r ≤ 1) (k : ℕ)
    (h : SAT φ) : 1 - (2 : ℝ) ^ n * r ^ k ≤ razao φ r k := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.a_razao_nao_passa_de_um` (proof elided · prova elidida)

```lean
theorem a_razao_nao_passa_de_um (φ : CNF n) (r : ℝ) (h0 : 0 < r) (h1 : r ≤ 1) (k : ℕ) :
    razao φ r k ≤ 1 := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.a_margem_e_o_acoplamento` (proof elided · prova elidida)

> ★ **A MARGEM É O ACOPLAMENTO.** Com o passo `1 − β` e a cauda paga, quem lê a razão com erro menor que
> `β/4` decide a fórmula.

```lean
theorem a_margem_e_o_acoplamento (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (cauda : (2 : ℝ) ^ n * (1 - β) ^ k ≤ β / 2) (z : ℝ)
    (h : |z - razao φ (1 - β) k| < β / 4) :
    SAT φ ↔ 1 - 3 * β / 4 < z := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.o_numero_de_passos` (proof elided · prova elidida)

> O número de passos que paga a cauda: depende de `n` e de `β`.

```lean
theorem o_numero_de_passos (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ) :
    (2 : ℝ) ^ n * (1 - β) ^ k ≤ β / 2 ↔
      (n : ℝ) * Real.log 2 + Real.log (2 / β) ≤ (k : ℝ) * (-Real.log (1 - β)) := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.na_clausula_vazia_a_razao_e_o_passo` (proof elided · prova elidida)

> Na cláusula vazia sozinha (sem Nome) a razão é exatamente o fator do passo.

```lean
theorem na_clausula_vazia_a_razao_e_o_passo (n : ℕ) (r : ℝ) (h0 : 0 < r) (k : ℕ) :
    razao ([[]] : CNF n) r k = r := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.na_formula_vazia_a_razao_e_um` (proof elided · prova elidida)

> Na fórmula vazia (com Nome) a razão é exatamente um.

```lean
theorem na_formula_vazia_a_razao_e_um (n : ℕ) (r : ℝ) (h0 : 0 < r) (k : ℕ) :
    razao ([] : CNF n) r k = 1 := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.a_margem_nao_passa_do_acoplamento` (proof elided · prova elidida)

> ★ **PAREDE.** O vão entre o lado com Nome e o lado sem Nome nunca passa de `β`: os dois extremos são
> alcançados em toda dimensão e em todo número de passos.

```lean
theorem a_margem_nao_passa_do_acoplamento (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ) :
    (∀ φ : CNF n, razao φ (1 - β) k ≤ 1) ∧
    ∃ φ ψ : CNF n, ¬ SAT φ ∧ SAT ψ ∧ razao φ (1 - β) k = 1 - β ∧ razao ψ (1 - β) k = 1 := …
```

**theorem** `TGLExt.AMargemEOAcoplamento.na_meia_vida_a_cauda_esta_paga` (proof elided · prova elidida)

> Leitura de `Verbo418.Margin`: com o passo `1/2` e `k = n + 2` a cauda vale `1/4 = β/2`.

```lean
theorem na_meia_vida_a_cauda_esta_paga (n : ℕ) :
    (2 : ℝ) ^ n * (1 - 1 / 2) ^ (n + 2) ≤ (1 / 2 : ℝ) / 2 := …
```

### `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra` · v418 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMorteDoNomeEARessurreicaoDaPalavra.lean)

> # A morte do Nome e a ressurreição da Palavra
>
> Formulação: o Nome morre no posto para tornar-se sinal relativo; a Palavra
> ressuscita como integral da reconstrução do sinal. Em tipo, para TODA fórmula `f`:
>
> * `tem f r u`: lidas as letras de `u`, ainda há `r` letras que completam um Nome. É o sinal
>   que atravessa (a projeção `P(y)`).
> * `a_morte_da_letra`: `tem f (r+1) u ↔ tem f r (u ++ [false]) ∨ tem f r (u ++ [true])`, isto
>   é, `P(y) = F(0,y) ∨ F(1,y)`.
> * `referencia f r u`: a letra reconstruída, `x* = ¬F(0,y)`.
>   `★ a_ressurreicao_da_letra`: se o sinal passa, a letra reconstruída o conserva.
> * `ergue f r u`: a reconstrução das `r` letras, uma referência por letra.
>   `★ a_palavra_ressuscita`: se `tem f r u`, a palavra erguida passa na verificação.
>   `a_identidade_atravessa_uma_vez`: a palavra erguida é `u` seguida de exatamente `r` letras.
> * O posto: `onde_as_faces_diferem_o_ocupante_e_a_referencia`,
>   `onde_as_faces_coincidem_qualquer_ocupacao_serve`,
>   `★ toda_regra_que_conserva_o_sinal_e_a_referencia` (o ocupante do posto é função das
>   sobreviventes, forçado onde as faces não vivem juntas).
> * A estrela: `o_nada_da_diferenca_comporta_dois` (diferença nula em `(0,0)` e em `(1,1)`,
>   com estrelas distintas), `a_estrela_e_a_coincidencia_afirmada`.
>
> O que NÃO está aqui: o custo de cada referência. Cada `referencia` é uma decisão sobre o
> resto; são `r` ressurreições, e o preço está em calcular as referências, não em contá-las.
> A leitura do colapso físico não é tipada. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.tem`

> O sinal que atravessa: lidas as letras de `u`, restam `r` que completam um Nome.

```lean
def tem (f : Fm) (r : ℕ) (u : List Bool) : Prop :=
  ∃ v : List Bool, v.length = r ∧ verificaNaFita f (u ++ v) = true
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.tem_zero` (proof elided · prova elidida)

```lean
theorem tem_zero (f : Fm) (u : List Bool) : tem f 0 u ↔ verificaNaFita f u = true := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.a_morte_da_letra` (proof elided · prova elidida)

> A morte da letra: o sinal é a disjunção das duas faces.

```lean
theorem a_morte_da_letra (f : Fm) (r : ℕ) (u : List Bool) :
    tem f (r + 1) u ↔ tem f r (u ++ [false]) ∨ tem f r (u ++ [true]) := …
```

**def** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.referencia`

> A referência: a letra reconstruída, `x* = ¬F(0,y)`.

```lean
noncomputable def referencia (f : Fm) (r : ℕ) (u : List Bool) : Bool :=
  if tem f r (u ++ [false]) then false else true
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.referencia_pos` (proof elided · prova elidida)

```lean
theorem referencia_pos (f : Fm) (r : ℕ) (u : List Bool) (h : tem f r (u ++ [false])) :
    referencia f r u = false := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.referencia_neg` (proof elided · prova elidida)

```lean
theorem referencia_neg (f : Fm) (r : ℕ) (u : List Bool) (h : ¬ tem f r (u ++ [false])) :
    referencia f r u = true := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.a_ressurreicao_da_letra` (proof elided · prova elidida)

> ★ A ressurreição da letra: se o sinal passa, a letra reconstruída o conserva.

```lean
theorem a_ressurreicao_da_letra (f : Fm) (r : ℕ) (u : List Bool) (h : tem f (r + 1) u) :
    tem f r (u ++ [referencia f r u]) := …
```

**def** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.ergue`

> A reconstrução das `r` letras, uma referência por letra.

```lean
noncomputable def ergue (f : Fm) : ℕ → List Bool → List Bool
  | 0, u => u
  | r + 1, u => ergue f r (u ++ [referencia f r u])
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.a_palavra_ressuscita`

> ★ A Palavra ressuscita: se o sinal passa, a palavra erguida passa na verificação.

```lean
theorem a_palavra_ressuscita (f : Fm) :
    ∀ (r : ℕ) (u : List Bool), tem f r u → verificaNaFita f (ergue f r u) = true
  | 0, u, h => (tem_zero f u).mp h
  | r + 1, u, h =>
      a_palavra_ressuscita f r (u ++ [referencia f r u]) (a_ressurreicao_da_letra f r u h)
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.a_identidade_atravessa_uma_vez` (proof elided · prova elidida)

> A identidade atravessa uma vez: a palavra erguida é `u` seguida de exatamente `r`
> letras, uma por referência.

```lean
theorem a_identidade_atravessa_uma_vez (f : Fm) :
    ∀ (r : ℕ) (u : List Bool), ∃ v : List Bool, ergue f r u = u ++ v ∧ v.length = r
  | 0, u => ⟨[], (List.append_nil u).symm, rfl⟩
  | r + 1, u => by
      obtain ⟨v, e, hl⟩ := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.do_sinal_ao_nome` (proof elided · prova elidida)

> Do Nome inteiro: se há Nome de `n` letras, as `n` ressurreições o escrevem.

```lean
theorem do_sinal_ao_nome (f : Fm) (n : ℕ) (h : tem f n []) :
    verificaNaFita f (ergue f n []) = true ∧ (ergue f n []).length = n := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.onde_as_faces_diferem_o_ocupante_e_a_referencia` (proof elided · prova elidida)

> Onde as faces diferem, o ocupante do posto é forçado: é a referência.

```lean
theorem onde_as_faces_diferem_o_ocupante_e_a_referencia (f : Fm) (r : ℕ) (u : List Bool)
    (b : Bool) (h : tem f r (u ++ [b])) (hn : ¬ tem f r (u ++ [!b])) :
    referencia f r u = b := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.onde_as_faces_coincidem_qualquer_ocupacao_serve` (proof elided · prova elidida)

> Onde as faces coincidem e vivem, qualquer ocupação serve.

```lean
theorem onde_as_faces_coincidem_qualquer_ocupacao_serve (f : Fm) (r : ℕ) (u : List Bool)
    (h0 : tem f r (u ++ [false])) (h1 : tem f r (u ++ [true])) :
    ∀ b : Bool, tem f r (u ++ [b]) := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.toda_regra_que_conserva_o_sinal_e_a_referencia` (proof elided · prova elidida)

> ★ O ocupante do posto é relativo: toda regra que conserva o sinal é função das letras
> sobreviventes e coincide com a referência onde as duas faces não vivem juntas.

```lean
theorem toda_regra_que_conserva_o_sinal_e_a_referencia (f : Fm) (r : ℕ)
    (ρ : List Bool → Bool) (hρ : ∀ u, tem f (r + 1) u → tem f r (u ++ [ρ u]))
    (u : List Bool) (h : tem f (r + 1) u)
    (hnd : ¬ (tem f r (u ++ [false]) ∧ tem f r (u ++ [true]))) :
    ρ u = referencia f r u := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.o_nada_da_diferenca_comporta_dois` (proof elided · prova elidida)

> O nada da diferença comporta `(0,0)` e `(1,1)`; a estrela os distingue.

```lean
theorem o_nada_da_diferenca_comporta_dois :
    (false ^^ false) = (true ^^ true) ∧ (false && false) ≠ (true && true) := …
```

**theorem** `TGLExt.AMorteDoNomeEARessurreicaoDaPalavra.a_estrela_e_a_coincidencia_afirmada` (proof elided · prova elidida)

> A estrela é a coincidência afirmada: as faces coincidem e a face é 1.

```lean
theorem a_estrela_e_a_coincidencia_afirmada :
    ∀ a b : Bool, (a && b) = true ↔ ((a ^^ b) = false ∧ a = true) := …
```

### `TGLExt.AOcupacaoEmRuntime` · v418 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOcupacaoEmRuntime.lean)

> # A ocupação em runtime
>
> Leitura [ONTO]: esse custo 1 é β_TGL, a taxa de acoplamento
> da fronteira autoconjugada. A leitura é runtime: refutar destrói o próprio programa, e
> isso é TGL.
>
> Este módulo separa duas coisas.
>
> ## 1. A convenção de contagem (HIPÓTESE, não teorema)
>
> `ConvencaoDoAto` é a convenção: cada ocupação do posto é um ato, e cada ato custa `betatgl`.
> O valor de `betatgl` entra como dado da estrutura; nada aqui o calcula nem o acredita. Sob
> a convenção:
>
> * `sob_a_convencao_a_decisao_custa_betatgl`: a decisão custa `betatgl`.
> * `★ sob_a_convencao_a_investidura_custa_n_betatgl`: a investidura custa `n · betatgl`.
> * `a_convencao_nao_distingue_o_ocupante`: o custo é o mesmo para todo ocupante. A convenção
>   conta os atos; não diz quem ocupa.
>
> ## 2. O que o código confere em runtime (TEOREMA, sem hipótese sobre o ocupante)
>
> `confere σ n f` é o que o código faz depois da investidura: lê a palavra escrita contra a
> fórmula.
>
> * `★ o_verdadeiro_se_confere_em_runtime`: se a conferência passa, a fórmula tem Nome, seja
>   quem for o ocupante.
> * `com_o_sentido_no_posto_a_conferencia_e_o_sentido`: com o sentido no posto, a conferência
>   devolve o sentido.
> * `quem_cumpre_as_duas_leis_e_conferido`: o ocupante que cumpre a lei da folha e a lei de
>   Boole responde o mesmo que a conferência.
> * `★ refutar_o_ocupante_e_tira_lo_do_posto`: se a resposta do ocupante diverge da
>   conferência, o ocupante não cumpre as duas leis do posto.
> * `★ a_recusa_nao_se_confere`: há ocupante (`mudo`) cuja resposta coincide com a conferência
>   e que está errado. O «falso» não é conferido em runtime.
>
> O que continua hipótese: que a ocupação custe um ato. `AFronteira` segue `[OPEN]`; sem sorry,
> sem axiom.

**structure** `TGLExt.AOcupacaoEmRuntime.ConvencaoDoAto`

> A CONVENÇÃO DE CONTAGEM. É hipótese: cada ocupação do posto é um ato de custo
> `betatgl`. Não é teorema e nada neste módulo a demonstra.

```lean
structure ConvencaoDoAto where
  betatgl : ℝ
  positivo : 0 < betatgl
```

**def** `TGLExt.AOcupacaoEmRuntime.custo`

> O custo de `k` ocupações sob a convenção.

```lean
def custo (c : ConvencaoDoAto) (k : ℕ) : ℝ := (k : ℝ) * c.betatgl
```

**theorem** `TGLExt.AOcupacaoEmRuntime.sob_a_convencao_a_decisao_custa_betatgl` (proof elided · prova elidida)

```lean
theorem sob_a_convencao_a_decisao_custa_betatgl (c : ConvencaoDoAto) (σ : Fm → Bool)
    (f : Fm) : custo c (decidePeloPosto σ f).2 = c.betatgl := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.sob_a_convencao_a_investidura_custa_n_betatgl` (proof elided · prova elidida)

> ★ Sob a convenção, a investidura custa `n · betatgl`.

```lean
theorem sob_a_convencao_a_investidura_custa_n_betatgl (c : ConvencaoDoAto)
    (σ : Fm → Bool) (n : ℕ) (f : Fm) :
    custo c (investe σ n f).2 = (n : ℝ) * c.betatgl := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.a_convencao_nao_distingue_o_ocupante` (proof elided · prova elidida)

> A convenção não distingue o ocupante.

```lean
theorem a_convencao_nao_distingue_o_ocupante (c : ConvencaoDoAto) (σ τ : Fm → Bool)
    (n : ℕ) (f : Fm) : custo c (investe σ n f).2 = custo c (investe τ n f).2 := …
```

**def** `TGLExt.AOcupacaoEmRuntime.confere`

> A conferência em runtime: a palavra escrita é lida contra a fórmula.

```lean
def confere (σ : Fm → Bool) (n : ℕ) (f : Fm) : Bool :=
  verificaNaFita f (investe σ n f).1
```

**theorem** `TGLExt.AOcupacaoEmRuntime.o_verdadeiro_se_confere_em_runtime` (proof elided · prova elidida)

> ★ O verdadeiro se confere em runtime, seja quem for o ocupante.

```lean
theorem o_verdadeiro_se_confere_em_runtime (σ : Fm → Bool) (n : ℕ) (f : Fm)
    (h : confere σ n f = true) : decideSAT f = true := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.com_o_sentido_no_posto_a_conferencia_e_o_sentido` (proof elided · prova elidida)

> Com o sentido no posto, a conferência devolve o sentido.

```lean
theorem com_o_sentido_no_posto_a_conferencia_e_o_sentido (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : confere decideSAT n f = decideSAT f := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.investe_do_sentido` (proof elided · prova elidida)

```lean
theorem investe_do_sentido (σ : Fm → Bool)
    (hσ : ∀ (m : ℕ) (g : Fm), (∀ C ∈ g, ∀ p ∈ C, p.1 < m) → σ g = decideSAT g) :
    ∀ (n : ℕ) (f : Fm), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      (investe σ n f).1 = (investe decideSAT n f).1
  | 0, _, _ => rfl
  | n + 1, f, hlim => by
      have e := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.quem_cumpre_as_duas_leis_e_conferido` (proof elided · prova elidida)

> O ocupante que cumpre as duas leis do posto responde o mesmo que a conferência.

```lean
theorem quem_cumpre_as_duas_leis_e_conferido (σ : Fm → Bool)
    (h0 : ∀ f : Fm, (∀ C ∈ f, ∀ p ∈ C, p.1 < 0) → σ f = verificaNaFita f [])
    (h1 : ∀ f : Fm, σ f = (σ (fixa true f) || σ (fixa false f)))
    (n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : confere σ n f = σ f := …
```

**theorem** `TGLExt.AOcupacaoEmRuntime.refutar_o_ocupante_e_tira_lo_do_posto` (proof elided · prova elidida)

> ★ Refutar o ocupante é tirá-lo do posto: se a resposta diverge da conferência, o
> ocupante não cumpre as duas leis.

```lean
theorem refutar_o_ocupante_e_tira_lo_do_posto (σ : Fm → Bool) (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hdiv : confere σ n f ≠ σ f) :
    ¬ ((∀ g : Fm, (∀ C ∈ g, ∀ p ∈ C, p.1 < 0) → σ g = verificaNaFita g []) ∧
        (∀ g : Fm, σ g = (σ (fixa true g) || σ (fixa false g)))) := …
```

**def** `TGLExt.AOcupacaoEmRuntime.mudo`

> O ocupante mudo: responde «falso» a tudo.

```lean
def mudo : Fm → Bool := fun _ => false
```

**theorem** `TGLExt.AOcupacaoEmRuntime.a_recusa_nao_se_confere` (proof elided · prova elidida)

> ★ A recusa não se confere: a resposta do mudo coincide com a conferência, e a fórmula
> tem Nome.

```lean
theorem a_recusa_nao_se_confere :
    confere mudo 1 [[(0, true)]] = mudo [[(0, true)]] ∧ decideSAT [[(0, true)]] = true := …
```

