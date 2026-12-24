<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 168 of 180 · parte 168 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_167.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_169.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.NegativosCicloPar` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosCicloPar.lean)

> # Ciclo completo de um par na máquina modular

**def** `Fronteira418.parNegFita`

> Um par na fita da máquina modular: `u` ticks, `sep`, `v` ticks, `sep`.

```lean
def parNegFita (u v : ℕ) : List NegSym :=
  List.replicate u .tick ++ .sep :: (List.replicate v .tick ++ [.sep])
```

**def** `Fronteira418.cicloParSteps`

> Tempo de ler as duas componentes, comparar os restos e repor os contadores.

```lean
def cicloParSteps (u v b : ℕ) :=
  processaParSteps (restoNeg b 0 u) (restoNeg b 0 v) u v
    (b - restoNeg b 0 u) (b - restoNeg b 0 v) b +
    (leituraVSteps b 0 v + leituraUSteps b 0 u)
```

**def** `Fronteira418.cicloPar_run`

> A máquina processa um par inteiro e fica pronta para o par seguinte.

```lean
def cicloPar_run (u v b : ℕ) (hb : 0 < b) (cur : Option NegSym) (test same : Bool)
    (rest : List NegSym) (output : List Simbolo) (tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .esperaU cur test same (parNegFita u v ++ rest) output [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU (some .sep) false (cmpSame (restoNeg b 0 u) (restoNeg b 0 v))
        rest (saidaPar (restoNeg b 0 u) (restoNeg b 0 v) u v output) [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2))
      (cicloParSteps u v b) := …
```

### `TGLExt.Fronteira418.NegativosComparacao` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosComparacao.lean)

> # Comparação destrutiva dos restos `r` e `s`

**def** `Fronteira418.cmpSame`

> Registradores produzidos pelos quatro casos da comparação.

```lean
def cmpSame (r s : ℕ) : Bool := decide (s < r)
```

**def** `Fronteira418.cmpTest`

```lean
def cmpTest (r s : ℕ) : Bool := decide (r < s)
```

**def** `Fronteira418.cmpLeft`

> Excedentes depois do primeiro lado vazio.

```lean
def cmpLeft (r s : ℕ) : List Unit := if s < r then List.replicate (r - s - 1) () else []
```

**def** `Fronteira418.cmpRight`

```lean
def cmpRight (r s : ℕ) : List Unit := if r < s then List.replicate (s - r - 1) () else []
```

**def** `Fronteira418.cmpDestino`

> O destino é emissão exatamente quando as quantidades coincidem.

```lean
def cmpDestino (r s : ℕ) : NegLabel := if r = s then .emiteU0 else .descartaU
```

**def** `Fronteira418.cmpSteps`

> Duas transições por rodada, inclusive a última.

```lean
def cmpSteps : ℕ → ℕ → ℕ
  | 0, _ => 2
  | _ + 1, 0 => 2
  | r + 1, s + 1 => cmpSteps r s + 2
```

**def** `Fronteira418.comparaNeg_run`

> A comparação preserva a fita, os índices e a saída, consumindo apenas os restos.

```lean
def comparaNeg_run (r s : ℕ) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v cu cv base tmp tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .cmpU cur test same input output u v (List.replicate r ()) (List.replicate s ())
        cu cv base tmp tmp2)
      (some (negCfg (cmpDestino r s) cur (cmpTest r s) (cmpSame r s) input output u v
        (cmpLeft r s) (cmpRight r s) cu cv base tmp tmp2)) (cmpSteps r s) := …
```

### `TGLExt.Fronteira418.NegativosCopia` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosCopia.lean)

> # Cópia e restauração da base para o contador `cntU`

**def** `Fronteira418.copiaCntUSteps`

> Custo da cópia de base, na forma da recursão.

```lean
def copiaCntUSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => copiaCntUSteps q + 3
```

**def** `Fronteira418.copiaCntU_run`

> Copiar a base para `cntU`, acumulando o backup em `tmp`.

```lean
def copiaCntU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu cv tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .copiaCntU cur test same input output u v ru rv cu cv
          (List.replicate q ()) tmp tmp2)
        (some (negCfg .restauraBaseU cur false same input output u v ru rv
          (List.replicate q () ++ cu) cv [] (List.replicate q () ++ tmp) tmp2))
        (copiaCntUSteps q) := …
```

**def** `Fronteira418.restauraBaseUSteps`

> Custo de restaurar a base depois da cópia para `cntU`.

```lean
def restauraBaseUSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => restauraBaseUSteps q + 2
```

**def** `Fronteira418.restauraBaseU_run`

> Restaurar a base e entrar na cópia para `cntV`.

```lean
def restauraBaseU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu cv base tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .restauraBaseU cur test same input output u v ru rv cu cv base
          (List.replicate q ()) tmp2)
        (some (negCfg .copiaCntV cur false same input output u v ru rv cu cv
          (List.replicate q () ++ base) [] tmp2))
        (restauraBaseUSteps q) := …
```

**def** `Fronteira418.copiaCntVSteps`

> Custo da cópia de base para `cntV`.

```lean
def copiaCntVSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => copiaCntVSteps q + 3
```

**def** `Fronteira418.copiaCntV_run`

> Copiar a base para `cntV`, usando o mesmo backup já drenado.

```lean
def copiaCntV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu cv tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .copiaCntV cur test same input output u v ru rv cu cv
          (List.replicate q ()) tmp tmp2)
        (some (negCfg .restauraBaseV cur false same input output u v ru rv cu
          (List.replicate q () ++ cv) [] (List.replicate q () ++ tmp) tmp2))
        (copiaCntVSteps q) := …
```

**def** `Fronteira418.restauraBaseVSteps`

> Custo de restaurar a base depois da cópia para `cntV`.

```lean
def restauraBaseVSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => restauraBaseVSteps q + 2
```

**def** `Fronteira418.restauraBaseV_run`

> Restaurar a base e entrar em `esperaU`.

```lean
def restauraBaseV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu cv base tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .restauraBaseV cur test same input output u v ru rv cu cv base
          (List.replicate q ()) tmp2)
        (some (negCfg .esperaU cur false same input output u v ru rv cu cv
          (List.replicate q () ++ base) [] tmp2))
        (restauraBaseVSteps q) := …
```

**def** `Fronteira418.resetSteps`

> Custo da reposição completa, na ordem produzida por `trans`.

```lean
def resetSteps (q r b : ℕ) :=
  restauraBaseVSteps b + (copiaCntVSteps b + (restauraBaseUSteps b +
    (copiaCntUSteps b + (limpaCntVSteps r + limpaCntUSteps q))))
```

**def** `Fronteira418.reset_run`

> Reposição completa dos dois contadores, com a base preservada.

```lean
def reset_run (q r b : ℕ) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru rv tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .limpaCntU cur test same input output u v ru rv
        (List.replicate q ()) (List.replicate r ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur false same input output u v ru rv
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2))
      (resetSteps q r b) := …
```

### `TGLExt.Fronteira418.NegativosCorrente` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosCorrente.lean)

> # Corrente de pares e reversa das cláusulas negativas selecionadas

**theorem** `Fronteira418.restoNeg_eq_mod` (proof elided · prova elidida)

> Os incrementos modulares implementam a adição seguida de resto.

```lean
theorem restoNeg_eq_mod (b r q : ℕ) (hr : r < b) :
    restoNeg b r q = (r + q) % b := …
```

**theorem** `Fronteira418.restoNeg_zero` (proof elided · prova elidida)

> Partindo de zero, a leitura produz o resto usual do índice.

```lean
theorem restoNeg_zero (b q : ℕ) (hb : 0 < b) : restoNeg b 0 q = q % b := …
```

**def** `Fronteira418.paresNegFita`

> Corrente serial de pares na fita da máquina modular.

```lean
def paresNegFita (xs : List (ℕ × ℕ)) : List NegSym :=
  xs.flatMap fun uv => parNegFita uv.1 uv.2
```

**def** `Fronteira418.curLista`

> Valor corrente depois de processar uma lista de pares.

```lean
def curLista : List (ℕ × ℕ) → Option NegSym → Option NegSym
  | [], cur => cur
  | _ :: xs, _ => curLista xs (some .sep)
```

**def** `Fronteira418.testLista`

> Teste corrente depois de processar uma lista de pares.

```lean
def testLista : List (ℕ × ℕ) → Bool → Bool
  | [], test => test
  | _ :: xs, _ => testLista xs false
```

**def** `Fronteira418.sameLista`

> Bit `same` corrente depois de processar uma lista de pares.

```lean
def sameLista (b : ℕ) : List (ℕ × ℕ) → Bool → Bool
  | [], same => same
  | uv :: xs, _ => sameLista b xs (cmpSame (uv.1 % b) (uv.2 % b))
```

**def** `Fronteira418.saidaListaAux`

> Acumulador de saída, na ordem exata em que os ciclos o produzem.

```lean
def saidaListaAux (b : ℕ) : List (ℕ × ℕ) → List Simbolo → List Simbolo
  | [], output => output
  | uv :: xs, output => saidaListaAux b xs (saidaPar (uv.1 % b) (uv.2 % b) uv.1 uv.2 output)
```

**def** `Fronteira418.correnteSteps`

> Tempo total de todos os ciclos, antes da finalização.

```lean
def correnteSteps (b : ℕ) : List (ℕ × ℕ) → ℕ
  | [] => 0
  | uv :: xs => correnteSteps b xs + cicloParSteps uv.1 uv.2 b
```

**def** `Fronteira418.corrente_run`

> Toda a corrente é consumida, com os contadores prontos para a finalização.

```lean
def corrente_run (b : ℕ) (hb : 0 < b) :
    ∀ (xs : List (ℕ × ℕ)) (cur : Option NegSym) (test same : Bool)
      (rest : List NegSym) (output : List Simbolo) (tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .esperaU cur test same (paresNegFita xs ++ rest) output [] [] [] []
          (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2)
        (some (negCfg .esperaU (curLista xs cur) (testLista xs test) (sameLista b xs same)
          rest (saidaListaAux b xs output) [] [] [] [] (List.replicate b ())
          (List.replicate b ()) (List.replicate b ()) [] tmp2)) (correnteSteps b xs) := …
```

**def** `Fronteira418.clausulasNegativas`

> Cláusulas selecionadas pelo mesmo critério da forma serial PHP.

```lean
def clausulasNegativas (b : ℕ) (xs : List (ℕ × ℕ)) : List (List (ℕ × Bool)) :=
  xs.filterMap fun uv =>
    if uv.1 % b = uv.2 % b then some [(uv.1, false), (uv.2, false)] else none
```

**def** `Fronteira418.saidaNegativosReversa`

> Reversa de trabalho de todas as cláusulas selecionadas.

```lean
def saidaNegativosReversa (b : ℕ) (xs : List (ℕ × ℕ)) : List Simbolo :=
  ((clausulasNegativas b xs).flatMap codificaClausula).reverse
```

**theorem** `Fronteira418.saidaListaAux_eq` (proof elided · prova elidida)

> O acumulador operacional é a reversa seletiva concatenada à saída anterior.

```lean
theorem saidaListaAux_eq (b : ℕ) (xs : List (ℕ × ℕ)) (output : List Simbolo) :
    saidaListaAux b xs output = saidaNegativosReversa b xs ++ output := …
```

### `TGLExt.Fronteira418.NegativosCota` · v419 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosCota.lean)

> # Cota quadrática da máquina modular em entradas válidas

**theorem** `Fronteira418.emiteULoopSteps_exact` (proof elided · prova elidida)

```lean
private theorem emiteULoopSteps_exact (q : ℕ) : emiteULoopSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.emiteVLoopSteps_exact` (proof elided · prova elidida)

```lean
private theorem emiteVLoopSteps_exact (q : ℕ) : emiteVLoopSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.copiaCntUSteps_exact` (proof elided · prova elidida)

```lean
private theorem copiaCntUSteps_exact (q : ℕ) : copiaCntUSteps q = 3 * q + 1 := …
```

**theorem** `Fronteira418.copiaCntVSteps_exact` (proof elided · prova elidida)

```lean
private theorem copiaCntVSteps_exact (q : ℕ) : copiaCntVSteps q = 3 * q + 1 := …
```

**theorem** `Fronteira418.restauraBaseUSteps_exact` (proof elided · prova elidida)

```lean
private theorem restauraBaseUSteps_exact (q : ℕ) : restauraBaseUSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.restauraBaseVSteps_exact` (proof elided · prova elidida)

```lean
private theorem restauraBaseVSteps_exact (q : ℕ) : restauraBaseVSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.copiaModUSteps_exact` (proof elided · prova elidida)

```lean
private theorem copiaModUSteps_exact (q : ℕ) : copiaModUSteps q = 3 * q + 1 := …
```

**theorem** `Fronteira418.copiaModVSteps_exact` (proof elided · prova elidida)

```lean
private theorem copiaModVSteps_exact (q : ℕ) : copiaModVSteps q = 3 * q + 1 := …
```

**theorem** `Fronteira418.restauraModUSteps_exact` (proof elided · prova elidida)

```lean
private theorem restauraModUSteps_exact (q : ℕ) : restauraModUSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.restauraModVSteps_exact` (proof elided · prova elidida)

```lean
private theorem restauraModVSteps_exact (q : ℕ) : restauraModVSteps q = 2 * q + 1 := …
```

**theorem** `Fronteira418.resetSteps_exact` (proof elided · prova elidida)

```lean
private theorem resetSteps_exact (q r b : ℕ) : resetSteps q r b = 10 * b + q + r + 6 := …
```

**theorem** `Fronteira418.emiteNegSteps_exact` (proof elided · prova elidida)

```lean
private theorem emiteNegSteps_exact (u v : ℕ) : emiteNegSteps u v = 2 * u + 2 * v + 5 := …
```

**theorem** `Fronteira418.modUEnvSteps_exact` (proof elided · prova elidida)

```lean
private theorem modUEnvSteps_exact (b : ℕ) : modUEnvSteps b = 6 * b + 7 := …
```

**theorem** `Fronteira418.modVEnvSteps_exact` (proof elided · prova elidida)

```lean
private theorem modVEnvSteps_exact (b : ℕ) : modVEnvSteps b = 6 * b + 7 := …
```

**theorem** `Fronteira418.modUTickSteps_le` (proof elided · prova elidida)

```lean
private theorem modUTickSteps_le (r b : ℕ) : modUTickSteps r b ≤ 7 * b + 9 := …
```

**theorem** `Fronteira418.modVTickSteps_le` (proof elided · prova elidida)

```lean
private theorem modVTickSteps_le (r b : ℕ) : modVTickSteps r b ≤ 7 * b + 9 := …
```

**theorem** `Fronteira418.leituraUSteps_le` (proof elided · prova elidida)

```lean
private theorem leituraUSteps_le (b r q : ℕ) :
    leituraUSteps b r q ≤ q * (7 * b + 9) + 1 := …
```

**theorem** `Fronteira418.leituraVSteps_le` (proof elided · prova elidida)

```lean
private theorem leituraVSteps_le (b r q : ℕ) :
    leituraVSteps b r q ≤ q * (7 * b + 9) + 1 := …
```

**theorem** `Fronteira418.cmpSteps_le` (proof elided · prova elidida)

```lean
private theorem cmpSteps_le (r s : ℕ) : cmpSteps r s ≤ 2 * r + 2 := …
```

**theorem** `Fronteira418.cmpLeft_length_le` (proof elided · prova elidida)

```lean
private theorem cmpLeft_length_le (r s : ℕ) : (cmpLeft r s).length ≤ r := …
```

**theorem** `Fronteira418.cmpRight_length_le` (proof elided · prova elidida)

```lean
private theorem cmpRight_length_le (r s : ℕ) : (cmpRight r s).length ≤ s := …
```

**theorem** `Fronteira418.processaParSteps_le` (proof elided · prova elidida)

> Cota comum dos ramos de emissão e descarte.

```lean
theorem processaParSteps_le (r s u v qu qv b : ℕ)
    (hr : r ≤ b) (hs : s ≤ b) (hqu : qu ≤ b) (hqv : qv ≤ b) :
    processaParSteps r s u v qu qv b ≤ 16 * b + 2 * u + 2 * v + 16 := …
```

**theorem** `Fronteira418.cicloParSteps_le` (proof elided · prova elidida)

> Cota bilinear de um ciclo, com todos os resíduos menores que `b`.

```lean
theorem cicloParSteps_le (u v b : ℕ) (hb : 0 < b) :
    cicloParSteps u v b ≤ (u + v) * (7 * b + 11) + 16 * b + 18 := …
```

**def** `Fronteira418.somaPares`

> Soma das larguras unárias dos pares.

```lean
def somaPares : List (ℕ × ℕ) → ℕ
  | [] => 0
  | uv :: xs => uv.1 + uv.2 + somaPares xs
```

**theorem** `Fronteira418.correnteSteps_le` (proof elided · prova elidida)

> Soma da cota dos ciclos sobre toda a corrente.

```lean
theorem correnteSteps_le (b : ℕ) (hb : 0 < b) (xs : List (ℕ × ℕ)) :
    correnteSteps b xs ≤ somaPares xs * (7 * b + 11) + xs.length * (16 * b + 18) := …
```

**theorem** `Fronteira418.paresNegFita_length` (proof elided · prova elidida)

> Comprimento da corrente: ticks e dois separadores por par.

```lean
theorem paresNegFita_length (xs : List (ℕ × ℕ)) :
    (paresNegFita xs).length = somaPares xs + 2 * xs.length := …
```

**theorem** `Fronteira418.entradaNeg_length` (proof elided · prova elidida)

> Comprimento total da entrada válida da máquina modular.

```lean
theorem entradaNeg_length (b : ℕ) (xs : List (ℕ × ℕ)) :
    (entradaNeg b xs).length = b + 1 + (somaPares xs + 2 * xs.length) := …
```

**theorem** `Fronteira418.finalNegSteps_exact` (proof elided · prova elidida)

```lean
private theorem finalNegSteps_exact (b : ℕ) : finalNegSteps b = 3 * b + 7 := …
```

**def** `Fronteira418.negativosPoly`

> Polinômio público, folgado, para a máquina modular inteira.

```lean
noncomputable def negativosPoly : Polynomial ℕ := 100 * (Polynomial.X + 1) ^ 2
```

**theorem** `Fronteira418.negativosSteps_le` (proof elided · prova elidida)

> A cota vale para toda corrente válida com base positiva.

```lean
theorem negativosSteps_le (b : ℕ) (hb : 0 < b) (xs : List (ℕ × ℕ)) :
    negativosSteps b xs ≤ negativosPoly.eval (entradaNeg b xs).length := …
```

**theorem** `Fronteira418.negativosSteps_le_vazio` (proof elided · prova elidida)

> Sem pares, a cota também vale para `b = 0`.

```lean
theorem negativosSteps_le_vazio (b : ℕ) :
    negativosSteps b [] ≤ negativosPoly.eval (entradaNeg b []).length := …
```

**theorem** `Fronteira418.negativosSteps_le_valid` (proof elided · prova elidida)

> Envelope para toda entrada representada pelo subtipo válido.

```lean
theorem negativosSteps_le_valid (b : ℕ) (xs : List (ℕ × ℕ)) (hv : 0 < b ∨ xs = []) :
    negativosSteps b xs ≤ negativosPoly.eval (entradaNeg b xs).length := …
```

### `TGLExt.Fronteira418.NegativosEmissao` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosEmissao.lean)

> # Emissão e descarte das cláusulas negativas

**def** `Fronteira418.emiteULoopSteps`

> Custo de emitir os ticks de `u`.

```lean
def emiteULoopSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => emiteULoopSteps q + 2
```

**def** `Fronteira418.emiteULoop_run`

> Emissão de `u`, terminando antes do segundo `litF`.

```lean
def emiteULoop_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (v ru rv cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .emiteU cur test same input output (List.replicate q ()) v ru rv cu cv base tmp tmp2)
        (some (negCfg .emiteV0 cur false same input (List.replicate q .tick ++ output)
          [] v ru rv cu cv base tmp tmp2)) (emiteULoopSteps q) := …
```

**def** `Fronteira418.emiteVLoopSteps`

> Custo de emitir os ticks de `v`.

```lean
def emiteVLoopSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => emiteVLoopSteps q + 2
```

**def** `Fronteira418.emiteVLoop_run`

> Emissão de `v`, terminando antes de `fimC`.

```lean
def emiteVLoop_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u ru rv cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .emiteV cur test same input output u (List.replicate q ()) ru rv cu cv base tmp tmp2)
        (some (negCfg .emiteFim cur false same input (List.replicate q .tick ++ output)
          u [] ru rv cu cv base tmp tmp2)) (emiteVLoopSteps q) := …
```

**def** `Fronteira418.emiteNegSteps`

> Tempo exato da cláusula completa.

```lean
def emiteNegSteps (u v : ℕ) :=
  1 + (emiteVLoopSteps v + (1 + (emiteULoopSteps u + 1)))
```

**def** `Fronteira418.emiteNeg_run`

> Emissão da cláusula negativa, com os dois índices consumidos.

```lean
def emiteNeg_run (u v : ℕ) (cur : Option NegSym) (same : Bool)
    (input : List NegSym) (output : List Simbolo) (cu cv base tmp tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .emiteU0 cur false same input output (List.replicate u ()) (List.replicate v ())
        [] [] cu cv base tmp tmp2)
      (some (negCfg .limpaCntU cur false same input
        ((codificaClausula [(u, false), (v, false)]).reverse ++ output)
        [] [] [] [] cu cv base tmp tmp2)) (emiteNegSteps u v) := …
```

**def** `Fronteira418.descartaU_run`

> Descarte de `u`, sem emissão.

```lean
def descartaU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (v ru rv cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .descartaU cur test same input output (List.replicate q ()) v ru rv cu cv base tmp tmp2)
        (some (negCfg .descartaV cur false same input output [] v ru rv cu cv base tmp tmp2))
        (q + 1) := …
```

**def** `Fronteira418.descartaV_run`

> Descarte de `v`, chegando à limpeza dos resíduos.

```lean
def descartaV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u ru rv cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .descartaV cur test same input output u (List.replicate q ()) ru rv cu cv base tmp tmp2)
        (some (negCfg .limpaResiduoU cur false same input output u [] ru rv cu cv base tmp tmp2))
        (q + 1) := …
```

### `TGLExt.Fronteira418.NegativosEntradaPHP` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosEntradaPHP.lean)

> # Entrada válida da máquina modular gerada por TM2 polinomiais

**def** `Fronteira418.unaryParaNeg`

> Tradução dos símbolos do enumerador para o alfabeto da máquina modular.

```lean
def unaryParaNeg : UnaryFrameSym → NegSym
  | .tick => .tick
  | .separator => .sep
  | .frameEnd => .inicio
```

**theorem** `Fronteira418.unaryParaNeg_parUnario` (proof elided · prova elidida)

> A tradução preserva exatamente a forma serial de um par.

```lean
theorem unaryParaNeg_parUnario (u v : ℕ) :
    (parUnario u v).map unaryParaNeg = parNegFita u v := …
```

**def** `Fronteira418.paresNegSimbolos`

> A corrente de pares no alfabeto da máquina modular.

```lean
def paresNegSimbolos (input : List Bool) : List NegSym := (paresPHP input).map unaryParaNeg
```

**def** `Fronteira418.paresNegSimbolos_TM2`

> O mapa de símbolos é composto com o enumerador, sem computação gratuita.

```lean
noncomputable def paresNegSimbolos_TM2 :
    Turing.TM2ComputableInPolyTime id id paresNegSimbolos := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    paresPHP_TM2 (listMap_computableInPolyTime unaryParaNeg)
  change Turing.TM2ComputableInPolyTime id id
    (fun input => (paresPHP input).map unaryParaNeg)
  exact Classical.choice composed
```

**def** `Fronteira418.paresProduto`

> Produto cartesiano de índices associado a `(p,b)`.

```lean
def paresProduto (q : ℕ × ℕ) : List (ℕ × ℕ) :=
  (List.range (q.1 * q.2)) ×ˢ (List.range (q.1 * q.2))
```

**def** `Fronteira418.paresNegPar_TM2`

> A saída do enumerador, reindexada pela entrada pública `(p,b)`.

```lean
noncomputable def paresNegPar_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id (fun q => paresNegFita (paresProduto q)) where
  tm := paresNegSimbolos_TM2.tm
  inputAlphabet := paresNegSimbolos_TM2.inputAlphabet
  outputAlphabet := paresNegSimbolos_TM2.outputAlphabet
  time := paresNegSimbolos_TM2.time
  outputsFun q := by
    have h := paresNegSimbolos_TM2.outputsFun (marcadosPHP q.1 q.2)
    rw [show paresNegSimbolos (marcadosPHP q.1 q.2) = paresNegFita (paresProduto q) by
      unfold paresNegSimbolos
      rw [paresPHP_marcadosPHP]
      simp [paresNegFita, paresProduto, List.map_flatMap, unaryParaNeg_parUnario]] at h
    simpa [entradaPHP] using h
```

**def** `Fronteira418.prefixoNegPar_TM2`

> O prefixo reindexado pela mesma entrada `(p,b)`.

```lean
noncomputable def prefixoNegPar_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id
      (fun q => List.replicate q.2 NegSym.setup ++ [.inicio]) where
  tm := prefixoNeg_computableInPolyTime.tm
  inputAlphabet := prefixoNeg_computableInPolyTime.inputAlphabet
  outputAlphabet := prefixoNeg_computableInPolyTime.outputAlphabet
  time := prefixoNeg_computableInPolyTime.time
  outputsFun q := by
    simpa [entradaPHP, prefixoNegSpec_marcadosPHP] using
      prefixoNeg_computableInPolyTime.outputsFun (marcadosPHP q.1 q.2)
```

**def** `Fronteira418.negSymPar`

> Código de dois símbolos para o alfabeto intermediário finito.

```lean
def negSymPar : NegSym → UnaryFrameSym × UnaryFrameSym
  | .setup => (.tick, .tick)
  | .inicio => (.tick, .separator)
  | .tick => (.tick, .frameEnd)
  | .sep => (.separator, .tick)
```

**def** `Fronteira418.negSymDePar`

> Decodificador com fallback fora das quatro imagens.

```lean
def negSymDePar : UnaryFrameSym → UnaryFrameSym → NegSym
  | .tick, .tick => .setup
  | .tick, .separator => .inicio
  | .tick, .frameEnd => .tick
  | .separator, .tick => .sep
  | _, _ => .setup
```

**theorem** `Fronteira418.negSymDePar_negSymPar` (proof elided · prova elidida)

```lean
theorem negSymDePar_negSymPar (s : NegSym) :
    negSymDePar (negSymPar s).1 (negSymPar s).2 = s := …
```

**def** `Fronteira418.entradaNegPHPRaw_TM2`

> Concatenação das duas computações sobre a mesma entrada pública.

```lean
noncomputable def entradaNegPHPRaw_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id
      (fun q => (List.replicate q.2 NegSym.setup ++ [.inicio]) ++ paresNegFita (paresProduto q)) :=
  fixedPairSameInputConcat_computableInPolyTime
    negSymPar negSymDePar negSymDePar_negSymPar prefixoNegPar_TM2 paresNegPar_TM2
```

**def** `Fronteira418.entradaValidPHP`

> A entrada intermediária carrega a prova de validade exigida pela máquina modular.

```lean
def entradaValidPHP (q : ℕ × ℕ) : ValidNegInput :=
  ⟨(q.2, paresProduto q), by
    by_cases hb : 0 < q.2
    · exact Or.inl hb
    · have hz : q.2 = 0 := by omega
      exact Or.inr (by simp [paresProduto, hz])⟩
```

**theorem** `Fronteira418.validNegEncoding_entradaValidPHP` (proof elided · prova elidida)

> A codificação do subtipo coincide com a concatenação efetivamente computada.

```lean
theorem validNegEncoding_entradaValidPHP (q : ℕ × ℕ) :
    validNegEncoding (entradaValidPHP q) =
      (List.replicate q.2 NegSym.setup ++ [.inicio]) ++ paresNegFita (paresProduto q) := …
```

**def** `Fronteira418.entradaValidPHP_TM2`

> Transporte da TM2 crua para a função cujo resultado contém a prova de validade.

```lean
noncomputable def entradaValidPHP_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP validNegEncoding entradaValidPHP where
  tm := entradaNegPHPRaw_TM2.tm
  inputAlphabet := entradaNegPHPRaw_TM2.inputAlphabet
  outputAlphabet := entradaNegPHPRaw_TM2.outputAlphabet
  time := entradaNegPHPRaw_TM2.time
  outputsFun q := by
    rw [validNegEncoding_entradaValidPHP]
    exact entradaNegPHPRaw_TM2.outputsFun q
```

### `TGLExt.Fronteira418.NegativosFinal` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosFinal.lean)

> # Finalização canônica da máquina modular dos negativos

**def** `Fronteira418.negHaltCfg`

> Configuração final com apenas a pilha pública ocupada.

```lean
def negHaltCfg (output : List Simbolo) : Turing.TM2.Cfg NegΓ NegLabel Negσ where
  l := none
  var := negInit
  stk := fun
    | .saida => output
    | _ => []
```

**theorem** `Fronteira418.neg_haltList` (proof elided · prova elidida)

> A configuração explícita é a `haltList` exigida pelo Mathlib.

```lean
theorem neg_haltList (output : List Simbolo) :
    Turing.haltList finTM2_Negativos output = negHaltCfg output := …
```

**def** `Fronteira418.limpaFinalCntU_run`

> Drenagem final de `cntU`.

```lean
def limpaFinalCntU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaFinalCntU cur test same input output u v ru rv (List.replicate q ())
          cv base tmp tmp2)
        (some (negCfg .limpaFinalCntV cur false same input output u v ru rv [] cv base tmp tmp2))
        (q + 1) := …
```

**def** `Fronteira418.limpaFinalCntV_run`

> Drenagem final de `cntV`.

```lean
def limpaFinalCntV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaFinalCntV cur test same input output u v ru rv cu (List.replicate q ())
          base tmp tmp2)
        (some (negCfg .limpaFinalBase cur false same input output u v ru rv cu [] base tmp tmp2))
        (q + 1) := …
```

**def** `Fronteira418.limpaFinalBase_run`

> Drenagem final da base.

```lean
def limpaFinalBase_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu cv tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaFinalBase cur test same input output u v ru rv cu cv
          (List.replicate q ()) tmp tmp2)
        (some (negCfg .fim cur false same input output u v ru rv cu cv [] tmp tmp2)) (q + 1) := …
```

**def** `Fronteira418.finalNegSteps`

> Tempo da finalização, incluindo a restauração do registrador.

```lean
def finalNegSteps (b : ℕ) := 1 + ((b + 1) + ((b + 1) + ((b + 1) + 3)))
```

**def** `Fronteira418.finalNeg_run`

> A entrada vazia produz `sep :: fimF :: saída` e termina em `haltList`.

```lean
def finalNeg_run (b : ℕ) (cur : Option NegSym) (test same : Bool) (output : List Simbolo) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .esperaU cur test same [] output [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] [])
      (some (Turing.haltList finTM2_Negativos (.sep :: .fimF :: output))) (finalNegSteps b) := …
```

**def** `Fronteira418.entradaNeg`

> Entrada da máquina: carga da base e uma corrente delimitada de pares.

```lean
def entradaNeg (b : ℕ) (xs : List (ℕ × ℕ)) : List NegSym :=
  List.replicate b .setup ++ .inicio :: paresNegFita xs
```

**def** `Fronteira418.negativosReversaSpec`

> Saída de trabalho, pronta para a reversão pública.

```lean
def negativosReversaSpec (b : ℕ) (xs : List (ℕ × ℕ)) : List Simbolo :=
  .sep :: .fimF :: saidaNegativosReversa b xs
```

**def** `Fronteira418.negativosSteps`

> Tempo integral: carga, reposição, corrente e finalização.

```lean
def negativosSteps (b : ℕ) (xs : List (ℕ × ℕ)) :=
  finalNegSteps b + (correnteSteps b xs + (resetSteps 0 0 b + (2 * b + 1)))
```

**def** `Fronteira418.corrente_run_valid`

> A corrente válida tem base positiva, ou é vazia e não usa o laço modular.

```lean
def corrente_run_valid (b : ℕ) (xs : List (ℕ × ℕ)) (hv : 0 < b ∨ xs = []) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .esperaU (some .inicio) false false (paresNegFita xs ++ []) [] [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] [])
      (some (negCfg .esperaU (curLista xs (some .inicio)) (testLista xs false)
        (sameLista b xs false) [] (saidaListaAux b xs []) [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] []))
      (correnteSteps b xs) := by
  apply Classical.choice
  cases hv with
  | inl hb => exact ⟨corrente_run b hb xs (some .inicio) false false [] [] []⟩
  | inr hx =>
      subst xs
      exact ⟨negRun (by
        simp [paresNegFita, curLista, testLista, sameLista, saidaListaAux, correnteSteps])⟩
```

**def** `Fronteira418.negativos_run`

> Execução integral desde a configuração inicial explícita.

```lean
def negativos_run (b : ℕ) (xs : List (ℕ × ℕ)) (hv : 0 < b ∨ xs = []) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .carga none false false (entradaNeg b xs) [] [] [] [] [] [] [] [] [] [])
      (some (Turing.haltList finTM2_Negativos (negativosReversaSpec b xs)))
      (negativosSteps b xs) := …
```

### `TGLExt.Fronteira418.NegativosLeituraU` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosLeituraU.lean)

> # Leitura modular da primeira componente de um par

**def** `Fronteira418.restoNeg`

> Resto obtido depois de `q` incrementos modulares a partir de `r`.

```lean
def restoNeg (b r : ℕ) : ℕ → ℕ
  | 0 => r
  | q + 1 => restoNeg b ((r + 1) % b) q
```

**def** `Fronteira418.leituraUTest`

> Estado de teste deixado pela leitura de `u`.

```lean
def leituraUTest (b r : ℕ) : ℕ → Bool → Bool
  | 0, test => test
  | q + 1, _test => leituraUTest b ((r + 1) % b) q (decide (r + 1 < b))
```

**def** `Fronteira418.modUTickSteps`

> Custo de um tick de `u`, incluindo sua leitura e carga no índice.

```lean
def modUTickSteps (r b : ℕ) :=
  if r + 1 < b then 5 + 2 else modUEnvSteps b + 2
```

**def** `Fronteira418.modUTick_run`

> Um tick acrescenta uma unidade ao índice e avança o resíduo módulo `b`.

```lean
def modUTick_run (r b : ℕ) (hr : r < b) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v rv cv tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .esperaU cur test same (.tick :: input) output u v (List.replicate r ()) rv
        (List.replicate (b - r) ()) cv (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU (some .tick) (decide (r + 1 < b)) same input output (() :: u) v
        (List.replicate ((r + 1) % b) ()) rv (List.replicate (b - (r + 1) % b) ()) cv
        (List.replicate b ()) [] tmp2)) (modUTickSteps r b) := …
```

**def** `Fronteira418.leituraUSteps`

> Custo de ler `q` ticks de `u` e o separador que os termina.

```lean
def leituraUSteps (b r : ℕ) : ℕ → ℕ
  | 0 => 1
  | q + 1 => leituraUSteps b ((r + 1) % b) q + modUTickSteps r b
```

**def** `Fronteira418.leituraU_run`

> A leitura de `u` conserva os demais bancos e entrega o controle a `esperaV`.

```lean
def leituraU_run (b : ℕ) (hb : 0 < b) :
    ∀ (q r : ℕ), r < b → ∀ (cur : Option NegSym) (test same : Bool)
      (rest : List NegSym) (output : List Simbolo) (u v rv cv tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .esperaU cur test same (List.replicate q .tick ++ .sep :: rest) output u v
          (List.replicate r ()) rv (List.replicate (b - r) ()) cv (List.replicate b ()) [] tmp2)
        (some (negCfg .esperaV (some .sep) (leituraUTest b r q test) same rest output
          (List.replicate q () ++ u) v (List.replicate (restoNeg b r q) ()) rv
          (List.replicate (b - restoNeg b r q) ()) cv (List.replicate b ()) [] tmp2))
        (leituraUSteps b r q) := …
```

### `TGLExt.Fronteira418.NegativosLeituraV` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosLeituraV.lean)

> # Leitura modular da segunda componente de um par

**def** `Fronteira418.leituraVTest`

> Estado de teste deixado pela leitura de `v`.

```lean
def leituraVTest (b r : ℕ) : ℕ → Bool → Bool
  | 0, test => test
  | q + 1, _test => leituraVTest b ((r + 1) % b) q (decide (r + 1 < b))
```

**def** `Fronteira418.modVTickSteps`

> Custo de um tick de `v`, incluindo sua leitura e carga no índice.

```lean
def modVTickSteps (r b : ℕ) :=
  if r + 1 < b then 5 + 2 else modVEnvSteps b + 2
```

**def** `Fronteira418.modVTick_run`

> Um tick acrescenta uma unidade a `curV` e avança `resV`, sem tocar em `cntU`.

```lean
def modVTick_run (r b : ℕ) (hr : r < b) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru cu tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .esperaV cur test same (.tick :: input) output u v ru (List.replicate r ()) cu
        (List.replicate (b - r) ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaV (some .tick) (decide (r + 1 < b)) same input output u (() :: v) ru
        (List.replicate ((r + 1) % b) ()) cu (List.replicate (b - (r + 1) % b) ())
        (List.replicate b ()) [] tmp2)) (modVTickSteps r b) := …
```

**def** `Fronteira418.leituraVSteps`

> Custo de ler `q` ticks de `v` e o separador que os termina.

```lean
def leituraVSteps (b r : ℕ) : ℕ → ℕ
  | 0 => 1
  | q + 1 => leituraVSteps b ((r + 1) % b) q + modVTickSteps r b
```

**def** `Fronteira418.leituraV_run`

> A leitura de `v` conserva `resU` e `cntU`, e entrega o controle à comparação.

```lean
def leituraV_run (b : ℕ) (hb : 0 < b) :
    ∀ (q r : ℕ), r < b → ∀ (cur : Option NegSym) (test same : Bool)
      (rest : List NegSym) (output : List Simbolo) (u v ru cu tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .esperaV cur test same (List.replicate q .tick ++ .sep :: rest) output u v ru
          (List.replicate r ()) cu (List.replicate (b - r) ()) (List.replicate b ()) [] tmp2)
        (some (negCfg .cmpU (some .sep) (leituraVTest b r q test) same rest output u
          (List.replicate q () ++ v) ru (List.replicate (restoNeg b r q) ()) cu
          (List.replicate (b - restoNeg b r q) ()) (List.replicate b ()) [] tmp2))
        (leituraVSteps b r q) := …
```

### `TGLExt.Fronteira418.NegativosModulo` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosModulo.lean)

> # Incremento modular `modU` sem envolvente

**def** `Fronteira418.modU_sem_envolvente`

> O caminho sem envolvente usa cinco transições.

```lean
def modU_sem_envolvente (r b : ℕ) (h : r + 1 < b)
    (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v rv cv tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg (.modU .inicio) cur test same input output u v
        (List.replicate r ()) rv (List.replicate (b - r) ()) cv (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur true same input output u v
        (List.replicate (r + 1) ()) rv (List.replicate (b - (r + 1)) ()) cv
        (List.replicate b ()) [] tmp2)) 5 := …
```

**def** `Fronteira418.limpaResUSteps`

> Custo de limpar o resíduo no envolvente.

```lean
def limpaResUSteps (q : ℕ) := q + 1
```

**def** `Fronteira418.limpaResModU_run`

> Limpeza de `resU`, antes de copiar a base.

```lean
def limpaResModU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v rv cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modU .limpaRes) cur test same input output u v (List.replicate q ()) rv [] cv base tmp tmp2)
        (some (negCfg (.modU .copiaBase) cur false same input output u v [] rv [] cv base tmp tmp2))
        (limpaResUSteps q) := …
```

**def** `Fronteira418.copiaModUSteps`

> Custo da cópia da base no envolvente de `modU`.

```lean
def copiaModUSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => copiaModUSteps q + 3
```

**def** `Fronteira418.copiaModU_run`

> Copiar a base para `cntU` dentro de `modU`.

```lean
def copiaModU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v rv cu cv tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modU .copiaBase) cur test same input output u v [] rv cu cv
          (List.replicate q ()) tmp tmp2)
        (some (negCfg (.modU .restauraBase) cur false same input output u v [] rv
          (List.replicate q () ++ cu) cv [] (List.replicate q () ++ tmp) tmp2))
        (copiaModUSteps q) := …
```

**def** `Fronteira418.restauraModUSteps`

> Custo de restaurar a base no envolvente de `modU`.

```lean
def restauraModUSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => restauraModUSteps q + 2
```

**def** `Fronteira418.restauraModU_run`

> Restaurar a base e chegar ao rótulo `modU.pronto`.

```lean
def restauraModU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v rv cu cv base tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modU .restauraBase) cur test same input output u v [] rv cu cv base
          (List.replicate q ()) tmp2)
        (some (negCfg (.modU .pronto) cur false same input output u v [] rv cu cv
          (List.replicate q () ++ base) [] tmp2))
        (restauraModUSteps q) := …
```

**def** `Fronteira418.modUEnvSteps`

> Custo exato do envolvente, na ordem de composição.

```lean
def modUEnvSteps (b : ℕ) :=
  1 + (restauraModUSteps b + (copiaModUSteps b + (limpaResUSteps b + 3)))
```

**def** `Fronteira418.modU_envolvente`

> No envolvente, o resíduo vai a zero e a contagem regressiva volta a `b`.

```lean
def modU_envolvente (r b : ℕ) (h : r + 1 = b)
    (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v rv cv tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg (.modU .inicio) cur test same input output u v
        (List.replicate r ()) rv (List.replicate (b - r) ()) cv (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur false same input output u v [] rv
        (List.replicate b ()) cv (List.replicate b ()) [] tmp2)) (modUEnvSteps b) := …
```

### `TGLExt.Fronteira418.NegativosModuloV` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosModuloV.lean)

> # Incremento modular `modV`, com `cntU` preservado

**def** `Fronteira418.modV_sem_envolvente`

> O caminho sem envolvente usa cinco transições.

```lean
def modV_sem_envolvente (r b : ℕ) (h : r + 1 < b)
    (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru cu tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg (.modV .inicio) cur test same input output u v
        ru (List.replicate r ()) cu (List.replicate (b - r) ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaV cur true same input output u v
        ru (List.replicate (r + 1) ()) cu (List.replicate (b - (r + 1)) ())
        (List.replicate b ()) [] tmp2)) 5 := …
```

**def** `Fronteira418.limpaResVSteps`

> Custo de limpar o resíduo no envolvente.

```lean
def limpaResVSteps (q : ℕ) := q + 1
```

**def** `Fronteira418.limpaResModV_run`

> Limpeza de `resV`, preservando `cntU`, antes de copiar a base.

```lean
def limpaResModV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modV .limpaRes) cur test same input output u v ru (List.replicate q ())
          cu cv base tmp tmp2)
        (some (negCfg (.modV .copiaBase) cur false same input output u v ru [] cu cv base tmp tmp2))
        (limpaResVSteps q) := …
```

**def** `Fronteira418.copiaModVSteps`

> Custo da cópia da base no envolvente de `modV`.

```lean
def copiaModVSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => copiaModVSteps q + 3
```

**def** `Fronteira418.copiaModV_run`

> Copiar a base para `cntV` dentro de `modV`, sem alterar `cntU`.

```lean
def copiaModV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru cu cv tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modV .copiaBase) cur test same input output u v ru [] cu cv
          (List.replicate q ()) tmp tmp2)
        (some (negCfg (.modV .restauraBase) cur false same input output u v ru [] cu
          (List.replicate q () ++ cv) [] (List.replicate q () ++ tmp) tmp2))
        (copiaModVSteps q) := …
```

**def** `Fronteira418.restauraModVSteps`

> Custo de restaurar a base no envolvente de `modV`.

```lean
def restauraModVSteps : ℕ → ℕ
  | 0 => 1
  | q + 1 => restauraModVSteps q + 2
```

**def** `Fronteira418.restauraModV_run`

> Restaurar a base e chegar ao rótulo `modV.pronto`.

```lean
def restauraModV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru cu cv base tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg (.modV .restauraBase) cur test same input output u v ru [] cu cv base
          (List.replicate q ()) tmp2)
        (some (negCfg (.modV .pronto) cur false same input output u v ru [] cu cv
          (List.replicate q () ++ base) [] tmp2))
        (restauraModVSteps q) := …
```

**def** `Fronteira418.modVEnvSteps`

> Custo exato do envolvente, na ordem de composição.

```lean
def modVEnvSteps (b : ℕ) :=
  1 + (restauraModVSteps b + (copiaModVSteps b + (limpaResVSteps b + 3)))
```

**def** `Fronteira418.modV_envolvente`

> No envolvente, `resV` vai a zero e `cntV` volta a `b`, com `cntU` intacto.

```lean
def modV_envolvente (r b : ℕ) (h : r + 1 = b)
    (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru cu tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg (.modV .inicio) cur test same input output u v
        ru (List.replicate r ()) cu (List.replicate (b - r) ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaV cur false same input output u v ru [] cu
        (List.replicate b ()) (List.replicate b ()) [] tmp2)) (modVEnvSteps b) := …
```

### `TGLExt.Fronteira418.NegativosPHP` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosPHP.lean)

> # Negativos PHP e candidato completo, como TM2 polinomiais

**theorem** `Fronteira418.clausulasNegativas_paresProduto` (proof elided · prova elidida)

> A seleção operacional coincide com a parte negativa serial original.

```lean
theorem clausulasNegativas_paresProduto (q : ℕ × ℕ) :
    clausulasNegativas q.2 (paresProduto q) = negativosPHPSerial q.1 q.2 := …
```

**theorem** `Fronteira418.reverse_negativosReversaSpec` (proof elided · prova elidida)

> A reversão de trabalho entrega os negativos em ordem e os dois terminadores.

```lean
theorem reverse_negativosReversaSpec (b : ℕ) (xs : List (ℕ × ℕ)) :
    (negativosReversaSpec b xs).reverse =
      (clausulasNegativas b xs).flatMap codificaClausula ++ [.fimF, .sep] := …
```

**def** `Fronteira418.negativosReversaPHP_TM2`

> Composição da fita válida com a máquina modular.

```lean
noncomputable def negativosReversaPHP_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id
      (fun q => negativosReversaSpec q.2 (paresProduto q)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaValidPHP_TM2 negativosValid_TM2
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun q := by
        simpa [Function.comp_def, validNegSpec, entradaValidPHP] using M.outputsFun q }
```

**def** `Fronteira418.negativosPHP_TM2`

> A parte negativa exigida pela montagem, agora em ordem pública.

```lean
noncomputable def negativosPHP_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id negativosComFinal := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    negativosReversaPHP_TM2 (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun q := by
        simpa [Function.comp_def, reverse_negativosReversaSpec,
          clausulasNegativas_paresProduto, negativosComFinal] using M.outputsFun q }
```

**def** `Fronteira418.candidatoPHP_TM2`

> O candidato PHP completo é a concatenação polinomial dos positivos e negativos.

```lean
noncomputable def candidatoPHP_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id
      (fun q => codificaSoFormula (aFormulaNaFita (phpCNF q.1 q.2))) := by
  let M := montaCandidatoPHP negativosPHP_TM2
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun q := by
        have h := M.outputsFun q
        rw [montagem_serial] at h
        exact h }
```

### `TGLExt.Fronteira418.NegativosParser` · v419 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParser.lean)

> # Parser linear dos parâmetros de uma fórmula na fita
>
> A máquina emite um marcador `true` por literal da primeira cláusula e um
> marcador `false` por cada cláusula positiva do prefixo inicial. Depois da
> primeira cláusula negativa, nenhum novo `false` é emitido.

**structure** `Fronteira418.ParseFlags`

```lean
structure ParseFlags : Type where
  primeira : Bool
  iniciais : Bool
  positiva : Bool
  deriving DecidableEq, Fintype
```

**inductive** `Fronteira418.ParseLabel`

```lean
inductive ParseLabel : Type
  | scan (flags : ParseFlags)
  | emiteB (flags : ParseFlags)
  | emiteP (flags : ParseFlags)
  | limpa | fim
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.parseLitNeg`

> Literal lido como negativo invalida a cláusula positiva corrente.

```lean
def parseLitNeg (flags : ParseFlags) : ParseFlags := { flags with positiva := false }
```

**def** `Fronteira418.parseFechaFlags`

> Fechamento de uma cláusula: a próxima já não é a primeira.

```lean
def parseFechaFlags (flags : ParseFlags) : ParseFlags :=
  ⟨false, flags.iniciais && flags.positiva, true⟩
```

**def** `Fronteira418.parseInit`

> Estado inicial do parser.

```lean
def parseInit : ParseFlags := ⟨true, true, true⟩
```

**def** `Fronteira418.parseProgram`

> Programa total do parser.

```lean
def parseProgram : Program Simbolo Bool where
  Label := ParseLabel
  main := .scan parseInit
  op
    | .scan flags => .popInput .fim (fun s =>
        match s with
        | .litT => if flags.primeira then .emiteB flags else .scan flags
        | .litF =>
            let nf := parseLitNeg flags
            if flags.primeira then .emiteB nf else .scan nf
        | .fimC =>
            if flags.iniciais && flags.positiva then .emiteP flags
            else .scan (parseFechaFlags flags)
        | .fimF => .limpa
        | _ => .scan flags)
    | .emiteB flags => .pushOutput true (.scan flags)
    | .emiteP flags => .pushOutput false (.scan (parseFechaFlags flags))
    | .limpa => .popInput .fim (fun _ => .limpa)
    | .fim => .halt
```

**def** `Fronteira418.parseCfg`

> Configuração independente do parser.

```lean
def parseCfg (label : ParseLabel) (buffer : Option Simbolo)
    (input : List Simbolo) (output : List Bool) : BuilderCfg parseProgram where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := false
  input := input
  output := output
  work₁ := []
  work₂ := []
  counter₁ := []
  counter₂ := []
  counter₃ := []
```

**abbrev** `Fronteira418.parseTick`

```lean
abbrev parseTick : Option (BuilderCfg parseProgram) → Option (BuilderCfg parseProgram) :=
  flip Option.bind (step parseProgram)
```

**def** `Fronteira418.parseRun`

> Converte iteradas em execução limitada.

```lean
def parseRun {a b : BuilderCfg parseProgram} {n : ℕ}
    (h : parseTick^[n] (some a) = some b) : EvalsToInTime (step parseProgram) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**def** `Fronteira418.parseRawAux`

> Semântica do parser, com acumulador de saída na ordem da máquina.

```lean
def parseRawAux : List Simbolo → ParseFlags → List Bool → List Bool
  | [], _, output => output
  | .litT :: rest, flags, output =>
      parseRawAux rest flags (if flags.primeira then true :: output else output)
  | .litF :: rest, flags, output =>
      parseRawAux rest (parseLitNeg flags) (if flags.primeira then true :: output else output)
  | .fimC :: rest, flags, output =>
      if flags.iniciais && flags.positiva then
        parseRawAux rest (parseFechaFlags flags) (false :: output)
      else parseRawAux rest (parseFechaFlags flags) output
  | .fimF :: _, _, output => output
  | _ :: rest, flags, output => parseRawAux rest flags output
```

**def** `Fronteira418.parseRawSpec`

> Saída pública do parser para qualquer fita.

```lean
def parseRawSpec (input : List Simbolo) : List Bool := parseRawAux input parseInit []
```

**def** `Fronteira418.parseAuxSteps`

> Custo exato da execução, incluindo a parada final.

```lean
def parseAuxSteps : List Simbolo → ParseFlags → ℕ
  | [], _ => 2
  | .litT :: rest, flags => parseAuxSteps rest flags + if flags.primeira then 2 else 1
  | .litF :: rest, flags => parseAuxSteps rest (parseLitNeg flags) + if flags.primeira then 2 else 1
  | .fimC :: rest, flags =>
      parseAuxSteps rest (parseFechaFlags flags) + if flags.iniciais && flags.positiva then 2 else 1
  | .fimF :: rest, _ => rest.length + 3
  | _ :: rest, flags => parseAuxSteps rest flags + 1
```

**def** `Fronteira418.parseLimpa_run`

> Drenagem depois de `fimF`, seguida do `halt`.

```lean
def parseLimpa_run :
    ∀ (rest : List Simbolo) (output : List Bool) (buffer : Option Simbolo),
      EvalsToInTime (step parseProgram) (parseCfg .limpa buffer rest output)
        (some (haltCfg parseProgram output)) (rest.length + 2) := by
  intro rest
  induction rest with
  | nil =>
      intro output buffer
      exact parseRun (by
        simp [parseTick, parseCfg, parseProgram, haltCfg, step, stepOp, flip])
  | cons s rest ih =>
      intro output buffer
      let h1 := parseRun (a := parseCfg .limpa buffer (s :: rest) output)
        (b := parseCfg .limpa (some s) rest output) (n := 1) (by
          simp [parseTick, parseCfg, parseProgram, step, stepOp, flip])
      simpa using EvalsToInTime.trans (step parseProgram) _ _ _ _ _ h1 (ih output (some s))
```

**def** `Fronteira418.parseAux_run`

> Execução total do parser, com qualquer estado inicial e acumulador.

```lean
def parseAux_run :
    ∀ (input : List Simbolo) (flags : ParseFlags) (output : List Bool) (buffer : Option Simbolo),
      EvalsToInTime (step parseProgram) (parseCfg (.scan flags) buffer input output)
        (some (haltCfg parseProgram (parseRawAux input flags output))) (parseAuxSteps input flags) := …
```

**def** `Fronteira418.parseRaw_run`

> Execução desde a configuração inicial.

```lean
def parseRaw_run (input : List Simbolo) :
    EvalsToInTime (step parseProgram) (initialCfg parseProgram input)
      (some (haltCfg parseProgram (parseRawSpec input))) (parseAuxSteps input parseInit) := by
  exact parseAux_run input parseInit [] none
```

**theorem** `Fronteira418.parseAuxSteps_le` (proof elided · prova elidida)

> Cota linear uniforme do parser.

```lean
theorem parseAuxSteps_le (input : List Simbolo) (flags : ParseFlags) :
    parseAuxSteps input flags ≤ 2 * input.length + 2 := …
```

**theorem** `Fronteira418.parseRaw_builderOutputs` (proof elided · prova elidida)

> Contrato do construtor.

```lean
theorem parseRaw_builderOutputs :
    BuilderOutputs parseProgram parseRawSpec (fun input => parseAuxSteps input parseInit) := …
```

**theorem** `Fronteira418.parseRaw_outputs` (proof elided · prova elidida)

> Execução transportada à TM2 compilada.

```lean
theorem parseRaw_outputs :
    Outputs parseProgram parseRawSpec (fun input => parseAuxSteps input parseInit) := …
```

**def** `Fronteira418.parseRaw_polyBound`

> Envelope linear do parser.

```lean
noncomputable def parseRaw_polyBound : PolyBound (fun input => parseAuxSteps input parseInit) where
  polynomial := 2 * Polynomial.X + 2
  bound input := by
    have h := parseAuxSteps_le input parseInit
    simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]
    exact h
```

**def** `Fronteira418.parseRaw_computableInPolyTime`

> O parser de símbolos é uma TM2 polinomial total.

```lean
noncomputable def parseRaw_computableInPolyTime :
    Turing.TM2ComputableInPolyTime id id parseRawSpec :=
  ComputableInPolyTime parseProgram parseRawSpec (fun input => parseAuxSteps input parseInit)
    parseRaw_outputs parseRaw_polyBound
```

### `TGLExt.Fronteira418.NegativosParserComp` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParserComp.lean)

> # Composição do parser com a candidata e com o poço

**theorem** `Fronteira418.parseRawAux_marked` (proof elided · prova elidida)

> Toda saída é uma palavra marcada seguida do acumulador anterior. Se a primeira
> cláusula já terminou, nenhuma marca `true` futura pode aparecer.

```lean
theorem parseRawAux_marked :
    ∀ (input : List Simbolo) (flags : ParseFlags) (output : List Bool),
      ∃ p b : ℕ, (flags.primeira = false → b = 0) ∧
        parseRawAux input flags output = marcadosPHP p b ++ output := …
```

**theorem** `Fronteira418.parseRawSpec_marked` (proof elided · prova elidida)

> Existência da forma marcada da saída pública do parser.

```lean
theorem parseRawSpec_marked (input : List Simbolo) :
    ∃ p b : ℕ, parseRawSpec input = marcadosPHP p b := …
```

**def** `Fronteira418.MarkedBool`

> Uma fita booleana com a forma `marcadosPHP`.

```lean
def MarkedBool := { input : List Bool // ∃ p b : ℕ, input = marcadosPHP p b }
```

**def** `Fronteira418.parseMarked`

> Saída do parser, acompanhada da prova de sua forma.

```lean
def parseMarked (input : List Simbolo) : MarkedBool := ⟨parseRawSpec input, parseRawSpec_marked input⟩
```

**def** `Fronteira418.parseMarked_TM2`

> A TM2 do parser com a especificação enriquecida pela prova.

```lean
noncomputable def parseMarked_TM2 :
    Turing.TM2ComputableInPolyTime id (fun v : MarkedBool => v.1) parseMarked where
  tm := parseRaw_computableInPolyTime.tm
  inputAlphabet := parseRaw_computableInPolyTime.inputAlphabet
  outputAlphabet := parseRaw_computableInPolyTime.outputAlphabet
  time := parseRaw_computableInPolyTime.time
  outputsFun input := parseRaw_computableInPolyTime.outputsFun input
```

**def** `Fronteira418.markedCounts`

> Contagens representadas por uma fita marcada.

```lean
def markedCounts (v : MarkedBool) : ℕ × ℕ :=
  ((v.1.filter fun bit => !bit).length, (v.1.filter id).length)
```

**theorem** `Fronteira418.markedCounts_eq` (proof elided · prova elidida)

> As contagens recuperam os parâmetros testemunhados pela prova do subtipo.

```lean
theorem markedCounts_eq (v : MarkedBool) : v.1 = marcadosPHP (markedCounts v).1 (markedCounts v).2 := …
```

**theorem** `Fronteira418.marked_encoding_eq` (proof elided · prova elidida)

> A fita marcada é a entrada PHP dos parâmetros contados.

```lean
theorem marked_encoding_eq (v : MarkedBool) : v.1 = entradaPHP (markedCounts v) := …
```

**def** `Fronteira418.candidateMarked`

> Candidata associada a uma fita marcada.

```lean
def candidateMarked (v : MarkedBool) : List Simbolo :=
  codificaSoFormula (aFormulaNaFita (phpCNF (markedCounts v).1 (markedCounts v).2))
```

**def** `Fronteira418.candidateMarked_TM2`

> A máquina da candidata aceita qualquer membro do subtipo marcado.

```lean
noncomputable def candidateMarked_TM2 :
    Turing.TM2ComputableInPolyTime (fun v : MarkedBool => v.1) id candidateMarked where
  tm := candidatoPHP_TM2.tm
  inputAlphabet := candidatoPHP_TM2.inputAlphabet
  outputAlphabet := candidatoPHP_TM2.outputAlphabet
  time := candidatoPHP_TM2.time
  outputsFun v := by
    have h := candidatoPHP_TM2.outputsFun (markedCounts v)
    rw [marked_encoding_eq v]
    exact h
```

**def** `Fronteira418.candidateViaParser_TM2`

> Parser seguido do gerador de candidata.

```lean
noncomputable def candidateViaParser_TM2 :
    Turing.TM2ComputableInPolyTime id id (fun input => candidateMarked (parseMarked input)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    parseMarked_TM2 candidateMarked_TM2
  exact Classical.choice composed
```

**def** `Fronteira418.pocoMarked_TM2`

> O poço aceita diretamente qualquer fita do subtipo marcado.

```lean
noncomputable def pocoMarked_TM2 :
    Turing.TM2ComputableInPolyTime (fun v : MarkedBool => v.1) id
      (fun v => algoritmoPHPmarcado v.1) where
  tm := pombosMarcados_TM2.tm
  inputAlphabet := pombosMarcados_TM2.inputAlphabet
  outputAlphabet := pombosMarcados_TM2.outputAlphabet
  time := pombosMarcados_TM2.time
  outputsFun v := pombosMarcados_TM2.outputsFun v.1
```

**def** `Fronteira418.pocoViaParser_TM2`

> Parser seguido do poço.

```lean
noncomputable def pocoViaParser_TM2 :
    Turing.TM2ComputableInPolyTime id id
      (fun input => algoritmoPHPmarcado (parseRawSpec input)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    parseMarked_TM2 pocoMarked_TM2
  exact Classical.choice composed
```

**theorem** `Fronteira418.markedCounts_parseMarked_php` (proof elided · prova elidida)

> Em PHP, as contagens recuperadas são exatamente `(p,b)`.

```lean
theorem markedCounts_parseMarked_php (p b : ℕ) (hb : b < p) :
    markedCounts (parseMarked (codificaSoFormula (aFormulaNaFita (phpCNF p b)))) = (p, b) := …
```

**theorem** `Fronteira418.candidateViaParser_php` (proof elided · prova elidida)

> A candidata gerada a partir da fita PHP é a própria fórmula.

```lean
theorem candidateViaParser_php (p b : ℕ) (hb : b < p) :
    candidateMarked (parseMarked (codificaSoFormula (aFormulaNaFita (phpCNF p b)))) =
      codificaSoFormula (aFormulaNaFita (phpCNF p b)) := …
```

**theorem** `Fronteira418.pocoViaParser_php` (proof elided · prova elidida)

> O parser seguido do poço realiza o bit público da fórmula PHP.

```lean
theorem pocoViaParser_php (p b : ℕ) (hb : b < p) :
    algoritmoPHPmarcado (parseRawSpec (codificaSoFormula (aFormulaNaFita (phpCNF p b)))) =
      codificaSaida (decideSAT (aFormulaNaFita (phpCNF p b))) := …
```

### `TGLExt.Fronteira418.NegativosParserPHP` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParserPHP.lean)

> # O parser recupera exatamente os parâmetros PHP

**theorem** `Fronteira418.parseRawAux_ticks` (proof elided · prova elidida)

> Ticks de índices não alteram o estado nem a saída do parser.

```lean
theorem parseRawAux_ticks (n : ℕ) (rest : List Simbolo) (flags : ParseFlags) (output : List Bool) :
    parseRawAux (List.replicate n .tick ++ rest) flags output = parseRawAux rest flags output := …
```

**theorem** `Fronteira418.parseRawAux_litT` (proof elided · prova elidida)

> Um literal positivo só emite quando pertence à primeira cláusula.

```lean
theorem parseRawAux_litT (i : ℕ) (rest : List Simbolo) (flags : ParseFlags) (output : List Bool) :
    parseRawAux (codificaLiteral (i, true) ++ rest) flags output =
      parseRawAux rest flags (if flags.primeira then true :: output else output) := …
```

**theorem** `Fronteira418.parseRawAux_litF` (proof elided · prova elidida)

> Um literal negativo só emite na primeira cláusula e invalida a positividade corrente.

```lean
theorem parseRawAux_litF (i : ℕ) (rest : List Simbolo) (flags : ParseFlags) (output : List Bool) :
    parseRawAux (codificaLiteral (i, false) ++ rest) flags output =
      parseRawAux rest (parseLitNeg flags) (if flags.primeira then true :: output else output) := …
```

**theorem** `Fronteira418.parseRawAux_posClause` (proof elided · prova elidida)

> Uma cláusula positiva no prefixo emite um `false`; na primeira, também `b` marcas `true`.

```lean
theorem parseRawAux_posClause (C : List (ℕ × Bool)) (rest : List Simbolo) :
    ∀ (flags : ParseFlags), flags.iniciais = true → flags.positiva = true →
      ∀ output : List Bool, (∀ l ∈ C, l.2 = true) →
      parseRawAux (codificaClausula C ++ rest) flags output =
        parseRawAux rest ⟨false, true, true⟩
          (false :: ((if flags.primeira then List.replicate C.length true else []) ++ output)) := …
```

**theorem** `Fronteira418.parseRawAux_posList` (proof elided · prova elidida)

> Todas as cláusulas positivas iniciais, todas com o mesmo comprimento `b`.

```lean
theorem parseRawAux_posList (b : ℕ) (Cs : List (List (ℕ × Bool))) (rest : List Simbolo) :
    ∀ (flags : ParseFlags), flags.iniciais = true → flags.positiva = true →
      ∀ output : List Bool, (∀ C ∈ Cs, C.length = b ∧ ∀ l ∈ C, l.2 = true) →
      parseRawAux (Cs.flatMap codificaClausula ++ rest) flags output =
        parseRawAux rest (if Cs = [] then flags else ⟨false, true, true⟩)
          (List.replicate Cs.length false ++
            (if Cs = [] then [] else if flags.primeira then List.replicate b true else []) ++ output) := …
```

**theorem** `Fronteira418.blocoPHPSerial_valido` (proof elided · prova elidida)

> Cada bloco positivo serial tem comprimento `b` e somente literais positivos.

```lean
theorem blocoPHPSerial_valido (b base : ℕ) :
    (blocoPHPSerial b base).length = b ∧ ∀ l ∈ blocoPHPSerial b base, l.2 = true := …
```

**theorem** `Fronteira418.positivosPHPSerial_validos` (proof elided · prova elidida)

> Todos os blocos do prefixo PHP satisfazem a hipótese do parser.

```lean
theorem positivosPHPSerial_validos (p b : ℕ) :
    ∀ C ∈ positivosPHPSerial p b, C.length = b ∧ ∀ l ∈ C, l.2 = true := …
```

**theorem** `Fronteira418.parseRawAux_nonInitial` (proof elided · prova elidida)

> Depois do prefixo positivo, nenhuma saída nova é produzida antes de `fimF`.

```lean
theorem parseRawAux_nonInitial (input suffix : List Simbolo) (flags : ParseFlags) (output : List Bool)
    (hi : flags.iniciais = false) (hp : flags.primeira = false) :
    parseRawAux (input ++ .fimF :: suffix) flags output = output := …
```

**theorem** `Fronteira418.parseRawAux_badClause` (proof elided · prova elidida)

> Uma cláusula já invalidada não emite nada e fecha fora do prefixo positivo.

```lean
theorem parseRawAux_badClause (C : List (ℕ × Bool)) (rest : List Simbolo) :
    ∀ (flags : ParseFlags), flags.positiva = false → flags.primeira = false →
      ∀ output : List Bool,
      parseRawAux (codificaClausula C ++ rest) flags output =
        parseRawAux rest ⟨false, false, true⟩ output := …
```

**theorem** `Fronteira418.parseRawAux_negClause` (proof elided · prova elidida)

> Uma cláusula negativa não vazia fecha fora do prefixo, sem emitir marcadores.

```lean
theorem parseRawAux_negClause (C : List (ℕ × Bool)) (hne : C ≠ [])
    (rest : List Simbolo) (flags : ParseFlags) (hp : flags.primeira = false)
    (hC : ∀ l ∈ C, l.2 = false) (output : List Bool) :
    parseRawAux (codificaClausula C ++ rest) flags output =
      parseRawAux rest ⟨false, false, true⟩ output := …
```

**theorem** `Fronteira418.parseRawAux_negList` (proof elided · prova elidida)

> Todas as cláusulas negativas preservam a saída até `fimF`.

```lean
theorem parseRawAux_negList (Cs : List (List (ℕ × Bool))) (suffix : List Simbolo)
    (flags : ParseFlags) (hp : flags.primeira = false)
    (hCs : ∀ C ∈ Cs, C ≠ [] ∧ ∀ l ∈ C, l.2 = false) (output : List Bool) :
    parseRawAux (Cs.flatMap codificaClausula ++ .fimF :: suffix) flags output = output := …
```

**theorem** `Fronteira418.negativosPHPSerial_validos` (proof elided · prova elidida)

> Toda cláusula negativa serial PHP tem dois literais negativos.

```lean
theorem negativosPHPSerial_validos (p b : ℕ) :
    ∀ C ∈ paresNegativosSerial (p * b) b, C ≠ [] ∧ ∀ l ∈ C, l.2 = false := …
```

**theorem** `Fronteira418.parseRawSpec_php` (proof elided · prova elidida)

> Na forma PHP, a saída do parser é exatamente a entrada marcada `(p,b)`.

```lean
theorem parseRawSpec_php (p b : ℕ) (hb : b < p) :
    parseRawSpec (codificaSoFormula (aFormulaNaFita (phpCNF p b))) = marcadosPHP p b := …
```

### `TGLExt.Fronteira418.NegativosPrefixo` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosPrefixo.lean)

> # Prefixo `setup^b ++ [inicio]` como TM2 polinomial

**inductive** `Fronteira418.PrefixoNegLabel`

```lean
inductive PrefixoNegLabel : Type
  | comeco | scan | inc | fim
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.prefixoNegProgram`

> Um `setup` por marcador `true`; os marcadores `false` são apenas consumidos.

```lean
def prefixoNegProgram : Program Bool NegSym where
  Label := PrefixoNegLabel
  main := .comeco
  op
    | .comeco => .pushOutput .inicio .scan
    | .scan => .popInput .fim (fun bit => if bit then .inc else .scan)
    | .inc => .pushOutput .setup .scan
    | .fim => .halt
```

**def** `Fronteira418.prefixoNegCfg`

> Configuração do pequeno transdutor de prefixo.

```lean
def prefixoNegCfg (label : PrefixoNegLabel) (buffer : Option Bool)
    (input : List Bool) (output : List NegSym) : BuilderCfg prefixoNegProgram where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := false
  input := input
  output := output
  work₁ := []
  work₂ := []
  counter₁ := []
  counter₂ := []
  counter₃ := []
```

**abbrev** `Fronteira418.prefixoNegTick`

```lean
abbrev prefixoNegTick : Option (BuilderCfg prefixoNegProgram) → Option (BuilderCfg prefixoNegProgram) :=
  flip Option.bind (step prefixoNegProgram)
```

**def** `Fronteira418.prefixoNegRun`

> Converte uma igualdade de iteradas em execução limitada.

```lean
def prefixoNegRun {a b : BuilderCfg prefixoNegProgram} {n : ℕ}
    (h : prefixoNegTick^[n] (some a) = some b) : EvalsToInTime (step prefixoNegProgram) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**def** `Fronteira418.prefixoNegSpec`

> Saída do prefixo para qualquer fita booleana.

```lean
def prefixoNegSpec (input : List Bool) : List NegSym :=
  List.replicate (input.filter id).length .setup ++ [.inicio]
```

**def** `Fronteira418.prefixoNegScanSteps`

> Custo da varredura, incluindo o teste de fita vazia.

```lean
def prefixoNegScanSteps (input : List Bool) : ℕ :=
  input.length + (input.filter id).length + 1
```

**theorem** `Fronteira418.prefixoNeg_scan_eval` (proof elided · prova elidida)

> A varredura termina no rótulo anterior ao `halt`, com a saída acumulada.

```lean
theorem prefixoNeg_scan_eval :
    ∀ (input : List Bool) (buffer : Option Bool) (output : List NegSym),
      prefixoNegTick^[prefixoNegScanSteps input]
        (some (prefixoNegCfg .scan buffer input output)) =
      some { haltCfg prefixoNegProgram
        (List.replicate (input.filter id).length .setup ++ output) with label := some .fim } := …
```

**def** `Fronteira418.prefixoNegSteps`

> Custo integral, incluindo o símbolo inicial e o `halt`.

```lean
def prefixoNegSteps (input : List Bool) : ℕ := 1 + (prefixoNegScanSteps input + 1)
```

**def** `Fronteira418.prefixoNeg_run`

> Execução independente completa do gerador de prefixo.

```lean
def prefixoNeg_run (input : List Bool) :
    EvalsToInTime (step prefixoNegProgram) (initialCfg prefixoNegProgram input)
      (some (haltCfg prefixoNegProgram (prefixoNegSpec input))) (prefixoNegSteps input) := by
  let h0 := prefixoNegRun (a := initialCfg prefixoNegProgram input)
    (b := prefixoNegCfg .scan none input [.inicio]) (n := 1) (by
      simp [prefixoNegTick, prefixoNegCfg, prefixoNegProgram, initialCfg, step, stepOp, flip])
  let hs := prefixoNegRun (prefixoNeg_scan_eval input none [.inicio])
  let hh := prefixoNegRun (a := { haltCfg prefixoNegProgram (prefixoNegSpec input) with
      label := some .fim }) (b := haltCfg prefixoNegProgram (prefixoNegSpec input)) (n := 1) (by rfl)
  let full := EvalsToInTime.trans (step prefixoNegProgram) _ _ _ _ _
    (EvalsToInTime.trans (step prefixoNegProgram) _ _ _ _ _ h0 hs) hh
  simpa [prefixoNegSteps, prefixoNegSpec] using full
```

**theorem** `Fronteira418.prefixoNeg_builderOutputs` (proof elided · prova elidida)

> Contrato de saída do construtor.

```lean
theorem prefixoNeg_builderOutputs :
    BuilderOutputs prefixoNegProgram prefixoNegSpec prefixoNegSteps := …
```

**theorem** `Fronteira418.prefixoNeg_outputs` (proof elided · prova elidida)

> A mesma execução transportada para a TM2 compilada.

```lean
theorem prefixoNeg_outputs : Outputs prefixoNegProgram prefixoNegSpec prefixoNegSteps := …
```

**def** `Fronteira418.prefixoNeg_polyBound`

> Envelope linear do prefixo.

```lean
noncomputable def prefixoNeg_polyBound : PolyBound prefixoNegSteps where
  polynomial := 2 * Polynomial.X + 4
  bound input := by
    have hf : (input.filter id).length ≤ input.length := List.length_filter_le _ _
    simp only [prefixoNegSteps, prefixoNegScanSteps, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_ofNat, Polynomial.eval_X]
    omega
```

**def** `Fronteira418.prefixoNeg_computableInPolyTime`

> O prefixo é uma TM2 polinomial para toda fita booleana.

```lean
noncomputable def prefixoNeg_computableInPolyTime :
    Turing.TM2ComputableInPolyTime id id prefixoNegSpec :=
  ComputableInPolyTime prefixoNegProgram prefixoNegSpec prefixoNegSteps
    prefixoNeg_outputs prefixoNeg_polyBound
```

**theorem** `Fronteira418.prefixoNegSpec_marcadosPHP` (proof elided · prova elidida)

> Na entrada PHP marcada, o prefixo contém exatamente `b` cargas.

```lean
theorem prefixoNegSpec_marcadosPHP (p b : ℕ) :
    prefixoNegSpec (marcadosPHP p b) = List.replicate b .setup ++ [.inicio] := …
```

### `TGLExt.Fronteira418.NegativosProcessaPar` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosProcessaPar.lean)

> # Comparação e destino de um par de índices

**def** `Fronteira418.saidaPar`

> A cláusula entra na saída exatamente quando os dois restos coincidem.

```lean
def saidaPar (r s u v : ℕ) (output : List Simbolo) : List Simbolo :=
  if r = s then (codificaClausula [(u, false), (v, false)]).reverse ++ output else output
```

**def** `Fronteira418.processaParSteps`

> Custo da comparação seguida do destino correspondente.

```lean
def processaParSteps (r s u v qu qv b : ℕ) : ℕ :=
  if r = s then emissaoResetSteps u v qu qv b + cmpSteps r s
  else descarteSteps u v qu qv (cmpLeft r s) (cmpRight r s) b + cmpSteps r s
```

**def** `Fronteira418.processaPar_run`

> Um par termina com os índices e resíduos consumidos e os contadores repostos.

```lean
def processaPar_run (r s u v qu qv b : ℕ) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo) (tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .cmpU cur test same input output (List.replicate u ()) (List.replicate v ())
        (List.replicate r ()) (List.replicate s ()) (List.replicate qu ()) (List.replicate qv ())
        (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur false (cmpSame r s) input (saidaPar r s u v output)
        [] [] [] [] (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2))
      (processaParSteps r s u v qu qv b) := …
```

### `TGLExt.Fronteira418.NegativosReset` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosReset.lean)

> # Drenagens iniciais da reposição dos negativos

**def** `Fronteira418.negRun`

> Converte uma equação de `negTick` em execução limitada.

```lean
def negRun {a b : Turing.TM2.Cfg NegΓ NegLabel Negσ} {n : ℕ}
    (h : negTick^[n] (some a) = some b) : EvalsToInTime (Turing.TM2.step negM) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**def** `Fronteira418.limpaCntUSteps`

> Custo de drenar o contador de `u`.

```lean
def limpaCntUSteps (q : ℕ) := q + 1
```

**def** `Fronteira418.limpaCntU_run`

> Drenagem de `cntU`, sem tocar os demais dados.

```lean
def limpaCntU_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaCntU cur test same input output u v ru rv (List.replicate q ())
          cv base tmp tmp2)
        (some (negCfg .limpaCntV cur false same input output u v ru rv [] cv base tmp tmp2))
        (limpaCntUSteps q) := …
```

**def** `Fronteira418.limpaCntVSteps`

> Custo de drenar o contador de `v`.

```lean
def limpaCntVSteps (q : ℕ) := q + 1
```

**def** `Fronteira418.limpaCntV_run`

> Drenagem de `cntV`, terminando na primeira cópia da base.

```lean
def limpaCntV_run :
    ∀ (q : ℕ) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru rv cu base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaCntV cur test same input output u v ru rv cu (List.replicate q ())
          base tmp tmp2)
        (some (negCfg .copiaCntU cur false same input output u v ru rv cu [] base tmp tmp2))
        (limpaCntVSteps q) := …
```

