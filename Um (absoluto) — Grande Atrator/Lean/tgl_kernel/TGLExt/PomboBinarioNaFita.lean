import TGLExt.ATetelestaiNaTM2
import TGLExt.Fronteira418.PombosComparacao
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.UnaryFrameLoader

set_option autoImplicit false

/-!
# O princípio da casa dos pombos binário diretamente na fórmula crua

Para cada `k`, esta construção escreve uma fórmula crua com `2^k + 1` pombos e
`2^k` casas binárias.  Cada par de pombos e cada casa geram uma cláusula que
proíbe os dois pombos de receberem exatamente os bits daquela casa.  A fórmula
é, portanto, insatisfazível, e o bit clássico `decideSAT` vale `false`.

## O que se prova

1. `pomboCruo k` é insatisfazível e `decideSAT (pomboCruo k) = false` (`decideSAT_pomboCruo`).
2. Reconhecedores da forma canônica (busca, direto, com combustível, com orçamento global, por
   estado numérico e uniforme): quando aceitam, a entrada é literalmente `pomboCruo k`, logo
   `decideSAT f = false` (`decideSAT_de_pombo_reconhecido`, `decideSAT_de_pombo_direto`,
   `decideSAT_de_pombo_com_fuel`, `decideSAT_de_pombo_global`, `decideSAT_de_pombo_numerico`,
   `decideSAT_de_pombo_uniforme`).  São funções com orçamento de chamadas ou células, não
   máquinas; o orçamento uniforme é polinomial por definição e mede chamadas e células;
   a contagem em passos de uma máquina de fita não está aqui [OPEN].
3. Máquinas TM2 em tempo polinomial (`Turing.TM2ComputableInPolyTime`): o comparador de
   cláusulas (`comparadorClausulas_computaEmTempoPolinomial`), a potência limitada
   (`potenciaLimitada_computaEmTempoPolinomial`, relógio `32(X+1)²`), a casa numérica limitada
   (`casaNumericaLimitada_computaEmTempoPolinomial`, relógio `128(X+1)³` no tamanho do quadro
   unário, que contém o orçamento `B`: polinomial em `B`, não em `k`), adaptadores e o
   decodificador total de `codificaSoFormula` (`decodificaSoFormulaTotal_computaEmTempoPolinomial`,
   relógio `4X + 5`): devolve a fórmula se e só se a palavra é a sua codificação
   (`decodificaSoFormulaTotal_canonico`, `decodificaSoFormulaTotal_eq_some`).  As máquinas
   compostas saem de `comp_scratch`, e o polinômio delas é só de existência.
4. A iteração serializada (`passoPomboSerial`, com `2^k ≤ global`) é uma função com o estado
   codificado; um aceite certifica a fórmula canônica (`passoPomboSerialInicial_sound`).
5. O programa TM2 do lado `p` da cláusula (`montaLadoPomboProgram`) roda inteiro (`montaLadoPombo_run`):
   da configuração inicial com `codificaEntradaClausulaPombo e` até a configuração de parada `haltCfg`
   (todas as pilhas, exceto a saída, vazias), em exatamente `montaLadoPomboSteps e` passos, com saída
   `(codificaLadoClausulaPombo e.k e.p e.casa).reverse`.  As fases são carga, produto
   (`montaLado_produto_eval`; `produtoMontaLadoSteps p k = p·(6k + 4) + (2k + 2)`, `produtoMontaLadoSteps_eq`),
   emissão e limpeza, e `montaLadoPomboSteps e ≤ 64·(|codificaEntradaClausulaPombo e| + 1)³`
   (`montaLadoPomboSteps_le`).  Daí `Turing.TM2ComputableInPolyTime` com a saída reversa
   (`montaLadoPomboReverso_computaEmTempoPolinomial`, relógio `64(X+1)³`) e na ordem direta, por composição
   com a reversão (`montaLadoClausulaPombo_computaEmTempoPolinomial`; a máquina composta é obtida por
   `Classical.choice`).
6. A mesma máquina composta, lida na codificação de `entradaClausulaLadoQ e` (a entrada com `p`
   trocado por `q`), computa o lado `q` (`montaLadoClausulaPomboQ_computaEmTempoPolinomial`), e a
   codificação de `clausulaCrua e.k e.p e.q e.casa` é a do lado `p`, seguida da do lado `q` e de
   `fimC` (`codificaLadosClausulaPombo`).
7. Na mesma entrada: a adaptadora (`adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial`) leva
   `codificaEntradaClausulaPombo e` a `codificaEntradaClausulaPombo (entradaClausulaLadoQ e)`, com a
   ponte direta em no máximo `24·(|codificaEntradaClausulaPombo e| + 1)` passos (`ponteClausulaSteps_le`);
   composta com ela, a máquina do lado `p` dá o lado `q` na entrada original
   (`montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial`), e os dois lados, com o fim de cláusula
   (`fimCClausula_computaEmTempoPolinomial`), dão a cláusula inteira numa TM2 de tempo polinomial:
   `codificaEntradaClausulaPombo e ↦ codificaClausula (clausulaCrua e.k e.p e.q e.casa)`
   (`montaClausulaPombo_computaEmTempoPolinomial`).
8. A primeira cláusula e a cauda de uma fórmula crua: a TM2
   `separaCabecaFormula_computaEmTempoPolinomial` leva `codificaSoFormula f` a
   `codificaSeparacaoCabeca (separaCabecaFormula f)`; a máquina direta, de saída reversa, faz no máximo
   `5·|codificaSoFormula f| + 5` passos (`separaCabecaFormulaSteps_le`), e a reversão é composta.
9. O estado serializado `codificaPomboSerial s` da iteração: os cinco contadores
   (`projetaContadorPombo_computaEmTempoPolinomial`; a máquina faz no máximo `2·|codificaPomboSerial s| + 2`
   passos, `projetaContadorPomboSteps_le`), a fórmula e o status (`projetaFormulaPombo_computaEmTempoPolinomial`,
   `projetaStatusPombo_computaEmTempoPolinomial`), o contador no alfabeto de frames
   (`projetaContadorFrame_computaEmTempoPolinomial`), o separador constante
   (`sepConstPombo_computaEmTempoPolinomial`), os campos `(k, i, global)` da casa
   (`entradaCasaPombo_computaEmTempoPolinomial`) e a casa numérica limitada, com a saturação como `none`
   em `codificaOpcaoBits` (`casaNumericaLimitadaDeEstado_computaEmTempoPolinomial`), cada um numa TM2 de
   tempo polinomial com entrada `codificaPomboSerial s`. A entrada de montagem da cláusula sai do
   estado numa TM2 de tempo polinomial (`entradaClausulaDeEstado_computaEmTempoPolinomial`) e, nos
   estados em que a casa limitada não satura (`EstadoCasaDisponivel`), a cláusula da casa ideal sai
   de `codificaPomboSerial s` numa TM2 de tempo polinomial
   (`clausulaEsperadaDeEstado_computaEmTempoPolinomial`). A preparação da comparação de uma célula
   (`preparaComparacaoPombo`) é função, com codec injetivo (`codificaPreparacaoComparacao_injective`): se
   ela devolve um par de fitas, o estado está andando, a fórmula restante começa por uma cláusula `C`, e o
   par é a codificação de `C` e a da cláusula da casa ideal (`preparaComparacaoPombo_sound`); a sua
   TM2 está no item 12.
10. Em todo estado `s`, sem restrição a um subtipo, numa TM2 de tempo polinomial com entrada
    `codificaPomboSerial s`: a fórmula restante lida pelo codec `codificaSoFormula`
    (`projetaFormulaTipadaPombo_computaEmTempoPolinomial`), a separação da cabeça e da cauda de
    `s.resto` (`separaCabecaFormulaDeEstado_computaEmTempoPolinomial`), a palavra de três símbolos
    `tresSinaisPombo s` (`tresSinaisPombo_computaEmTempoPolinomial`) e a disponibilidade da casa,
    `[Simbolo.um]` se e só se `2 ^ s.k ≤ s.global` (`disponibilidadePombo_computaEmTempoPolinomial`);
    o teste dos três sinais devolve essa disponibilidade em todo estado, também com `s.k = 0`
    (`disponibilidadeTres_tresSinais`). O detector `primeiroSinal` (cota `|entrada| + 4`) e o teste
    `disponibilidadeTres` (cota `|entrada| + 6`) são TM2 sobre toda lista. `estadoOuPadrao s` é o próprio `s` se
    `2 ^ s.k ≤ s.global` e, senão, `s` com `global := 1` e `k := 0`; tem máquina
    (`selecaoEstado_computaEmTempoPolinomial`; a máquina direta, com entrada
    `disponibilidadePombo s ++ codificaPomboSerial s` e saída reversa, faz no máximo
    `2·|codificaPomboSerial s| + 4` passos, `selecaoEstadoReversaSteps_le`).
11. Em todo estado `s`, numa TM2 de tempo polinomial com entrada `codificaPomboSerial s`: a cláusula
    esperada total `clausulaEsperadaTotal s` no codec `codificaOpcaoClausula`
    (`clausulaEsperadaTotal_computaEmTempoPolinomial`), que é a codificação de
    `clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)` se `2 ^ s.k ≤ s.global` e `none` senão; `none` é a
    saturação de `casaNumericaLimitada s.k s.global s.i` (`clausulaEsperadaTotal_of_none`,
    `clausulaEsperadaTotal_of_some`), e o codec separa `none` de `some []`
    (`codificaOpcaoClausula_none_ne_some_nil`).
12. Em todo estado `s`, numa TM2 de tempo polinomial com entrada `codificaPomboSerial s`: a
    preparação da comparação no codec `codificaPreparacaoComparacao`
    (`preparaComparacaoPombo_computaEmTempoPolinomial`), que é `[none]` no estado pronto, na
    fórmula vazia e na saturação da casa. É a composição da concatenação do status, da cabeça com
    a cauda e da cláusula esperada total numa fita só
    (`entradaFusaoPreparacao_computaEmTempoPolinomial`) com a fusão `fundePreparacao`
    (`fundePreparacao_entrada`, `fundePreparacao_computaEmTempoPolinomial`); a máquina direta da
    fusão devolve a palavra reversa em no máximo `5·|entrada| + 13` passos
    (`fundePreparacaoReversaSteps_le`).
13. Em todo estado `s`, numa TM2 de tempo polinomial com entrada `codificaPomboSerial s`: o bit da
    comparação `bitComparacaoPombo s`, com a saída `[bitComparacaoPombo s]`
    (`bitComparacaoPombo_computaEmTempoPolinomial`). O bit é a igualdade das duas palavras da
    preparação e é `false` na ausência (`decidePreparacaoComparacao`); com o estado `andando`, a
    fórmula com cabeça `C` e `2 ^ s.k ≤ s.global`, ele é a igualdade de `C` com
    `clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)` (`bitComparacaoPombo_andando`). É a
    composição da preparação (item 12) com a adaptadora do codec da preparação ao par do comparador
    (`adaptaComparacao_computaEmTempoPolinomial`; a máquina direta devolve a palavra reversa em no
    máximo `2·|entrada| + 3` passos, `adaptaComparacaoReversaSteps_le`), que na ausência escreve o
    par desigual `([Simbolo.zero], [])`, e com o comparador de fitas
    `TGLExt.Fronteira418.comparadorFita_TM2`.
14. Em todo estado `s`, numa TM2 de tempo polinomial com `codificaPomboSerial` na entrada e na
    saída: o desconto do custo da célula no orçamento, `descontaGlobalPombo s`, que é `s` com
    `global := s.global - (1 + 2 * s.k)`, subtração truncada
    (`descontaGlobalPombo_computaEmTempoPolinomial`); a máquina direta devolve a fita reversa em
    no máximo `6·|codificaPomboSerial s| + 9` passos (`descontaGlobalReversaSteps_le`). Sem
    máquina: `passoPomboSerialComBit s b` é a iteração com um bit `b` no lugar do teste de
    igualdade da cabeça, e com `b = bitComparacaoPombo s` é `passoPomboSerial s`
    (`passoPomboSerialComBit_bit`).

## Parede

- `decideComColapsoPombo` e `decideComPomboUniforme` são `noncomputable` no Lean: fora do atalho, o ramo
  é o bit clássico `decideSAT`, sem máquina e sem cota; a correção delas é a igualdade com
  `decideSAT`, não um decisor.
- Nenhum teorema aqui dá decisor TM2 em tempo polinomial para SAT geral; a fronteira
  (`AFronteira`) segue [OPEN].
- A TM2 da iteração serializada inteira,
  `codificaPomboSerial s ↦ codificaPomboSerial (passoPomboSerial s)`, não é composta neste módulo.
  Têm máquina aqui, cada uma com entrada `codificaPomboSerial s`, a cabeça e a cauda da fórmula
  (item 10), a cláusula esperada total (item 11), a preparação da comparação (item 12), o bit da
  comparação (item 13) e o desconto do orçamento (item 14). A cópia do par de fitas já delimitado,
  `codificaPreparacaoComparacao (some fitas)`, também tem máquina
  (`uneFitasComparacao_computaEmTempoPolinomial`), com o próprio par na entrada. A TM2 da iteração
  inteira é composta em `TGLExt.OLacoDoPomboDadoOPasso`, dada a TM2 da cauda da fórmula, que está
  em `TGLExt.CaudaDaFormula`; o laço deste estado, com o seu relógio polinomial, e o reconhecedor
  de `pomboCruo k` na fita estão em `TGLExt.OLacoDoPomboDadoOPasso` e
  `TGLExt.OReconhecedorDoPomboNaFita`. A cláusula inteira de um par de pombos numa casa
  (`clausulaCrua e.k e.p e.q e.casa`) tem máquina na mesma entrada (item 7); a montagem da fórmula
  `pomboCruo` inteira na fita segue [OPEN].
-/

namespace TGLExt.PomboBinarioNaFita

open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica

/-- Todas as `2^k` casas binárias de comprimento `k`, como uma lista computável. -/
def casas : ℕ → List (List Bool)
  | 0 => [[]]
  | k + 1 =>
      (casas k).map (fun h => false :: h) ++
        (casas k).map (fun h => true :: h)

/-- Toda lista de `k` bits ocorre entre as casas geradas. -/
theorem casas_completas : ∀ {k : ℕ} (h : List Bool), h.length = k → h ∈ casas k := by
  intro k
  induction k with
  | zero =>
      intro h hh
      have hnil : h = [] := List.length_eq_zero_iff.mp hh
      subst h
      simp [casas]
  | succ k ih =>
      intro h hh
      cases h with
      | nil => simp at hh
      | cons b t =>
          have htlen : t.length = k := by simpa using hh
          have ht : t ∈ casas k := ih t htlen
          cases b with
          | false =>
              simp only [casas, List.mem_append]
              exact Or.inl (List.mem_map.mpr ⟨t, ht, rfl⟩)
          | true =>
              simp only [casas, List.mem_append]
              exact Or.inr (List.mem_map.mpr ⟨t, ht, rfl⟩)

/-- A cláusula que impede os pombos `p` e `q` de ocuparem simultaneamente a casa `h`. -/
def clausulaCrua (k p q : ℕ) (h : List Bool) : List (ℕ × Bool) :=
  ((List.range k).map fun b => (p * k + b, !(h[b]?.getD false))) ++
    ((List.range k).map fun b => (q * k + b, !(h[b]?.getD false)))

/-- A fórmula crua do princípio da casa dos pombos, sem `Finset` nem conversões para listas. -/
def pomboCruo (k : ℕ) : FormulaCrua :=
  (List.range (2 ^ k + 1)).flatMap fun q =>
    (List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h

/-- Toda par ordenado `p < q < 2^k + 1` e toda casa fornecem uma cláusula da fórmula. -/
theorem clausulaCrua_mem {k p q : ℕ} {h : List Bool}
    (hpq : p < q) (hq : q < 2 ^ k + 1) (hh : h.length = k) :
    clausulaCrua k p q h ∈ pomboCruo k := by
  apply List.mem_flatMap.mpr
  refine ⟨q, List.mem_range.mpr hq, ?_⟩
  apply List.mem_flatMap.mpr
  refine ⟨p, List.mem_range.mpr hpq, ?_⟩
  exact List.mem_map.mpr ⟨h, casas_completas h hh, rfl⟩

/-- Se os blocos de bits de `p` e `q` coincidem pontualmente com `h`, nenhuma
atribuição `x` satisfaz a cláusula correspondente. -/
theorem clausulaCrua_nao_satisfeita {k p q : ℕ} {h : List Bool} (x : ℕ → Bool)
    (hp : ∀ b : Fin k, x (p * k + b.val) = h[b.val]?.getD false)
    (hq : ∀ b : Fin k, x (q * k + b.val) = h[b.val]?.getD false) :
    ¬ ∃ l ∈ clausulaCrua k p q h, x l.1 = l.2 := by
  rintro ⟨l, hl, hxl⟩
  unfold clausulaCrua at hl
  rcases List.mem_append.mp hl with hl | hl
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hl
    have hbit := hp ⟨b, List.mem_range.mp hb⟩
    rw [hbit] at hxl
    simp at hxl
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hl
    have hbit := hq ⟨b, List.mem_range.mp hb⟩
    rw [hbit] at hxl
    simp at hxl

/-- A fórmula crua da casa dos pombos não tem atribuição satisfazível. -/
theorem o_pombo_cruo_nao_tem_nome (k : ℕ) : ¬ SATcru (pomboCruo k) := by
  rintro ⟨x, hx⟩
  let F : Fin (2 ^ k + 1) → (Fin k → Bool) := fun p b => x (p.val * k + b.val)
  have hcard : Fintype.card (Fin k → Bool) < Fintype.card (Fin (2 ^ k + 1)) := by
    simp
  obtain ⟨p, q, hpq, hF⟩ := Fintype.exists_ne_map_eq_of_card_lt F hcard
  have hval : p.val ≠ q.val := by
    intro h
    exact hpq (Fin.ext h)
  have colide : ∀ {a b : Fin (2 ^ k + 1)}, a.val < b.val → F a = F b → False := by
    intro a b hab hEq
    let h : List Bool := List.ofFn (F a)
    have hh : h.length = k := by simp [h]
    have hmem : clausulaCrua k a.val b.val h ∈ pomboCruo k :=
      clausulaCrua_mem hab b.isLt hh
    have ha : ∀ i : Fin k, x (a.val * k + i.val) = h[i.val]?.getD false := by
      intro i
      simp [h, F]
    have hb : ∀ i : Fin k, x (b.val * k + i.val) = h[i.val]?.getD false := by
      intro i
      calc
        x (b.val * k + i.val) = F b i := rfl
        _ = F a i := (congrFun hEq i).symm
        _ = h[i.val]?.getD false := ha i
    obtain ⟨l, hl, hxl⟩ := hx _ hmem
    exact clausulaCrua_nao_satisfeita x ha hb ⟨l, hl, hxl⟩
  rcases lt_or_gt_of_ne hval with h | h
  · exact colide h hF
  · exact colide h hF.symm

/-- O bit SAT clássico da fórmula crua da casa dos pombos é `false`. -/
theorem decideSAT_pomboCruo (k : ℕ) : decideSAT (pomboCruo k) = false := by
  classical
  rw [decideSAT, decide_eq_false_iff_not,
    TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru]
  exact o_pombo_cruo_nao_tem_nome k

/-- Forma nominal do mesmo veredito do bit; isto não afirma a existência de um reconhecedor TM2. -/
theorem satPomboCruoReconhecido (k : ℕ) : decideSAT (pomboCruo k) = false :=
  decideSAT_pomboCruo k

/-- Reconhecedor canônico: procura um k, limitado pela fita, cuja fórmula gerada seja exatamente a entrada.
Esta definição não vem acompanhada de cota polinomial para a busca e a regeneração. -/
def reconhecePomboCruo (f : FormulaCrua) : Option ℕ :=
  (List.range ((codificaSoFormula f).length + 1)).find? fun k => decide (pomboCruo k = f)

/-- Todo k reconhecido certifica igualdade literal com a fórmula de entrada. -/
theorem reconhecePomboCruo_eq {f : FormulaCrua} {k : ℕ}
    (h : reconhecePomboCruo f = some k) : pomboCruo k = f := by
  unfold reconhecePomboCruo at h
  have hk : decide (pomboCruo k = f) = true :=
    List.find?_some (p := fun j => decide (pomboCruo j = f)) (a := k) h
  exact of_decide_eq_true hk

/-- O atalho de cardinalidade é correto para toda entrada reconhecida. -/
theorem decideSAT_de_pombo_reconhecido {f : FormulaCrua} {k : ℕ}
    (h : reconhecePomboCruo f = some k) : decideSAT f = false := by
  rw [← reconhecePomboCruo_eq h]
  exact decideSAT_pomboCruo k

/-- Operação `noncomputable`: devolve `false` num BPHP canônico reconhecido e, nas demais entradas,
o bit clássico `decideSAT`, sem máquina e sem cota. -/
noncomputable def decideComColapsoPombo (f : FormulaCrua) : Bool :=
  match reconhecePomboCruo f with
  | some _ => false
  | none => decideSAT f

/-- O colapso não altera a resposta SAT de nenhuma fórmula. -/
theorem decideComColapsoPombo_eq (f : FormulaCrua) :
    decideComColapsoPombo f = decideSAT f := by
  unfold decideComColapsoPombo
  cases h : reconhecePomboCruo f with
  | none => rfl
  | some k => exact (decideSAT_de_pombo_reconhecido h).symm

/-- Correção semântica da operação, sem hipótese sobre a entrada; como é a igualdade com
`decideSAT`, não é um decisor. -/
theorem decideComColapsoPombo_correto (f : FormulaCrua) :
    decideComColapsoPombo f = true ↔ SATcru f := by
  classical
  rw [decideComColapsoPombo_eq, decideSAT, decide_eq_true_eq,
    TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru]

/-- Uma cláusula da fórmula não tem mais literais que a concatenação de todas. -/
theorem comprimento_mem_flatten {C : List (ℕ × Bool)} {f : FormulaCrua} (h : C ∈ f) :
    C.length ≤ f.flatten.length := by
  induction f with
  | nil => simp at h
  | cons D f ih =>
      rcases List.mem_cons.mp h with rfl | h
      · simp only [List.flatten_cons, List.length_append]
        omega
      · have ht := ih h
        simp only [List.flatten_cons, List.length_append]
        omega

/-- A própria fita do BPHP tem tamanho pelo menos k, pela cláusula do par 0,1. -/
theorem k_le_fita_pomboCruo (k : ℕ) :
    k ≤ (codificaSoFormula (pomboCruo k)).length := by
  let h : List Bool := List.replicate k false
  have hh : h.length = k := by simp [h]
  have hk : 1 < 2 ^ k + 1 := by
    have hp : 0 < 2 ^ k := Nat.pow_pos (by omega)
    omega
  have hm : clausulaCrua k 0 1 h ∈ pomboCruo k :=
    clausulaCrua_mem (by omega) hk hh
  have hlen : (clausulaCrua k 0 1 h).length = 2 * k := by
    simp [clausulaCrua, Nat.two_mul]
  have hflat := comprimento_mem_flatten hm
  have hfita := TGLExt.PonteCookLevin.o_comprimento_da_fita_da_formula (pomboCruo k)
  have henc : (codificaSoFormula (pomboCruo k)).length =
      (codificaFormula (pomboCruo k)).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  omega

/-- Completude canônica: a busca sempre encontra a entrada quando ela é pomboCruo k. -/
theorem reconhecePomboCruo_canonico (k : ℕ) :
    ∃ j, reconhecePomboCruo (pomboCruo k) = some j := by
  have hk : k ∈ List.range ((codificaSoFormula (pomboCruo k)).length + 1) :=
    List.mem_range.mpr (by have h := k_le_fita_pomboCruo k; omega)
  unfold reconhecePomboCruo
  cases h : List.find? (fun j => decide (pomboCruo j = pomboCruo k))
      (List.range ((codificaSoFormula (pomboCruo k)).length + 1)) with
  | some j => exact ⟨j, rfl⟩
  | none =>
      have hn := List.find?_eq_none.mp h k hk
      simp at hn

/-- Toda cláusula crua gerada tem exatamente 2k literais. -/
theorem clausulaCrua_length (k p q : ℕ) (h : List Bool) :
    (clausulaCrua k p q h).length = 2 * k := by
  simp [clausulaCrua, Nat.two_mul]

/-- Todo membro do BPHP cru tem comprimento 2k. -/
theorem clausulaCrua_mem_length {k : ℕ} {C : List (ℕ × Bool)}
    (hC : C ∈ pomboCruo k) : C.length = 2 * k := by
  unfold pomboCruo at hC
  obtain ⟨q, _, hC⟩ := List.mem_flatMap.mp hC
  obtain ⟨p, _, hC⟩ := List.mem_flatMap.mp hC
  obtain ⟨h, _, rfl⟩ := List.mem_map.mp hC
  exact clausulaCrua_length k p q h

/-- O BPHP cru sempre contém a cláusula do par 0,1. -/
theorem pomboCruo_tem_clausula (k : ℕ) :
    clausulaCrua k 0 1 (List.replicate k false) ∈ pomboCruo k := by
  apply clausulaCrua_mem (by omega) (by
    have hp : 0 < 2 ^ k := Nat.pow_pos (by omega)
    omega)
  simp

/-- O valor proposto para k é lido diretamente da primeira cláusula, sem busca. -/
def candidatoK (f : FormulaCrua) : ℕ :=
  match f with
  | [] => 0
  | C :: _ => C.length / 2

/-- Na forma canônica, a primeira cláusula recupera exatamente k. -/
theorem candidatoK_pomboCruo (k : ℕ) : candidatoK (pomboCruo k) = k := by
  cases hf : pomboCruo k with
  | nil =>
      have hm := pomboCruo_tem_clausula k
      rw [hf] at hm
      simp at hm
  | cons C f =>
      have hC : C ∈ pomboCruo k := by rw [hf]; simp
      have hl := clausulaCrua_mem_length hC
      simp [candidatoK, hl]

/-- Reconhecedor direto: regenera somente o valor proposto lido na primeira cláusula. -/
def reconhecePomboDireto (f : FormulaCrua) : Bool :=
  decide (pomboCruo (candidatoK f) = f)

/-- Correção do reconhecedor direto. -/
theorem reconhecePomboDireto_eq {f : FormulaCrua}
    (h : reconhecePomboDireto f = true) : pomboCruo (candidatoK f) = f :=
  of_decide_eq_true h

/-- Completude do reconhecedor direto na forma canônica. -/
theorem reconhecePomboDireto_canonico (k : ℕ) :
    reconhecePomboDireto (pomboCruo k) = true := by
  simp [reconhecePomboDireto, candidatoK_pomboCruo]

/-- A entrada reconhecida diretamente tem bit SAT falso. -/
theorem decideSAT_de_pombo_direto {f : FormulaCrua}
    (h : reconhecePomboDireto f = true) : decideSAT f = false := by
  rw [← reconhecePomboDireto_eq h]
  exact decideSAT_pomboCruo (candidatoK f)

/-!
## Comparação incremental, sem regenerar a fórmula

Os três comparadores seguintes percorrem separadamente as listas de controle de
`q`, `p` e das casas.  Somente a comparação de uma célula constrói sua
`clausulaCrua`; em particular, a execução não chama `pomboCruo`, `List.flatMap`
para produzir cláusulas, nem `List.flatten`.

O combustível limita as comparações consecutivas dentro de cada bloco de casas
e é restabelecido no bloco seguinte.  `none` denota exclusivamente esgotamento;
uma divergência é `some false`, enquanto `some true` exige também que toda a
entrada tenha sido consumida.  O combustível canônico explícito é `2^k`.
A cota linear desse combustível e um envelope quadrático parcial são provados
abaixo.  A extensão global acrescenta as chamadas que faltam e liga o orçamento
estendido à recursão; isso não mede todos os passos elementares nem fornece
cota polinomial de tempo para abortar entradas gerais.
-/

/-- Resultado interno de uma travessia: ou sobra uma entrada ainda não consumida,
ou uma célula divergiu.  O esgotamento de combustível fica fora deste tipo, como
`none`, para nunca ser confundido com reconhecimento. -/
inductive ResultadoComparacaoPombo where
  | avancou (restante : FormulaCrua)
  | divergencia

/-- Percorre as casas de um par `(p,q)`, construindo apenas a cláusula da célula
atual.  Uma casa esperada sem cláusula correspondente na entrada diverge. -/
def comparaCasasPombo : ℕ → ℕ → ℕ → ℕ → List (List Bool) → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, _, _, [], f => some (.avancou f)
  | _, _, _, _, _ :: _, [] => some .divergencia
  | 0, _, _, _, _ :: _, _ :: _ => none
  | fuel + 1, k, p, q, h :: hs, C :: f =>
      if C = clausulaCrua k p q h then
        comparaCasasPombo fuel k p q hs f
      else
        some .divergencia

/-- Percorre os pombos `p` de um `q` fixo, sem montar antecipadamente as
cláusulas dos blocos de casas. -/
def comparaPsPombo : ℕ → ℕ → ℕ → List ℕ → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, _, [], f => some (.avancou f)
  | fuel, k, q, p :: ps, f =>
      match comparaCasasPombo fuel k p q (casas k) f with
      | none => none
      | some .divergencia => some .divergencia
      | some (.avancou restante) => comparaPsPombo fuel k q ps restante

/-- Percorre os pombos `q`, mantendo os três níveis da estrutura original. -/
def comparaQsPombo : ℕ → ℕ → List ℕ → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, [], f => some (.avancou f)
  | fuel, k, q :: qs, f =>
      match comparaPsPombo fuel k q (List.range q) f with
      | none => none
      | some .divergencia => some .divergencia
      | some (.avancou restante) => comparaQsPombo fuel k qs restante

/-- Compara incrementalmente uma entrada com o BPHP de parâmetro `k`.
`some true` significa igualdade e consumo integral; `some false` significa
divergência ou sobra de entrada; `none` significa combustível esgotado. -/
def comparaPomboStreaming (fuel k : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaQsPombo fuel k (List.range (2 ^ k + 1)) f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))

/-- Correção local da travessia de casas: o prefixo consumido é exatamente o
bloco especificado pelas casas percorridas. -/
theorem comparaCasasPombo_sound {fuel k p q : ℕ} {hs : List (List Bool)}
    {f restante : FormulaCrua}
    (h : comparaCasasPombo fuel k p q hs f = some (.avancou restante)) :
    f = (hs.map fun h => clausulaCrua k p q h) ++ restante := by
  induction hs generalizing fuel f with
  | nil =>
      simp [comparaCasasPombo] at h ⊢
      exact h
  | cons hhead hs ih =>
      cases f with
      | nil => simp [comparaCasasPombo] at h
      | cons C f =>
          cases fuel with
          | zero => simp [comparaCasasPombo] at h
          | succ fuel =>
              by_cases hC : C = clausulaCrua k p q hhead
              · simp only [comparaCasasPombo, hC, if_true] at h
                have ht := ih h
                simp only [List.map_cons, List.cons_append]
                rw [hC, ht]
              · simp [comparaCasasPombo, hC] at h

/-- Correção da travessia dos pombos `p`, conectando-a a `List.flatMap` apenas
na especificação. -/
theorem comparaPsPombo_sound {fuel k q : ℕ} {ps : List ℕ} {f restante : FormulaCrua}
    (h : comparaPsPombo fuel k q ps f = some (.avancou restante)) :
    f = (ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ restante := by
  induction ps generalizing f with
  | nil =>
      simp [comparaPsPombo] at h ⊢
      exact h
  | cons p ps ih =>
      simp only [comparaPsPombo] at h
      cases hc : comparaCasasPombo fuel k p q (casas k) f with
      | none => simp [hc] at h
      | some resultado =>
          cases resultado with
          | divergencia => simp [hc] at h
          | avancou meio =>
              simp only [hc] at h
              have hp := comparaCasasPombo_sound hc
              have hps := ih h
              calc
                f = (casas k).map (fun h => clausulaCrua k p q h) ++ meio := hp
                _ = (casas k).map (fun h => clausulaCrua k p q h) ++
                    ((ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++
                      restante) := by rw [hps]
                _ = ((p :: ps).flatMap fun p =>
                    (casas k).map fun h => clausulaCrua k p q h) ++ restante := by
                      simp [List.append_assoc]

/-- Correção da travessia externa, cuja especificação é a estrutura aninhada de
`pomboCruo`. -/
theorem comparaQsPombo_sound {fuel k : ℕ} {qs : List ℕ} {f restante : FormulaCrua}
    (h : comparaQsPombo fuel k qs f = some (.avancou restante)) :
    f = (qs.flatMap fun q => (List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h) ++ restante := by
  induction qs generalizing f with
  | nil =>
      simp [comparaQsPombo] at h ⊢
      exact h
  | cons q qs ih =>
      simp only [comparaQsPombo] at h
      cases hp : comparaPsPombo fuel k q (List.range q) f with
      | none => simp [hp] at h
      | some resultado =>
          cases resultado with
          | divergencia => simp [hp] at h
          | avancou meio =>
              simp only [hp] at h
              have hq := comparaPsPombo_sound hp
              have hqs := ih h
              calc
                f = ((List.range q).flatMap fun p =>
                    (casas k).map fun h => clausulaCrua k p q h) ++ meio := hq
                _ = ((List.range q).flatMap fun p =>
                    (casas k).map fun h => clausulaCrua k p q h) ++
                    ((qs.flatMap fun q => (List.range q).flatMap fun p =>
                      (casas k).map fun h => clausulaCrua k p q h) ++ restante) := by
                        rw [hqs]
                _ = ((q :: qs).flatMap fun q => (List.range q).flatMap fun p =>
                    (casas k).map fun h => clausulaCrua k p q h) ++ restante := by
                      simp [List.append_assoc]

/-- Correção do comparador incremental: reconhecer com `some true` prova
igualdade literal com a fórmula canônica. -/
theorem comparaPomboStreaming_correcao {fuel k : ℕ} {f : FormulaCrua}
    (h : comparaPomboStreaming fuel k f = some true) : pomboCruo k = f := by
  unfold comparaPomboStreaming at h
  cases hq : comparaQsPombo fuel k (List.range (2 ^ k + 1)) f with
  | none => simp [hq] at h
  | some resultado =>
      cases resultado with
      | divergencia => simp [hq] at h
      | avancou restante =>
          simp only [hq, Option.some.injEq] at h
          have hr : restante = [] := of_decide_eq_true h
          have hf := comparaQsPombo_sound hq
          subst restante
          simpa [pomboCruo] using hf.symm

/-- Completude de um bloco de casas quando o combustível comporta todas as suas
comparações. -/
theorem comparaCasasPombo_completude (fuel k p q : ℕ) (hs : List (List Bool))
    (f : FormulaCrua) (hfuel : hs.length ≤ fuel) :
    comparaCasasPombo fuel k p q hs ((hs.map fun h => clausulaCrua k p q h) ++ f) =
      some (.avancou f) := by
  induction hs generalizing fuel f with
  | nil => simp [comparaCasasPombo]
  | cons hhead hs ih =>
      cases fuel with
      | zero => simp at hfuel
      | succ fuel =>
          simp only [List.map_cons, List.cons_append, comparaCasasPombo, if_true]
          apply ih
          simp only [List.length_cons, Nat.add_le_add_iff_right] at hfuel
          exact hfuel

/-- Completude da travessia de `p`, usando o mesmo limite em cada bloco de casas. -/
theorem comparaPsPombo_completude {fuel k q : ℕ}
    (hfuel : (casas k).length ≤ fuel) (ps : List ℕ) (f : FormulaCrua) :
    comparaPsPombo fuel k q ps
      ((ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ f) =
        some (.avancou f) := by
  induction ps generalizing f with
  | nil => simp [comparaPsPombo]
  | cons p ps ih =>
      simp only [List.flatMap_cons, List.append_assoc, comparaPsPombo]
      rw [comparaCasasPombo_completude fuel k p q (casas k) _ hfuel]
      exact ih f

/-- Completude da travessia externa para qualquer lista de controle `qs`. -/
theorem comparaQsPombo_completude {fuel k : ℕ}
    (hfuel : (casas k).length ≤ fuel) (qs : List ℕ) (f : FormulaCrua) :
    comparaQsPombo fuel k qs
      ((qs.flatMap fun q => (List.range q).flatMap fun p =>
        (casas k).map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := by
  induction qs generalizing f with
  | nil => simp [comparaQsPombo]
  | cons q qs ih =>
      simp only [List.flatMap_cons, List.append_assoc, comparaQsPombo]
      rw [comparaPsPombo_completude hfuel]
      exact ih f

/-- O número de casas é exatamente `2^k`. -/
theorem casas_length (k : ℕ) : (casas k).length = 2 ^ k := by
  induction k with
  | zero => rfl
  | succ k ih =>
      simp only [casas, List.length_append, List.length_map, ih, Nat.pow_succ]
      omega

/-- Casa de índice i, produzida diretamente pela divisão binária, sem listar as demais. -/
def casaNumerica : ℕ → ℕ → List Bool
  | 0, _ => []
  | k + 1, i =>
      if i < 2 ^ k then false :: casaNumerica k i
      else true :: casaNumerica k (i - 2 ^ k)

/-- A casa por índice tem exatamente k bits, mesmo para índice fora da faixa canônica. -/
theorem casaNumerica_length (k i : ℕ) : (casaNumerica k i).length = k := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
      by_cases hi : i < 2 ^ k <;> simp [casaNumerica, hi, ih]

/-- A faixa de 2^(k+1) índices é a justaposição das duas metades de tamanho 2^k. -/
theorem range_dobro (k : ℕ) :
    List.range (2 ^ (k + 1)) =
      List.range (2 ^ k) ++ (List.range (2 ^ k)).map (fun i => i + 2 ^ k) := by
  rw [Nat.pow_succ, Nat.mul_two, List.range_add]
  simp [Nat.add_comm]

/-- A enumeração por índice é exatamente a ordem recursiva original das casas. -/
theorem casas_eq_map_casaNumerica (k : ℕ) :
    casas k = (List.range (2 ^ k)).map (casaNumerica k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [range_dobro]
      simp only [casas, List.map_append, List.map_map]
      congr 1
      · rw [ih]
        simp only [List.map_map]
        apply List.map_congr_left
        intro i hi
        have hik : i < 2 ^ k := List.mem_range.mp hi
        simp [casaNumerica, hik]
      · rw [ih]
        simp only [List.map_map]
        apply List.map_congr_left
        intro i hi
        have hik : i < 2 ^ k := List.mem_range.mp hi
        have hnot : ¬ i + 2 ^ k < 2 ^ k := by omega
        simp [casaNumerica, hnot]

/-- Combustível canônico explícito: uma comparação por casa em cada bloco. -/
def fuelPomboStreaming (k : ℕ) : ℕ := 2 ^ k

/-- Completude canônica do comparador incremental, sem usar a fórmula gerada como
parte do algoritmo de comparação. -/
theorem comparaPomboStreaming_canonico (k : ℕ) :
    comparaPomboStreaming (fuelPomboStreaming k) k (pomboCruo k) = some true := by
  have h := comparaQsPombo_completude (k := k) (fuel := 2 ^ k)
    (by simp [casas_length]) (List.range (2 ^ k + 1)) []
  simp only [List.append_nil] at h
  unfold comparaPomboStreaming fuelPomboStreaming
  rw [show comparaQsPombo (2 ^ k) k (List.range (2 ^ k + 1)) (pomboCruo k) =
    some (.avancou []) by simpa [pomboCruo] using h]
  rfl

/-- Reconhecedor com combustível: o valor proposto `k` continua sendo lido da primeira
cláusula, mas a igualdade é verificada pela travessia incremental. -/
def reconhecePomboComFuel (fuel : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboStreaming fuel (candidatoK f) f

/-- Correção do reconhecedor com combustível. -/
theorem reconhecePomboComFuel_eq {fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboComFuel fuel f = some true) : pomboCruo (candidatoK f) = f :=
  comparaPomboStreaming_correcao h

/-- Completude canônica do reconhecedor com combustível explícito. -/
theorem reconhecePomboComFuel_canonico (k : ℕ) :
    reconhecePomboComFuel (fuelPomboStreaming k) (pomboCruo k) = some true := by
  simp [reconhecePomboComFuel, candidatoK_pomboCruo, comparaPomboStreaming_canonico]

/-- Uma entrada reconhecida com `some true` tem bit SAT falso. -/
theorem decideSAT_de_pombo_com_fuel {fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboComFuel fuel f = some true) : decideSAT f = false := by
  rw [← reconhecePomboComFuel_eq h]
  exact decideSAT_pomboCruo (candidatoK f)

/-!
## Medida aritmética da forma canônica

Estas identidades medem a fórmula e um envelope potencial de trabalho.  Elas não
alteram o comparador nem ligam esse envelope a um contador de execução da
recursão; em particular, não estabelecem uma implementação TM2.
-/

/-- O bloco associado a um `q` tem `q` pombos anteriores e `2^k` cláusulas por
pombo. -/
theorem blocoPs_length (k q : ℕ) :
    ((List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h).length = q * 2 ^ k := by
  simp [List.length_flatMap, casas_length, List.map_const', List.sum_replicate]

/-- O número exato de cláusulas do BPHP cru: a soma dos `q` multiplicada pelo
número de casas. -/
theorem pomboCruo_length (k : ℕ) :
    (pomboCruo k).length = (List.range (2 ^ k + 1)).sum * 2 ^ k := by
  have sum_map_mul (l : List ℕ) (c : ℕ) :
      (l.map fun a => a * c).sum = l.sum * c := by
    induction l with
    | nil => simp
    | cons a l ih => simp [ih, Nat.add_mul]
  simp [pomboCruo, List.length_flatMap, casas_length, sum_map_mul]

/-- Identidade triangular usada para controlar a soma dos índices `q`. -/
theorem dois_sum_range_add (m : ℕ) : 2 * (List.range m).sum + m = m ^ 2 := by
  induction m with
  | zero => rfl
  | succ m ih =>
      simp only [List.range_succ, List.sum_append, List.sum_singleton]
      nlinarith

/-- Se todas as cláusulas têm o mesmo comprimento, achatar multiplica esse
comprimento pelo número de cláusulas. -/
theorem flatten_length_uniforme (f : FormulaCrua) (n : ℕ)
    (h : ∀ C ∈ f, C.length = n) : f.flatten.length = f.length * n := by
  induction f with
  | nil => simp
  | cons C f ih =>
      have hC : C.length = n := h C (by simp)
      have hf : ∀ D ∈ f, D.length = n := by
        intro D hD
        exact h D (by simp [hD])
      simp [List.flatten_cons, hC, ih hf, Nat.add_mul, Nat.add_comm]

/-- O número exato de literais do BPHP cru. -/
theorem pomboCruo_flatten_length (k : ℕ) :
    (pomboCruo k).flatten.length = (pomboCruo k).length * (2 * k) := by
  apply flatten_length_uniforme
  intro C hC
  exact clausulaCrua_mem_length hC

/-- O número de cláusulas já está limitado pelo tamanho da fita codificada. -/
theorem pomboCruo_length_le_fita (k : ℕ) :
    (pomboCruo k).length ≤ (codificaSoFormula (pomboCruo k)).length := by
  have hfita := TGLExt.PonteCookLevin.o_comprimento_da_fita_da_formula (pomboCruo k)
  have henc : (codificaSoFormula (pomboCruo k)).length =
      (codificaFormula (pomboCruo k)).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  omega

/-- O número total de literais também está limitado pela fita codificada. -/
theorem pomboCruo_flatten_le_fita (k : ℕ) :
    (pomboCruo k).flatten.length ≤ (codificaSoFormula (pomboCruo k)).length := by
  have hfita := TGLExt.PonteCookLevin.o_comprimento_da_fita_da_formula (pomboCruo k)
  have henc : (codificaSoFormula (pomboCruo k)).length =
      (codificaFormula (pomboCruo k)).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  omega

/-- O número de casas é limitado pela fita: a soma triangular em
`pomboCruo_length` contém pelo menos uma unidade. -/
theorem casas_length_le_fita (k : ℕ) :
    2 ^ k ≤ (codificaSoFormula (pomboCruo k)).length := by
  have hpow : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hsquare : 0 < (2 ^ k) ^ 2 := Nat.pow_pos hpow
  have hsum : 1 ≤ (List.range (2 ^ k + 1)).sum := by
    have hid := dois_sum_range_add (2 ^ k + 1)
    nlinarith
  have hmul : 2 ^ k ≤ (List.range (2 ^ k + 1)).sum * 2 ^ k := by
    calc
      2 ^ k = 1 * 2 ^ k := by simp
      _ ≤ (List.range (2 ^ k + 1)).sum * 2 ^ k := Nat.mul_le_mul_right _ hsum
  rw [← pomboCruo_length k] at hmul
  exact hmul.trans (pomboCruo_length_le_fita k)

/-- O combustível canônico `2^k` é limitado pela fita da entrada. -/
theorem fuelPomboStreaming_le_fita (k : ℕ) :
    fuelPomboStreaming k ≤ (codificaSoFormula (pomboCruo k)).length := by
  simpa [fuelPomboStreaming] using casas_length_le_fita k

/-- Envelope aritmético parcial: literais que podem ser comparados e uma parcela
para o laço exterior.  Isoladamente, não inclui as chamadas de células e de `p`
nem é um contador da recursão; a extensão global abaixo cobra essas parcelas. -/
def trabalhoPomboStreaming (k : ℕ) : ℕ :=
  (pomboCruo k).length * (2 * k) + (2 ^ k + 1)

/-- O envelope de trabalho canônico é no máximo quadrático no tamanho da fita. -/
theorem trabalhoPomboStreaming_le_fita_quadrado (k : ℕ) :
    trabalhoPomboStreaming k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        2 * (codificaSoFormula (pomboCruo k)).length + 1 := by
  have hflat := pomboCruo_flatten_le_fita k
  rw [pomboCruo_flatten_length k] at hflat
  have hcasas := casas_length_le_fita k
  unfold trabalhoPomboStreaming
  calc
    (pomboCruo k).length * (2 * k) + (2 ^ k + 1) ≤
        (codificaSoFormula (pomboCruo k)).length +
          ((codificaSoFormula (pomboCruo k)).length + 1) :=
      Nat.add_le_add hflat (Nat.add_le_add_right hcasas 1)
    _ ≤ (codificaSoFormula (pomboCruo k)).length ^ 2 +
          2 * (codificaSoFormula (pomboCruo k)).length + 1 := by
      nlinarith [Nat.zero_le ((codificaSoFormula (pomboCruo k)).length ^ 2)]

/-!
## Execução com orçamento global

As funções globais cobram uma unidade por chamada não vazia de `q`, `p` ou casa e
`2*k` unidades adicionais pela cláusula comparada.  Após um bloco ser aceito, sua
continuação recebe o orçamento anterior menos o custo exato desse bloco.  Toda
chamada recursiva diminui estritamente `global`, que é a medida de terminação.

A cobrança representa chamadas e células/literais comparados, não todos os passos
elementares da máquina, alocações ou o custo da igualdade de listas.  `none`
continua separado de reconhecimento e agora também cobre o orçamento global.
-/

/-- Custo de uma chamada não vazia de casa e de sua cláusula. -/
def custoCelulaPomboGlobal (k : ℕ) : ℕ := 1 + 2 * k

/-- Custo exato de um bloco de casas aceito. -/
def custoCasasPomboGlobal (k : ℕ) : ℕ :=
  (casas k).length * custoCelulaPomboGlobal k

/-- Custo exato das chamadas de `p` e de seus blocos de casas para um `q`. -/
def custoPsPomboGlobal (k q : ℕ) : ℕ :=
  q * (1 + custoCasasPomboGlobal k)

/-- Orçamento global exato suficiente para aceitar a forma canônica. -/
def orcamentoPomboStreaming (k : ℕ) : ℕ :=
  (List.range (2 ^ k + 1)).sum * (1 + custoCasasPomboGlobal k) + (2 ^ k + 1)

/-- Travessia de casas com orçamento global estritamente decrescente. -/
def comparaCasasPomboGlobal (global fuel k p q : ℕ) (hs : List (List Bool))
    (f : FormulaCrua) : Option ResultadoComparacaoPombo :=
  match hs, f with
  | [], f => some (.avancou f)
  | _ :: _, [] => some .divergencia
  | h :: hs, C :: f =>
      if _hg : global < custoCelulaPomboGlobal k then
        none
      else
        match fuel with
        | 0 => none
        | fuel + 1 =>
            if C = clausulaCrua k p q h then
              comparaCasasPomboGlobal (global - custoCelulaPomboGlobal k)
                fuel k p q hs f
            else
              some .divergencia
termination_by global
decreasing_by
  simp_wf
  simp only [custoCelulaPomboGlobal] at *
  omega

/-- Travessia de `p`: após aceitar as casas, desconta seu custo exato antes de
continuar no próximo `p`. -/
def comparaPsPomboGlobal (global fuel k q : ℕ) (ps : List ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  match ps with
  | [] => some (.avancou f)
  | p :: ps =>
      match global with
      | 0 => none
      | g + 1 =>
          match comparaCasasPomboGlobal g fuel k p q (casas k) f with
          | none => none
          | some .divergencia => some .divergencia
          | some (.avancou restante) =>
              comparaPsPomboGlobal (g - custoCasasPomboGlobal k) fuel k q ps restante
termination_by global
decreasing_by simp_wf

/-- Travessia externa de `q`, também descontando o bloco aceito antes da
continuação. -/
def comparaQsPomboGlobal (global fuel k : ℕ) (qs : List ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  match qs with
  | [] => some (.avancou f)
  | q :: qs =>
      match global with
      | 0 => none
      | g + 1 =>
          match comparaPsPomboGlobal g fuel k q (List.range q) f with
          | none => none
          | some .divergencia => some .divergencia
          | some (.avancou restante) =>
              comparaQsPomboGlobal (g - custoPsPomboGlobal k q) fuel k qs restante
termination_by global
decreasing_by simp_wf

/-- Comparador com orçamento global e combustível local, sem alterar o comparador
original. -/
def comparaPomboStreamingGlobal (global fuel k : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaQsPomboGlobal global fuel k (List.range (2 ^ k + 1)) f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))

/-- Um aceite global de casas é também um aceite do comparador local. -/
theorem comparaCasasPomboGlobal_para_local {global fuel k p q : ℕ}
    {hs : List (List Bool)} {f restante : FormulaCrua}
    (h : comparaCasasPomboGlobal global fuel k p q hs f = some (.avancou restante)) :
    comparaCasasPombo fuel k p q hs f = some (.avancou restante) := by
  induction hs generalizing global fuel f with
  | nil =>
      rw [comparaCasasPomboGlobal.eq_def] at h
      simpa [comparaCasasPombo] using h
  | cons hhead hs ih =>
      cases f with
      | nil =>
          rw [comparaCasasPomboGlobal.eq_def] at h
          simp at h
      | cons C f =>
          rw [comparaCasasPomboGlobal.eq_def] at h
          by_cases hg : global < custoCelulaPomboGlobal k
          · simp [hg] at h
          · cases fuel with
            | zero => simp [hg] at h
            | succ fuel =>
                by_cases hC : C = clausulaCrua k p q hhead
                · simp [hg, hC] at h
                  have ht := ih h
                  simpa [comparaCasasPombo, hC] using ht
                · simp [hg, hC] at h

/-- Um aceite global da travessia de `p` transporta para a versão local. -/
theorem comparaPsPomboGlobal_para_local {global fuel k q : ℕ} {ps : List ℕ}
    {f restante : FormulaCrua}
    (h : comparaPsPomboGlobal global fuel k q ps f = some (.avancou restante)) :
    comparaPsPombo fuel k q ps f = some (.avancou restante) := by
  induction ps generalizing global f with
  | nil =>
      rw [comparaPsPomboGlobal.eq_def] at h
      simpa [comparaPsPombo] using h
  | cons p ps ih =>
      cases global with
      | zero =>
          rw [comparaPsPomboGlobal.eq_def] at h
          simp at h
      | succ g =>
          rw [comparaPsPomboGlobal.eq_def] at h
          cases hc : comparaCasasPomboGlobal g fuel k p q (casas k) f with
          | none => simp [hc] at h
          | some resultado =>
              cases resultado with
              | divergencia => simp [hc] at h
              | avancou meio =>
                  simp only [hc] at h
                  have hcLocal := comparaCasasPomboGlobal_para_local hc
                  have ht := ih h
                  simp [comparaPsPombo, hcLocal, ht]

/-- Um aceite global da travessia externa transporta para a versão local. -/
theorem comparaQsPomboGlobal_para_local {global fuel k : ℕ} {qs : List ℕ}
    {f restante : FormulaCrua}
    (h : comparaQsPomboGlobal global fuel k qs f = some (.avancou restante)) :
    comparaQsPombo fuel k qs f = some (.avancou restante) := by
  induction qs generalizing global f with
  | nil =>
      rw [comparaQsPomboGlobal.eq_def] at h
      simpa [comparaQsPombo] using h
  | cons q qs ih =>
      cases global with
      | zero =>
          rw [comparaQsPomboGlobal.eq_def] at h
          simp at h
      | succ g =>
          rw [comparaQsPomboGlobal.eq_def] at h
          cases hp : comparaPsPomboGlobal g fuel k q (List.range q) f with
          | none => simp [hp] at h
          | some resultado =>
              cases resultado with
              | divergencia => simp [hp] at h
              | avancou meio =>
                  simp only [hp] at h
                  have hpLocal := comparaPsPomboGlobal_para_local hp
                  have ht := ih h
                  simp [comparaQsPombo, hpLocal, ht]

/-- Correção pública do comparador com orçamento global. -/
theorem comparaPomboStreamingGlobal_correcao {global fuel k : ℕ} {f : FormulaCrua}
    (h : comparaPomboStreamingGlobal global fuel k f = some true) : pomboCruo k = f := by
  unfold comparaPomboStreamingGlobal at h
  cases hq : comparaQsPomboGlobal global fuel k (List.range (2 ^ k + 1)) f with
  | none => simp [hq] at h
  | some resultado =>
      cases resultado with
      | divergencia => simp [hq] at h
      | avancou restante =>
          simp only [hq, Option.some.injEq] at h
          have hr : restante = [] := of_decide_eq_true h
          have hlocal := comparaQsPomboGlobal_para_local hq
          subst restante
          apply comparaPomboStreaming_correcao (fuel := fuel)
          simp [comparaPomboStreaming, hlocal]

/-- Completude de casas com orçamento suficiente para todas as células do bloco. -/
theorem comparaCasasPomboGlobal_completude (global fuel k p q : ℕ)
    (hs : List (List Bool)) (f : FormulaCrua) (hfuel : hs.length ≤ fuel)
    (hglobal : hs.length * custoCelulaPomboGlobal k ≤ global) :
    comparaCasasPomboGlobal global fuel k p q hs
      ((hs.map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := by
  induction hs generalizing global fuel f with
  | nil =>
      rw [comparaCasasPomboGlobal.eq_def]
      rfl
  | cons hhead hs ih =>
      simp only [List.length_cons] at hfuel hglobal
      cases fuel with
      | zero => simp at hfuel
      | succ fuel =>
          have hc : custoCelulaPomboGlobal k ≤ global := by
            nlinarith [hglobal]
          have hg : ¬ global < custoCelulaPomboGlobal k := by omega
          have hrec : hs.length * custoCelulaPomboGlobal k ≤
              global - custoCelulaPomboGlobal k := by
            have hsub := Nat.sub_add_cancel hc
            nlinarith [hglobal, hsub]
          simp only [Nat.add_le_add_iff_right] at hfuel
          simp only [List.map_cons, List.cons_append]
          rw [comparaCasasPomboGlobal.eq_def]
          simp [hg]
          exact ih (global - custoCelulaPomboGlobal k) fuel f hfuel hrec

/-- Completude de `p` descontando cada bloco de casas antes da continuação. -/
theorem comparaPsPomboGlobal_completude (global fuel k q : ℕ)
    (hfuel : (casas k).length ≤ fuel) (ps : List ℕ) (f : FormulaCrua)
    (hglobal : ps.length * (1 + custoCasasPomboGlobal k) ≤ global) :
    comparaPsPomboGlobal global fuel k q ps
      ((ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ f) =
        some (.avancou f) := by
  induction ps generalizing global f with
  | nil =>
      rw [comparaPsPomboGlobal.eq_def]
      rfl
  | cons p ps ih =>
      simp only [List.length_cons] at hglobal
      cases global with
      | zero => nlinarith [hglobal]
      | succ g =>
          have hc : custoCasasPomboGlobal k ≤ g := by
            nlinarith [hglobal]
          have hrec : ps.length * (1 + custoCasasPomboGlobal k) ≤
              g - custoCasasPomboGlobal k := by
            have hsub := Nat.sub_add_cancel hc
            nlinarith [hglobal, hsub]
          simp only [List.flatMap_cons, List.append_assoc]
          rw [comparaPsPomboGlobal.eq_def]
          simp only
          rw [comparaCasasPomboGlobal_completude g fuel k p q (casas k) _ hfuel hc]
          exact ih (g - custoCasasPomboGlobal k) f hrec

/-- Completude externa: além dos blocos `p`, o orçamento inclui uma chamada por
cada `q`. -/
theorem comparaQsPomboGlobal_completude (global fuel k : ℕ)
    (hfuel : (casas k).length ≤ fuel) (qs : List ℕ) (f : FormulaCrua)
    (hglobal : qs.length + (qs.map fun q => custoPsPomboGlobal k q).sum ≤ global) :
    comparaQsPomboGlobal global fuel k qs
      ((qs.flatMap fun q => (List.range q).flatMap fun p =>
        (casas k).map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := by
  induction qs generalizing global f with
  | nil =>
      rw [comparaQsPomboGlobal.eq_def]
      rfl
  | cons q qs ih =>
      simp only [List.length_cons, List.map_cons, List.sum_cons] at hglobal
      cases global with
      | zero => omega
      | succ g =>
          have hc : custoPsPomboGlobal k q ≤ g := by
            omega
          have hrec : qs.length + (qs.map fun q => custoPsPomboGlobal k q).sum ≤
              g - custoPsPomboGlobal k q := by
            omega
          have hcasas : (List.range q).length * (1 + custoCasasPomboGlobal k) ≤ g := by
            simpa [custoPsPomboGlobal] using hc
          simp only [List.flatMap_cons, List.append_assoc]
          rw [comparaQsPomboGlobal.eq_def]
          simp only
          rw [comparaPsPomboGlobal_completude g fuel k q hfuel (List.range q) _ hcasas]
          exact ih (g - custoPsPomboGlobal k q) f hrec

/-- Completude canônica com o orçamento global explícito e o fuel local `2^k`. -/
theorem comparaPomboStreamingGlobal_canonico (k : ℕ) :
    comparaPomboStreamingGlobal (orcamentoPomboStreaming k) (fuelPomboStreaming k)
      k (pomboCruo k) = some true := by
  have sum_map_mul (l : List ℕ) (c : ℕ) :
      (l.map fun a => a * c).sum = l.sum * c := by
    induction l with
    | nil => simp
    | cons a l ih => simp [ih, Nat.add_mul]
  have hmap : ((List.range (2 ^ k + 1)).map fun q => custoPsPomboGlobal k q).sum =
      (List.range (2 ^ k + 1)).sum * (1 + custoCasasPomboGlobal k) := by
    simpa [custoPsPomboGlobal] using
      sum_map_mul (List.range (2 ^ k + 1)) (1 + custoCasasPomboGlobal k)
  have hglobal : (List.range (2 ^ k + 1)).length +
      ((List.range (2 ^ k + 1)).map fun q => custoPsPomboGlobal k q).sum ≤
        orcamentoPomboStreaming k := by
    rw [List.length_range, hmap]
    simp [orcamentoPomboStreaming, Nat.add_comm]
  have h := comparaQsPomboGlobal_completude (orcamentoPomboStreaming k) (2 ^ k) k
    (by simp [casas_length]) (List.range (2 ^ k + 1)) [] hglobal
  simp only [List.append_nil] at h
  unfold comparaPomboStreamingGlobal fuelPomboStreaming
  rw [show comparaQsPomboGlobal (orcamentoPomboStreaming k) (2 ^ k) k
    (List.range (2 ^ k + 1)) (pomboCruo k) = some (.avancou []) by
      simpa [pomboCruo] using h]
  rfl

/-- A soma dos índices `q` também é limitada pela fita canônica. -/
theorem sum_range_le_fita_pomboCruo (k : ℕ) :
    (List.range (2 ^ k + 1)).sum ≤ (codificaSoFormula (pomboCruo k)).length := by
  have hlength := pomboCruo_length_le_fita k
  rw [pomboCruo_length k] at hlength
  have hpow : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hmul : (List.range (2 ^ k + 1)).sum ≤
      (List.range (2 ^ k + 1)).sum * 2 ^ k := by
    calc
      (List.range (2 ^ k + 1)).sum = (List.range (2 ^ k + 1)).sum * 1 := by simp
      _ ≤ (List.range (2 ^ k + 1)).sum * 2 ^ k := Nat.mul_le_mul_left _ hpow
  exact hmul.trans hlength

/-- O orçamento global acrescenta ao envelope antigo as chamadas de células e de
`p`: exatamente `|pomboCruo k| + S`. -/
theorem orcamentoPomboStreaming_eq_trabalho (k : ℕ) :
    orcamentoPomboStreaming k = trabalhoPomboStreaming k +
      ((pomboCruo k).length + (List.range (2 ^ k + 1)).sum) := by
  unfold orcamentoPomboStreaming trabalhoPomboStreaming custoCasasPomboGlobal
    custoCelulaPomboGlobal
  rw [pomboCruo_length, casas_length]
  ring

/-- O orçamento cobrado pela execução canônica tem cota quadrática explícita na
fita.  Isto não o identifica com todos os passos elementares de uma máquina. -/
theorem orcamentoPomboStreaming_le_fita_quadrado (k : ℕ) :
    orcamentoPomboStreaming k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        4 * (codificaSoFormula (pomboCruo k)).length + 1 := by
  rw [orcamentoPomboStreaming_eq_trabalho]
  have ht := trabalhoPomboStreaming_le_fita_quadrado k
  have hl := pomboCruo_length_le_fita k
  have hs := sum_range_le_fita_pomboCruo k
  nlinarith

/-- Reconhecedor global usando o valor proposto lido da primeira cláusula. -/
def reconhecePomboGlobal (global fuel : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboStreamingGlobal global fuel (candidatoK f) f

/-- Correção do reconhecedor global. -/
theorem reconhecePomboGlobal_eq {global fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboGlobal global fuel f = some true) : pomboCruo (candidatoK f) = f :=
  comparaPomboStreamingGlobal_correcao h

/-- Completude canônica do reconhecedor global. -/
theorem reconhecePomboGlobal_canonico (k : ℕ) :
    reconhecePomboGlobal (orcamentoPomboStreaming k) (fuelPomboStreaming k)
      (pomboCruo k) = some true := by
  simp [reconhecePomboGlobal, candidatoK_pomboCruo, comparaPomboStreamingGlobal_canonico]

/-- Uma entrada reconhecida pelo comparador global tem bit SAT falso. -/
theorem decideSAT_de_pombo_global {global fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboGlobal global fuel f = some true) : decideSAT f = false := by
  rw [← reconhecePomboGlobal_eq h]
  exact decideSAT_pomboCruo (candidatoK f)

/-!
## Travessia por estado numérico

A execução abaixo não constrói listas de controle: usa apenas `(q,p,i)` e chama
`casaNumerica` na célula atual.  As listas `celulas*Numericas` são especificação
para as provas, não entradas nem resultados da travessia.  Cada célula cobra
`1 + 2*k`; isso contabiliza chamadas/células, não todos os passos elementares ou
um tempo de TM2.
-/

/-- Próximo estado lexicográfico `(q,p,i)`, sem listas de controle. -/
def proximoEstadoPomboNumerico (k q p i : ℕ) : ℕ × ℕ × ℕ :=
  if i + 1 < 2 ^ k then
    (q, p, i + 1)
  else if p + 1 < q then
    (q, p + 1, 0)
  else
    (q + 1, 0, 0)

/-- Invariante dos estados alcançáveis a partir de `(1,0,0)`. -/
def EstadoPomboNumericoValido (k q p i : ℕ) : Prop :=
  q ≤ 2 ^ k + 1 ∧ p < q ∧ i < 2 ^ k

/-- Comparador interno por estado numérico.  Somente a cláusula da célula atual é
construída; `none` significa orçamento insuficiente. -/
def comparaPomboNumericoEstado (global k q p i : ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  if 2 ^ k + 1 ≤ q then
    some (.avancou f)
  else
    match f with
    | [] => some .divergencia
    | C :: f =>
        if _hg : global < custoCelulaPomboGlobal k then
          none
        else if C = clausulaCrua k p q (casaNumerica k i) then
          let e := proximoEstadoPomboNumerico k q p i
          comparaPomboNumericoEstado (global - custoCelulaPomboGlobal k)
            k e.1 e.2.1 e.2.2 f
        else
          some .divergencia
termination_by global
decreasing_by
  simp_wf
  simp only [custoCelulaPomboGlobal] at *
  omega

/-- Comparador numérico público; o reconhecimento final exige entrada vazia. -/
def comparaPomboNumerico (global k q p i : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaPomboNumericoEstado global k q p i f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))

/-- Soma triangular por fórmula aritmética, sem alocar a lista de índices. -/
def somaIndicesPombo (k : ℕ) : ℕ := (2 ^ k + 1) * 2 ^ k / 2

/-- Orçamento numérico: uma cobrança `1+2*k` para cada uma das `S*2^k` células. -/
def orcamentoPomboNumerico (k : ℕ) : ℕ :=
  somaIndicesPombo k * 2 ^ k * custoCelulaPomboGlobal k

/-- Especificação das células de uma lista de índices de casas. -/
def celulasCasasNumericas (k p q : ℕ) (is : List ℕ) : FormulaCrua :=
  is.map fun j => clausulaCrua k p q (casaNumerica k j)

/-- Especificação de uma lista de pombos `p` para um `q`. -/
def celulasPsNumericas (k q : ℕ) (ps : List ℕ) : FormulaCrua :=
  ps.flatMap fun p => celulasCasasNumericas k p q (List.range (2 ^ k))

/-- Especificação de uma lista de pombos `q`. -/
def celulasQsNumericas (k : ℕ) (qs : List ℕ) : FormulaCrua :=
  qs.flatMap fun q => celulasPsNumericas k q (List.range q)

/-- Sufixo especificado por um estado numérico: casas restantes, depois os demais
`p` de `q`, depois todos os `q` subsequentes. -/
def celulasPomboEstado (k q p i : ℕ) : FormulaCrua :=
  if 2 ^ k + 1 ≤ q then
    []
  else
    celulasCasasNumericas k p q (List.range' i (2 ^ k - i)) ++
      celulasPsNumericas k q (List.range' (p + 1) (q - (p + 1))) ++
      celulasQsNumericas k (List.range' (q + 1) (2 ^ k + 1 - (q + 1)))

/-- A fórmula fechada da soma triangular coincide com a soma de `List.range`. -/
theorem somaIndicesPombo_eq_sum (k : ℕ) :
    somaIndicesPombo k = (List.range (2 ^ k + 1)).sum := by
  have hid := dois_sum_range_add (2 ^ k + 1)
  have heq : 2 * (List.range (2 ^ k + 1)).sum = (2 ^ k + 1) * 2 ^ k := by
    nlinarith
  unfold somaIndicesPombo
  rw [← heq]
  simp

/-- A especificação numérica de todos os `q` é a fórmula original. -/
theorem celulasQsNumericas_range (k : ℕ) :
    celulasQsNumericas k (List.range (2 ^ k + 1)) = pomboCruo k := by
  simp [celulasQsNumericas, celulasPsNumericas, celulasCasasNumericas, pomboCruo,
    casas_eq_map_casaNumerica, List.map_map, Function.comp_def]

/-- O estado inicial `(1,0,0)` satisfaz a invariante. -/
theorem estadoPomboNumericoValido_inicial (k : ℕ) :
    EstadoPomboNumericoValido k 1 0 0 := by
  have hpow : 0 < 2 ^ k := Nat.pow_pos (by omega)
  unfold EstadoPomboNumericoValido
  omega

/-- O próximo estado preserva a invariante quando ainda há uma célula em `q`. -/
theorem proximoEstadoPomboNumerico_valido {k q p i : ℕ}
    (h : EstadoPomboNumericoValido k q p i) (hq : q < 2 ^ k + 1) :
    EstadoPomboNumericoValido k (proximoEstadoPomboNumerico k q p i).1
      (proximoEstadoPomboNumerico k q p i).2.1
      (proximoEstadoPomboNumerico k q p i).2.2 := by
  rcases h with ⟨hqmax, hp, hi⟩
  have hpow : 0 < 2 ^ k := Nat.pow_pos (by omega)
  by_cases hin : i + 1 < 2 ^ k
  · simpa [proximoEstadoPomboNumerico, hin, EstadoPomboNumericoValido] using
      And.intro hqmax (And.intro hp hin)
  · by_cases hpn : p + 1 < q
    · simpa [proximoEstadoPomboNumerico, hin, hpn, EstadoPomboNumericoValido] using
        And.intro hqmax (And.intro hpn hpow)
    · simp [proximoEstadoPomboNumerico, hin, hpn, EstadoPomboNumericoValido]
      omega

/-- O sufixo do estado inicial é toda a fórmula canônica. -/
theorem celulasPomboEstado_inicial (k : ℕ) :
    celulasPomboEstado k 1 0 0 = pomboCruo k := by
  have hpow : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hq : ¬ 2 ^ k + 1 ≤ 1 := by omega
  have hrange : List.range (2 ^ k + 1) =
      0 :: 1 :: List.range' 2 (2 ^ k + 1 - 2) := by
    rw [List.range_eq_range']
    conv_lhs => rw [show 2 ^ k + 1 = (2 ^ k + 1 - 2) + 1 + 1 by omega]
    rw [List.range'_succ, List.range'_succ]
  have hspec : celulasPomboEstado k 1 0 0 =
      celulasQsNumericas k (List.range (2 ^ k + 1)) := by
    unfold celulasPomboEstado
    simp only [hq, if_false]
    rw [show List.range' 0 (2 ^ k - 0) = List.range (2 ^ k) by
      simp [List.range_eq_range']]
    rw [hrange]
    simp [celulasQsNumericas, celulasPsNumericas, celulasCasasNumericas]
  exact hspec.trans (celulasQsNumericas_range k)

/-- Um passo numérico consome exatamente a cabeça do sufixo especificado. -/
theorem celulasPomboEstado_transicao {k q p i : ℕ}
    (hq : q < 2 ^ k + 1) (hp : p < q) (hi : i < 2 ^ k) :
    celulasPomboEstado k q p i = clausulaCrua k p q (casaNumerica k i) ::
      celulasPomboEstado k (proximoEstadoPomboNumerico k q p i).1
        (proximoEstadoPomboNumerico k q p i).2.1
        (proximoEstadoPomboNumerico k q p i).2.2 := by
  have hqnot : ¬ 2 ^ k + 1 ≤ q := by omega
  by_cases hin : i + 1 < 2 ^ k
  · simp only [proximoEstadoPomboNumerico, hin, if_true]
    have hlen : 2 ^ k - i = (2 ^ k - (i + 1)) + 1 := by omega
    simp only [celulasPomboEstado, hqnot, if_false]
    rw [hlen, List.range'_succ]
    simp [celulasCasasNumericas, List.append_assoc]
  · have hlast : 2 ^ k - i = 1 := by omega
    by_cases hpn : p + 1 < q
    · simp only [proximoEstadoPomboNumerico, hin, if_false, hpn, if_true]
      have hlen : q - (p + 1) = (q - (p + 1 + 1)) + 1 := by omega
      have hfull : List.range' 0 (2 ^ k - 0) = List.range (2 ^ k) := by
        simp [List.range_eq_range']
      simp only [celulasPomboEstado, hqnot, if_false]
      rw [hlast, hfull]
      simp only [List.range'_one]
      rw [hlen, List.range'_succ]
      simp [celulasCasasNumericas, celulasPsNumericas, List.append_assoc]
    · have hpq : p + 1 = q := by omega
      by_cases hqt : 2 ^ k + 1 ≤ q + 1
      · simp only [proximoEstadoPomboNumerico, hin, if_false, hpn]
        have hB : q - (p + 1) = 0 := by omega
        have hC : 2 ^ k + 1 - (q + 1) = 0 := by omega
        simp only [celulasPomboEstado, hqnot, hqt, if_false, if_true]
        rw [hlast, hB, hC]
        simp [celulasCasasNumericas, celulasPsNumericas, celulasQsNumericas]
      · have hq1not : ¬ 2 ^ k + 1 ≤ q + 1 := by omega
        simp only [proximoEstadoPomboNumerico, hin, if_false, hpn]
        have hB : q - (p + 1) = 0 := by omega
        have hnextB : q + 1 - (0 + 1) = q := by omega
        have hlen : 2 ^ k + 1 - (q + 1) =
            (2 ^ k + 1 - (q + 1 + 1)) + 1 := by omega
        have hfull : List.range' 0 (2 ^ k - 0) = List.range (2 ^ k) := by
          simp [List.range_eq_range']
        have hrange : List.range (q + 1) = 0 :: List.range' 1 q := by
          rw [List.range_eq_range']
          conv_lhs => rw [show q + 1 = q + 1 by rfl]
          rw [List.range'_succ]
        simp only [celulasPomboEstado, hqnot, hq1not, if_false]
        rw [hlast, hB, hnextB, hfull]
        simp only [List.range'_one]
        rw [hlen, List.range'_succ]
        simp only [celulasQsNumericas, List.flatMap_cons]
        rw [hrange]
        simp [celulasCasasNumericas, celulasPsNumericas, List.append_assoc]

/-- Correção de um estado válido: o aceite consome exatamente o sufixo que o
estado numérico especifica. -/
theorem comparaPomboNumericoEstado_sound {global k q p i : ℕ} {f restante : FormulaCrua}
    (hvalid : EstadoPomboNumericoValido k q p i)
    (h : comparaPomboNumericoEstado global k q p i f = some (.avancou restante)) :
    f = celulasPomboEstado k q p i ++ restante := by
  induction global using Nat.strong_induction_on generalizing q p i f with
  | h g ih =>
      by_cases hq : 2 ^ k + 1 ≤ q
      · rw [comparaPomboNumericoEstado.eq_def] at h
        simp [hq] at h
        simpa [celulasPomboEstado, hq] using h
      · have hqlt : q < 2 ^ k + 1 := by omega
        have hnextValid := proximoEstadoPomboNumerico_valido hvalid hqlt
        have htrans := celulasPomboEstado_transicao hqlt hvalid.2.1 hvalid.2.2
        cases f with
        | nil =>
            rw [comparaPomboNumericoEstado.eq_def] at h
            simp [hq] at h
        | cons C f =>
            rw [comparaPomboNumericoEstado.eq_def] at h
            by_cases hg : g < custoCelulaPomboGlobal k
            · simp [hq, hg] at h
            · by_cases hC : C = clausulaCrua k p q (casaNumerica k i)
              · simp [hq, hg, hC] at h
                have hlt : g - custoCelulaPomboGlobal k < g := by
                  have hc : custoCelulaPomboGlobal k ≤ g := by omega
                  have hpos : 0 < custoCelulaPomboGlobal k := by
                    simp [custoCelulaPomboGlobal]
                  omega
                have hnext := ih (g - custoCelulaPomboGlobal k) hlt hnextValid h
                rw [htrans]
                simp only [List.cons_append]
                rw [hC, hnext]
              · simp [hq, hg, hC] at h

/-- Correção pública: um aceite a partir de `(1,0,0)` prova igualdade literal com
`pomboCruo k`. -/
theorem comparaPomboNumerico_correcao {global k : ℕ} {f : FormulaCrua}
    (h : comparaPomboNumerico global k 1 0 0 f = some true) : pomboCruo k = f := by
  unfold comparaPomboNumerico at h
  cases hr : comparaPomboNumericoEstado global k 1 0 0 f with
  | none => simp [hr] at h
  | some resultado =>
      cases resultado with
      | divergencia => simp [hr] at h
      | avancou restante =>
          simp only [hr, Option.some.injEq] at h
          have hr0 : restante = [] := of_decide_eq_true h
          have hs := comparaPomboNumericoEstado_sound
            (estadoPomboNumericoValido_inicial k) hr
          subst restante
          rw [celulasPomboEstado_inicial] at hs
          simpa using hs.symm

/-- Completude de um estado válido com uma unidade de orçamento por chamada e
`2*k` por cláusula restante. -/
theorem comparaPomboNumericoEstado_completude (global k q p i : ℕ)
    (hvalid : EstadoPomboNumericoValido k q p i) (f : FormulaCrua)
    (hglobal : (celulasPomboEstado k q p i).length * custoCelulaPomboGlobal k ≤ global) :
    comparaPomboNumericoEstado global k q p i (celulasPomboEstado k q p i ++ f) =
      some (.avancou f) := by
  induction global using Nat.strong_induction_on generalizing q p i f with
  | h g ih =>
      by_cases hq : 2 ^ k + 1 ≤ q
      · rw [comparaPomboNumericoEstado.eq_def]
        simp [hq, celulasPomboEstado]
      · have hqlt : q < 2 ^ k + 1 := by omega
        have hnextValid := proximoEstadoPomboNumerico_valido hvalid hqlt
        have htrans := celulasPomboEstado_transicao hqlt hvalid.2.1 hvalid.2.2
        rw [htrans] at hglobal
        simp only [List.length_cons] at hglobal
        have hc : custoCelulaPomboGlobal k ≤ g := by
          nlinarith [hglobal]
        have hrec : (celulasPomboEstado k (proximoEstadoPomboNumerico k q p i).1
            (proximoEstadoPomboNumerico k q p i).2.1
            (proximoEstadoPomboNumerico k q p i).2.2).length *
            custoCelulaPomboGlobal k ≤ g - custoCelulaPomboGlobal k := by
          have hsub := Nat.sub_add_cancel hc
          nlinarith [hglobal, hsub]
        have hg : ¬ g < custoCelulaPomboGlobal k := by omega
        rw [htrans]
        simp only [List.cons_append]
        rw [comparaPomboNumericoEstado.eq_def]
        simp [hq, hg]
        exact ih (g - custoCelulaPomboGlobal k) (by
          have hpos : 0 < custoCelulaPomboGlobal k := by simp [custoCelulaPomboGlobal]
          omega) (proximoEstadoPomboNumerico k q p i).1
            (proximoEstadoPomboNumerico k q p i).2.1
            (proximoEstadoPomboNumerico k q p i).2.2 hnextValid f hrec

/-- Completude canônica do comparador puramente numérico. -/
theorem comparaPomboNumerico_canonico (k : ℕ) :
    comparaPomboNumerico (orcamentoPomboNumerico k) k 1 0 0 (pomboCruo k) =
      some true := by
  have hbudget : (celulasPomboEstado k 1 0 0).length * custoCelulaPomboGlobal k ≤
      orcamentoPomboNumerico k := by
    rw [celulasPomboEstado_inicial, pomboCruo_length]
    unfold orcamentoPomboNumerico
    rw [somaIndicesPombo_eq_sum]
  have h := comparaPomboNumericoEstado_completude (orcamentoPomboNumerico k)
    k 1 0 0 (estadoPomboNumericoValido_inicial k) [] hbudget
  rw [celulasPomboEstado_inicial] at h
  simp only [List.append_nil] at h
  unfold comparaPomboNumerico
  rw [h]
  rfl

/-- O orçamento numérico canônico tem cota quadrática explícita na fita, sem
identificá-lo com tempo de TM2. -/
theorem orcamentoPomboNumerico_le_fita_quadrado (k : ℕ) :
    orcamentoPomboNumerico k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        2 * (codificaSoFormula (pomboCruo k)).length + 1 := by
  have hflat := pomboCruo_flatten_le_fita k
  rw [pomboCruo_flatten_length k] at hflat
  have hl := pomboCruo_length_le_fita k
  have hwork : (pomboCruo k).length * custoCelulaPomboGlobal k =
      (pomboCruo k).length * (2 * k) + (pomboCruo k).length := by
    unfold custoCelulaPomboGlobal
    ring
  unfold orcamentoPomboNumerico
  rw [somaIndicesPombo_eq_sum, ← pomboCruo_length k, hwork]
  nlinarith [Nat.zero_le ((codificaSoFormula (pomboCruo k)).length ^ 2)]

/-- Reconhecedor numérico: valor proposto da primeira cláusula e estado `(1,0,0)`. -/
def reconhecePomboNumerico (global : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboNumerico global (candidatoK f) 1 0 0 f

/-- Correção do reconhecedor numérico. -/
theorem reconhecePomboNumerico_eq {global : ℕ} {f : FormulaCrua}
    (h : reconhecePomboNumerico global f = some true) : pomboCruo (candidatoK f) = f :=
  comparaPomboNumerico_correcao h

/-- Completude canônica do reconhecedor numérico. -/
theorem reconhecePomboNumerico_canonico (k : ℕ) :
    reconhecePomboNumerico (orcamentoPomboNumerico k) (pomboCruo k) = some true := by
  simp [reconhecePomboNumerico, candidatoK_pomboCruo, comparaPomboNumerico_canonico]

/-- Uma entrada reconhecida numericamente tem bit SAT falso. -/
theorem decideSAT_de_pombo_numerico {global : ℕ} {f : FormulaCrua}
    (h : reconhecePomboNumerico global f = some true) : decideSAT f = false := by
  rw [← reconhecePomboNumerico_eq h]
  exact decideSAT_pomboCruo (candidatoK f)

/-!
## Monotonicidade e orçamento uniforme

O orçamento uniforme é polinomial por definição e cobre a forma canônica.  Ele
continua medindo chamadas/células cobradas, não todos os passos elementares ou
tempo de TM2.  No híbrido, o fallback `decideSAT` permanece abstrato.
-/

/-- Monotonicidade operacional do estado numérico, sem exigir invariante de
estado: qualquer resultado não esgotado permanece o mesmo com mais orçamento. -/
theorem comparaPomboNumericoEstado_monotono {global global' k q p i : ℕ}
    {f : FormulaCrua} {r : ResultadoComparacaoPombo} (hg : global ≤ global')
    (h : comparaPomboNumericoEstado global k q p i f = some r) :
    comparaPomboNumericoEstado global' k q p i f = some r := by
  induction global using Nat.strong_induction_on generalizing global' q p i f with
  | h g ih =>
      by_cases hq : 2 ^ k + 1 ≤ q
      · rw [comparaPomboNumericoEstado.eq_def] at h ⊢
        simp [hq] at h ⊢
        exact h
      · cases f with
        | nil =>
            rw [comparaPomboNumericoEstado.eq_def] at h ⊢
            simp [hq] at h ⊢
            exact h
        | cons C f =>
            rw [comparaPomboNumericoEstado.eq_def] at h ⊢
            by_cases hsmall : g < custoCelulaPomboGlobal k
            · simp [hq, hsmall] at h
            · have hsmall' : ¬ global' < custoCelulaPomboGlobal k := by omega
              by_cases hC : C = clausulaCrua k p q (casaNumerica k i)
              · simp [hq, hsmall, hsmall', hC] at h ⊢
                have hpos : 0 < custoCelulaPomboGlobal k := by
                  simp [custoCelulaPomboGlobal]
                have hlt : g - custoCelulaPomboGlobal k < g := by omega
                exact ih (g - custoCelulaPomboGlobal k) hlt
                  (global' := global' - custoCelulaPomboGlobal k)
                  (Nat.sub_le_sub_right hg _) h
              · simp [hq, hsmall, hsmall', hC] at h ⊢
                exact h

/-- Monotonicidade do comparador numérico público. -/
theorem comparaPomboNumerico_monotono {global global' k q p i : ℕ}
    {f : FormulaCrua} {b : Bool} (hg : global ≤ global')
    (h : comparaPomboNumerico global k q p i f = some b) :
    comparaPomboNumerico global' k q p i f = some b := by
  unfold comparaPomboNumerico at h ⊢
  cases hr : comparaPomboNumericoEstado global k q p i f with
  | none => simp [hr] at h
  | some r =>
      have hr' := comparaPomboNumericoEstado_monotono hg hr
      simp only [hr] at h
      simp only [hr']
      exact h

/-- Orçamento uniforme explícito e polinomial no comprimento da fita. -/
def orcamentoUniformePombo (f : FormulaCrua) : ℕ :=
  (codificaSoFormula f).length ^ 2 + 2 * (codificaSoFormula f).length + 1

/-- Reconhecedor numérico com o mesmo orçamento uniforme para toda entrada. -/
def reconhecePomboUniforme (f : FormulaCrua) : Option Bool :=
  reconhecePomboNumerico (orcamentoUniformePombo f) f

/-- O orçamento uniforme cobre toda forma canônica. -/
theorem reconhecePomboUniforme_canonico (k : ℕ) :
    reconhecePomboUniforme (pomboCruo k) = some true := by
  unfold reconhecePomboUniforme reconhecePomboNumerico
  rw [candidatoK_pomboCruo]
  exact comparaPomboNumerico_monotono
    (by simpa [orcamentoUniformePombo] using orcamentoPomboNumerico_le_fita_quadrado k)
    (comparaPomboNumerico_canonico k)

/-- Correção do reconhecedor com orçamento uniforme. -/
theorem reconhecePomboUniforme_eq {f : FormulaCrua}
    (h : reconhecePomboUniforme f = some true) : pomboCruo (candidatoK f) = f :=
  reconhecePomboNumerico_eq h

/-- Uma entrada reconhecida com orçamento uniforme tem bit SAT falso. -/
theorem decideSAT_de_pombo_uniforme {f : FormulaCrua}
    (h : reconhecePomboUniforme f = some true) : decideSAT f = false :=
  decideSAT_de_pombo_numerico h

/-- Híbrido: o atalho canônico retorna `false`; qualquer outro resultado usa o
fallback abstrato, sem afirmar que esse fallback seja polinomial. -/
noncomputable def decideComPomboUniforme (f : FormulaCrua) : Bool :=
  match reconhecePomboUniforme f with
  | some true => false
  | _ => decideSAT f

/-- O híbrido preserva o veredito SAT em todas as entradas. -/
theorem decideComPomboUniforme_eq (f : FormulaCrua) :
    decideComPomboUniforme f = decideSAT f := by
  unfold decideComPomboUniforme
  cases h : reconhecePomboUniforme f with
  | none => rfl
  | some b =>
      cases b with
      | false => rfl
      | true => exact (decideSAT_de_pombo_uniforme h).symm

/-- Correção semântica completa do híbrido com fallback. -/
theorem decideComPomboUniforme_correto (f : FormulaCrua) :
    decideComPomboUniforme f = true ↔ SATcru f := by
  classical
  rw [decideComPomboUniforme_eq, decideSAT, decide_eq_true_eq,
    TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru]

/-- Na entrada canônica o ramo do atalho é efetivamente usado, sem consultar o
fallback. -/
theorem decideComPomboUniforme_canonico (k : ℕ) :
    decideComPomboUniforme (pomboCruo k) = false := by
  unfold decideComPomboUniforme
  rw [reconhecePomboUniforme_canonico]

/-- A codificação de cláusulas é injetiva, usando a codificação de fórmulas unitárias. -/
theorem codificaClausula_injetiva : Function.Injective codificaClausula := by
  intro C D h
  have hs : codificaSoFormula [C] = codificaSoFormula [D] := by
    simp [codificaSoFormula, codificaEntrada, codificaBits, codificaFormula, h]
  have hlist := codificaSoFormula_injetiva hs
  simpa using hlist

/-- A igualdade das fitas de cláusulas é a igualdade das cláusulas. -/
theorem decide_codificaClausula (C D : List (ℕ × Bool)) :
    decide (codificaClausula C = codificaClausula D) = decide (C = D) := by
  apply decide_eq_decide.mpr
  exact ⟨fun h => codificaClausula_injetiva h, congrArg codificaClausula⟩

/-- Comparador TM2 de duas cláusulas, herdando o relógio linear da máquina de listas. -/
noncomputable def comparadorClausulas_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List (ℕ × Bool) × List (ℕ × Bool) =>
        Fronteira418.parListas Simbolo (codificaClausula p.1) (codificaClausula p.2))
      (fun b : Bool => [b]) (fun p => decide (p.1 = p.2)) := by
  let base := Fronteira418.comparadorFita_TM2
  refine
    { tm := base.tm
      inputAlphabet := base.inputAlphabet
      outputAlphabet := base.outputAlphabet
      time := base.time
      outputsFun := ?_ }
  intro p
  rcases p with ⟨C, D⟩
  simpa only [decide_codificaClausula] using
    base.outputsFun (codificaClausula C, codificaClausula D)

/-- Potência de dois com corte B+1; nenhum valor maior que o orçamento é produzido. -/
def potenciaLimitada : ℕ → ℕ → ℕ
  | 0, _ => 1
  | k + 1, B => min (potenciaLimitada k B * 2) (B + 1)

/-- Especificação exata da potência com corte. -/
theorem potenciaLimitada_eq_min (k B : ℕ) :
    potenciaLimitada k B = min (2 ^ k) (B + 1) := by
  induction k with
  | zero => simp [potenciaLimitada]
  | succ k ih =>
      rw [potenciaLimitada, ih, min_mul, Nat.pow_succ, min_assoc]
      have hb : min ((B + 1) * 2) (B + 1) = B + 1 := min_eq_right (by omega)
      rw [hb]

/-- A potência com corte nunca excede B+1. -/
theorem potenciaLimitada_le (k B : ℕ) : potenciaLimitada k B ≤ B + 1 := by
  rw [potenciaLimitada_eq_min]
  exact min_le_right _ _

/-- Se a potência real cabe no orçamento, o corte não altera seu valor. -/
theorem potenciaLimitada_eq_pow {k B : ℕ} (h : 2 ^ k ≤ B) :
    potenciaLimitada k B = 2 ^ k := by
  rw [potenciaLimitada_eq_min]
  exact min_eq_left (by omega)

section PotenciaLimitadaTM2

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle finito da potência limitada sobre pares de listas unárias. -/
inductive PotenciaLimitadaLabel : Type
  | cargaK | incrementaK | inicia | cargaB | incrementaB
  | rodada | dobra | dobraUm | dobraDois | iniciaComparacao
  | compara | consomeBase | contaMin | contaMinDuplicata
  | dobraEsgotou | restauraBase | incrementaBase
  | saturado | limpaK | limpaDuplicata | limpaBaseFinal
  | emite | emiteUm | fim
  deriving DecidableEq, Fintype

/-- Programa com contadores `k`, `2*a`, `B`, acumulador em `work₁` e duplicata em
`work₂`.  A saturação salta diretamente para a limpeza e emissão. -/
def potenciaLimitadaProgram : Program (Option Unit) Unit where
  Label := PotenciaLimitadaLabel
  main := .cargaK
  op
    | .cargaK => .popInput .inicia fun s =>
        if s = none then .inicia else .incrementaK
    | .incrementaK => .inc₁ .cargaK
    | .inicia => .pushWork₁ () .cargaB
    | .cargaB => .popInput .rodada fun _ => .incrementaB
    | .incrementaB => .inc₃ .cargaB
    | .rodada => .dec₁ .limpaBaseFinal .dobra
    | .dobra => .popWork₁ .iniciaComparacao fun _ => .dobraUm
    | .dobraUm => .inc₂ .dobraDois
    | .dobraDois => .inc₂ .dobra
    | .iniciaComparacao => .inc₃ .compara
    | .compara => .dec₂ .dobraEsgotou .consomeBase
    | .consomeBase => .dec₃ .saturado .contaMin
    | .contaMin => .pushWork₁ () .contaMinDuplicata
    | .contaMinDuplicata => .pushWork₂ () .compara
    | .dobraEsgotou => .dec₃ .saturado .restauraBase
    | .restauraBase => .popWork₂ .rodada fun _ => .incrementaBase
    | .incrementaBase => .inc₃ .restauraBase
    | .saturado => .dec₂ .limpaK .saturado
    | .limpaK => .dec₁ .limpaDuplicata .limpaK
    | .limpaDuplicata => .popWork₂ .emite fun _ => .limpaDuplicata
    | .limpaBaseFinal => .dec₃ .emite .limpaBaseFinal
    | .emite => .popWork₁ .fim fun _ => .emiteUm
    | .emiteUm => .pushOutput () .emite
    | .fim => .halt

/-- Configuração explícita de todos os buffers, trabalho, contadores e saída. -/
def potenciaLimitadaCfg (rotulo : PotenciaLimitadaLabel)
    (entrada : List (Option Unit))
    (acumulador duplicata restantes dobrado base : List Unit)
    (saida : List Unit := []) (buffer₁ buffer₂ : Option (Option Unit) := none)
    (teste : Bool := false) : BuilderCfg potenciaLimitadaProgram :=
  { initialCfg potenciaLimitadaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := acumulador
    work₂ := duplicata
    counter₁ := restantes
    counter₂ := dobrado
    counter₃ := base }

abbrev potenciaTick : Option (BuilderCfg potenciaLimitadaProgram) →
    Option (BuilderCfg potenciaLimitadaProgram) :=
  flip Option.bind (step potenciaLimitadaProgram)

/-- Composição de duas equações de iteração, na ordem usada pelas fases. -/
private theorem potenciaLimitada_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Resultado funcional das iterações restantes com saturação precoce. -/
def potenciaLimitadaRestante : ℕ → ℕ → ℕ → ℕ
  | 0, _, a => a
  | r + 1, B, a =>
      if 2 * a < B + 1 then potenciaLimitadaRestante r B (2 * a) else B + 1

/-- Relógio exato das iterações, incluindo limpeza e emissão. -/
def potenciaLimitadaRodadaSteps : ℕ → ℕ → ℕ → ℕ
  | 0, B, a => B + 2 * a + 4
  | r + 1, B, a =>
      if 2 * a < B + 1 then
        15 * a + 6 + potenciaLimitadaRodadaSteps r B (2 * a)
      else
        3 * a + r + 7 * (B + 1) + (2 * a - (B + 1) - 1) + 10

/-- Carga de `k`: dois passos por unidade e um para o separador. -/
private theorem potencia_cargaK_eval (ks Bs : List Unit) (baseK : ℕ)
    (acumulador duplicata dobrado base : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * ks.length + 1]
      (some (potenciaLimitadaCfg .cargaK (Fronteira418.parListas Unit ks Bs)
        acumulador duplicata (List.replicate baseK ()) dobrado base saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .inicia (Bs.map some) acumulador duplicata
        (List.replicate (baseK + ks.length) ()) dobrado base saida
        (some none) buffer₂ teste) := by
  induction ks generalizing baseK buffer₁ with
  | nil =>
      simp [potenciaTick, potenciaLimitadaCfg, potenciaLimitadaProgram, initialCfg,
        step, stepOp, flip, Fronteira418.parListas]
  | cons x ks ih =>
      simp only [Fronteira418.parListas, List.map_cons, List.cons_append]
      rw [List.length_cons, show 2 * (ks.length + 1) + 1 =
          (2 * ks.length + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaTick^[2 * ks.length + 1]
        (some (potenciaLimitadaCfg .cargaK (Fronteira418.parListas Unit ks Bs)
          acumulador duplicata (() :: List.replicate baseK ()) dobrado base saida
          (some (some ())) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 ks.length] using
        ih (baseK + 1) (some (some ()))

/-- Carga de `B`, preservando o acumulador e o contador de iterações. -/
private theorem potencia_cargaB_eval (Bs : List Unit) (baseB : ℕ)
    (acumulador duplicata restantes dobrado : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * Bs.length + 1]
      (some (potenciaLimitadaCfg .cargaB (Bs.map some) acumulador duplicata
        restantes dobrado (List.replicate baseB ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .rodada [] acumulador duplicata restantes dobrado
        (List.replicate (baseB + Bs.length) ()) saida none buffer₂ teste) := by
  induction Bs generalizing baseB buffer₁ with
  | nil =>
      simp [potenciaTick, potenciaLimitadaCfg, potenciaLimitadaProgram, initialCfg,
        step, stepOp, flip]
  | cons x Bs ih =>
      rw [List.length_cons, show 2 * (Bs.length + 1) + 1 =
          (2 * Bs.length + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaTick^[2 * Bs.length + 1]
        (some (potenciaLimitadaCfg .cargaB (Bs.map some) acumulador duplicata
          restantes dobrado (() :: List.replicate baseB ()) saida
          (some (some ())) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 Bs.length] using
        ih (baseB + 1) (some (some ()))

/-- Duplicação destrutiva do acumulador no segundo contador. -/
private theorem potencia_dobra_eval (a baseD : ℕ)
    (duplicata restantes base : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[3 * a + 1]
      (some (potenciaLimitadaCfg .dobra [] (List.replicate a ()) duplicata restantes
        (List.replicate baseD ()) base saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .iniciaComparacao [] [] duplicata restantes
        (List.replicate (baseD + 2 * a) ()) base saida none buffer₂ teste) := by
  induction a generalizing baseD buffer₁ with
  | zero =>
      simp [potenciaTick, potenciaLimitadaCfg, potenciaLimitadaProgram, step, stepOp, flip]
  | succ a ih =>
      rw [show 3 * (a + 1) + 1 = (3 * a + 1) + 1 + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply,
        Function.iterate_succ_apply]
      change potenciaTick^[3 * a + 1]
        (some (potenciaLimitadaCfg .dobra [] (List.replicate a ()) duplicata restantes
          (() :: () :: List.replicate baseD ()) base saida (some ()) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.mul_add, Nat.add_assoc, Nat.add_comm,
        Nat.add_left_comm] using ih (baseD + 2) (some ())

/-- Restauração da base a partir da duplicata do valor que não saturou. -/
private theorem potencia_restauraBase_eval (d baseB : ℕ)
    (acumulador restantes dobrado : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * d + 1]
      (some (potenciaLimitadaCfg .restauraBase [] acumulador (List.replicate d ())
        restantes dobrado (List.replicate baseB ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .rodada [] acumulador [] restantes dobrado
        (List.replicate (baseB + d) ()) saida buffer₁ none teste) := by
  induction d generalizing baseB buffer₂ with
  | zero =>
      simp [potenciaTick, potenciaLimitadaCfg, potenciaLimitadaProgram, step, stepOp, flip]
  | succ d ih =>
      rw [show 2 * (d + 1) + 1 = (2 * d + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaTick^[2 * d + 1]
        (some (potenciaLimitadaCfg .restauraBase [] acumulador (List.replicate d ())
          restantes dobrado (() :: List.replicate baseB ()) saida buffer₁
          (some ()) teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 d] using
        ih (baseB + 1) (some ())

/-- Drenagem do resíduo de duplicação no caminho saturado. -/
private theorem potencia_saturado_eval (d : ℕ)
    (acumulador duplicata restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[d + 1]
      (some (potenciaLimitadaCfg .saturado [] acumulador duplicata restantes
        (List.replicate d ()) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .limpaK [] acumulador duplicata restantes [] []
        saida buffer₁ buffer₂ false) := by
  induction d generalizing teste with
  | zero => rfl
  | succ d ih =>
      rw [show d + 1 + 1 = (d + 1) + 1 by omega, Function.iterate_succ_apply]
      exact ih true

/-- Drenagem das iterações restantes no caminho saturado. -/
private theorem potencia_limpaK_eval (r : ℕ)
    (acumulador duplicata : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[r + 1]
      (some (potenciaLimitadaCfg .limpaK [] acumulador duplicata
        (List.replicate r ()) [] [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .limpaDuplicata [] acumulador duplicata [] [] []
        saida buffer₁ buffer₂ false) := by
  induction r generalizing teste with
  | zero => rfl
  | succ r ih =>
      rw [Function.iterate_succ_apply]
      exact ih true

/-- Drenagem da duplicata, preservando o acumulador saturado. -/
private theorem potencia_limpaDuplicata_eval (d : ℕ)
    (acumulador : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[d + 1]
      (some (potenciaLimitadaCfg .limpaDuplicata [] acumulador (List.replicate d ())
        [] [] [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .emite [] acumulador [] [] [] [] saida
        buffer₁ none teste) := by
  induction d generalizing buffer₂ with
  | zero => rfl
  | succ d ih =>
      rw [Function.iterate_succ_apply]
      exact ih (some ())

/-- Drenagem da base quando as iterações terminam sem saturação precoce. -/
private theorem potencia_limpaBaseFinal_eval (B a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[B + 1]
      (some (potenciaLimitadaCfg .limpaBaseFinal [] (List.replicate a ()) [] [] []
        (List.replicate B ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .emite [] (List.replicate a ()) [] [] [] []
        saida buffer₁ buffer₂ false) := by
  induction B generalizing teste with
  | zero => rfl
  | succ B ih =>
      rw [Function.iterate_succ_apply]
      exact ih true

/-- Emissão unária do acumulador: dois passos por unidade e um teste final. -/
private theorem potencia_emite_eval (a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * a + 1]
      (some (potenciaLimitadaCfg .emite [] (List.replicate a ()) [] [] [] []
        saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .fim [] [] [] [] [] []
        (List.replicate a () ++ saida) none buffer₂ teste) := by
  induction a generalizing saida buffer₁ with
  | zero => rfl
  | succ a ih =>
      rw [show 2 * (a + 1) + 1 = (2 * a + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaTick^[2 * a + 1]
        (some (potenciaLimitadaCfg .emite [] (List.replicate a ()) [] [] [] []
          (() :: saida) (some (some ())) buffer₂ teste)) = _
      simpa [List.replicate_succ', List.append_assoc] using
        ih (() :: saida) (some (some ()))

/-- Comparação no caso não saturado: consome `2*a` pares e deixa a diferença
necessária para restaurar exatamente `B`. -/
private theorem potencia_compara_menor_eval (D C : ℕ) (hDC : D < C) (t : ℕ)
    (restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[4 * D + 2]
      (some (potenciaLimitadaCfg .compara [] (List.replicate t ()) (List.replicate t ())
        restantes (List.replicate D ()) (List.replicate C ()) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .restauraBase [] (List.replicate (t + D) ())
        (List.replicate (t + D) ()) restantes [] (List.replicate (C - D - 1) ())
        saida buffer₁ buffer₂ true) := by
  induction D generalizing C t teste with
  | zero =>
      cases C with
      | zero => omega
      | succ C => rfl
  | succ D ih =>
      cases C with
      | zero => omega
      | succ C =>
          rw [show 4 * (D + 1) + 2 = (4 * D + 2) + 1 + 1 + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change potenciaTick^[4 * D + 2]
            (some (potenciaLimitadaCfg .compara [] (() :: List.replicate t ())
              (() :: List.replicate t ()) restantes (List.replicate D ())
              (List.replicate C ()) saida buffer₁ buffer₂ true)) = _
          simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
            ih C (by omega) (t + 1) true

/-- Comparação no caso saturado, inclusive `2*a = B+1`: o resultado é `B+1` e
o resíduo de duplicação que ainda deve ser drenado é `2*a-(B+1)-1`. -/
private theorem potencia_compara_saturado_eval (D C : ℕ) (hCD : C ≤ D) (t : ℕ)
    (restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[4 * C + 2]
      (some (potenciaLimitadaCfg .compara [] (List.replicate t ()) (List.replicate t ())
        restantes (List.replicate D ()) (List.replicate C ()) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .saturado [] (List.replicate (t + C) ())
        (List.replicate (t + C) ()) restantes (List.replicate (D - C - 1) ()) []
        saida buffer₁ buffer₂ false) := by
  induction C generalizing D t teste with
  | zero =>
      cases D with
      | zero => rfl
      | succ D => rfl
  | succ C ih =>
      cases D with
      | zero => omega
      | succ D =>
          rw [show 4 * (C + 1) + 2 = (4 * C + 2) + 1 + 1 + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change potenciaTick^[4 * C + 2]
            (some (potenciaLimitadaCfg .compara [] (() :: List.replicate t ())
              (() :: List.replicate t ()) restantes (List.replicate D ())
              (List.replicate C ()) saida buffer₁ buffer₂ true)) = _
          simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
            ih D (by omega) (t + 1) true

/-- Execução completa das iterações, com relógio exato e estado final limpo. -/
private theorem potencia_rodadas_eval (r B a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[potenciaLimitadaRodadaSteps r B a]
      (some (potenciaLimitadaCfg .rodada [] (List.replicate a ()) []
        (List.replicate r ()) [] (List.replicate B ()) saida
        buffer₁ buffer₂ teste)) =
      some (haltCfg potenciaLimitadaProgram
        (List.replicate (potenciaLimitadaRestante r B a) () ++ saida)) := by
  induction r generalizing a buffer₁ buffer₂ teste with
  | zero =>
      have h0 : potenciaTick^[1]
          (some (potenciaLimitadaCfg .rodada [] (List.replicate a ()) [] [] []
            (List.replicate B ()) saida buffer₁ buffer₂ teste)) =
          some (potenciaLimitadaCfg .limpaBaseFinal [] (List.replicate a ()) [] [] []
            (List.replicate B ()) saida buffer₁ buffer₂ false) := by rfl
      have hB := potencia_limpaBaseFinal_eval B a saida buffer₁ buffer₂ false
      have hE := potencia_emite_eval a saida buffer₁ buffer₂ false
      have hF : potenciaTick^[1]
          (some (potenciaLimitadaCfg .fim [] [] [] [] [] []
            (List.replicate a () ++ saida) none buffer₂ false)) =
          some (haltCfg potenciaLimitadaProgram (List.replicate a () ++ saida)) := by rfl
      have h := potenciaLimitada_compor potenciaTick
        (potenciaLimitada_compor potenciaTick
          (potenciaLimitada_compor potenciaTick h0 hB) hE) hF
      simp only [potenciaLimitadaRodadaSteps, potenciaLimitadaRestante, List.replicate_zero]
      rw [show B + 2 * a + 4 = 1 + (2 * a + 1 + (B + 1 + 1)) by omega]
      exact h
  | succ r ih =>
      have hdec : potenciaTick^[1]
          (some (potenciaLimitadaCfg .rodada [] (List.replicate a ()) []
            (List.replicate (r + 1) ()) [] (List.replicate B ()) saida
            buffer₁ buffer₂ teste)) =
          some (potenciaLimitadaCfg .dobra [] (List.replicate a ()) []
            (List.replicate r ()) [] (List.replicate B ()) saida
            buffer₁ buffer₂ true) := by rfl
      have hD := potencia_dobra_eval a 0 [] (List.replicate r ())
        (List.replicate B ()) saida buffer₁ buffer₂ true
      simp only [Nat.zero_add] at hD
      have hI : potenciaTick^[1]
          (some (potenciaLimitadaCfg .iniciaComparacao [] [] []
            (List.replicate r ()) (List.replicate (2 * a) ()) (List.replicate B ())
            saida none buffer₂ true)) =
          some (potenciaLimitadaCfg .compara [] [] [] (List.replicate r ())
            (List.replicate (2 * a) ()) (List.replicate (B + 1) ())
            saida none buffer₂ true) := by rfl
      by_cases hsat : 2 * a < B + 1
      · have hC := potencia_compara_menor_eval (2 * a) (B + 1) hsat 0
          (List.replicate r ()) saida none buffer₂ true
        simp only [Nat.zero_add] at hC
        have hR := potencia_restauraBase_eval (2 * a) (B + 1 - 2 * a - 1)
          (List.replicate (2 * a) ()) (List.replicate r ()) [] saida none buffer₂ true
        rw [show B + 1 - 2 * a - 1 + 2 * a = B by omega] at hR
        have hrec := ih (2 * a) none none true
        have h01 := potenciaLimitada_compor potenciaTick hdec hD
        have h02 := potenciaLimitada_compor potenciaTick h01 hI
        have h03 := potenciaLimitada_compor potenciaTick h02 hC
        have h04 := potenciaLimitada_compor potenciaTick h03 hR
        have hAll := potenciaLimitada_compor potenciaTick h04 hrec
        simp only [potenciaLimitadaRodadaSteps, potenciaLimitadaRestante, hsat, if_true]
        rw [show 15 * a + 6 + potenciaLimitadaRodadaSteps r B (2 * a) =
          potenciaLimitadaRodadaSteps r B (2 * a) + (2 * (2 * a) + 1 +
            (4 * (2 * a) + 2 + (1 + (3 * a + 1 + 1)))) by omega]
        exact hAll
      · have hCD : B + 1 ≤ 2 * a := by omega
        have hC := potencia_compara_saturado_eval (2 * a) (B + 1) hCD 0
          (List.replicate r ()) saida none buffer₂ true
        simp only [Nat.zero_add] at hC
        have hS := potencia_saturado_eval (2 * a - (B + 1) - 1)
          (List.replicate (B + 1) ()) (List.replicate (B + 1) ())
          (List.replicate r ()) saida none buffer₂ false
        have hK := potencia_limpaK_eval r (List.replicate (B + 1) ())
          (List.replicate (B + 1) ()) saida none buffer₂ false
        have hDup := potencia_limpaDuplicata_eval (B + 1) (List.replicate (B + 1) ())
          saida none buffer₂ false
        have hE := potencia_emite_eval (B + 1) saida none none false
        have hF : potenciaTick^[1]
            (some (potenciaLimitadaCfg .fim [] [] [] [] [] []
              (List.replicate (B + 1) () ++ saida) none none false)) =
            some (haltCfg potenciaLimitadaProgram
              (List.replicate (B + 1) () ++ saida)) := by rfl
        have h01 := potenciaLimitada_compor potenciaTick hdec hD
        have h02 := potenciaLimitada_compor potenciaTick h01 hI
        have h03 := potenciaLimitada_compor potenciaTick h02 hC
        have h04 := potenciaLimitada_compor potenciaTick h03 hS
        have h05 := potenciaLimitada_compor potenciaTick h04 hK
        have h06 := potenciaLimitada_compor potenciaTick h05 hDup
        have h07 := potenciaLimitada_compor potenciaTick h06 hE
        have hAll := potenciaLimitada_compor potenciaTick h07 hF
        simp only [potenciaLimitadaRodadaSteps, potenciaLimitadaRestante, hsat, if_false]
        rw [show 3 * a + r + 7 * (B + 1) + (2 * a - (B + 1) - 1) + 10 =
          1 + (2 * (B + 1) + 1 + ((B + 1) + 1 + ((r + 1) +
            ((2 * a - (B + 1) - 1) + 1 +
              (4 * (B + 1) + 2 + (1 + (3 * a + 1 + 1))))))) by omega]
        exact hAll

/-- Uma vez atingido `B+1`, todas as potências limitadas futuras permanecem
saturadas. -/
theorem potenciaLimitada_saturado_futuro (r s B : ℕ)
    (hs : potenciaLimitada s B = B + 1) : potenciaLimitada (r + s) B = B + 1 := by
  induction r generalizing s with
  | zero => simpa
  | succ r ih =>
      rw [show r + 1 + s = r + (s + 1) by omega]
      apply ih (s + 1)
      rw [potenciaLimitada, hs]
      exact min_eq_right (by omega)

/-- As iterações com saturação precoce coincidem com a iteração recursiva original,
também quando começam de um valor já calculado. -/
theorem potenciaLimitadaRestante_eq_potenciaLimitada (r s B : ℕ) :
    potenciaLimitadaRestante r B (potenciaLimitada s B) = potenciaLimitada (r + s) B := by
  induction r generalizing s with
  | zero => simp [potenciaLimitadaRestante]
  | succ r ih =>
      simp only [potenciaLimitadaRestante]
      by_cases h : 2 * potenciaLimitada s B < B + 1
      · rw [if_pos h]
        have hs : potenciaLimitada (s + 1) B = 2 * potenciaLimitada s B := by
          rw [potenciaLimitada, Nat.mul_comm (potenciaLimitada s B) 2]
          exact min_eq_left h.le
        rw [← hs, ih (s + 1)]
        congr 1
        omega
      · rw [if_neg h]
        have hs : potenciaLimitada (s + 1) B = B + 1 := by
          rw [potenciaLimitada]
          exact min_eq_right (by omega)
        have hf := potenciaLimitada_saturado_futuro r (s + 1) B hs
        symm
        simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hf

/-- A saturação precoce a partir de um coincide exatamente com a potência
limitada original. -/
theorem potenciaLimitadaRestante_um (k B : ℕ) :
    potenciaLimitadaRestante k B 1 = potenciaLimitada k B := by
  simpa [potenciaLimitada] using potenciaLimitadaRestante_eq_potenciaLimitada k 0 B

/-- Cota uniforme das iterações enquanto o acumulador não excede `B+1`. -/
theorem potenciaLimitadaRodadaSteps_le (r B a : ℕ) (ha : a ≤ B + 1) :
    potenciaLimitadaRodadaSteps r B a ≤
      r * (15 * (B + 1) + 6) + (r + 12 * (B + 1) + 10) := by
  induction r generalizing a with
  | zero =>
      simp [potenciaLimitadaRodadaSteps]
      omega
  | succ r ih =>
      by_cases h : 2 * a < B + 1
      · have hrec := ih (2 * a) (by omega)
        simp only [potenciaLimitadaRodadaSteps, h, if_true]
        nlinarith [hrec]
      · simp only [potenciaLimitadaRodadaSteps, h, if_false]
        have he : 2 * a - (B + 1) - 1 ≤ 2 * a := by omega
        nlinarith

/-- Relógio total da carga e das iterações. -/
def potenciaLimitadaSteps (k B : ℕ) : ℕ :=
  potenciaLimitadaRodadaSteps k B 1 + (2 * k + 2 * B + 3)

/-- Cota quadrática folgada do relógio total em `k+B`. -/
theorem potenciaLimitadaSteps_le (k B : ℕ) :
    potenciaLimitadaSteps k B ≤ 32 * (k + B + 2) ^ 2 := by
  have h := potenciaLimitadaRodadaSteps_le k B 1 (by omega)
  unfold potenciaLimitadaSteps
  nlinarith

/-- Execução builder completa para o par unário `(ks,Bs)`. -/
def potenciaLimitada_run (ks Bs : List Unit) :
    EvalsToInTime (step potenciaLimitadaProgram)
      (initialCfg potenciaLimitadaProgram (Fronteira418.parListas Unit ks Bs))
      (some (haltCfg potenciaLimitadaProgram
        (List.replicate (potenciaLimitada ks.length Bs.length) ())))
      (potenciaLimitadaSteps ks.length Bs.length) := by
  have hK := potencia_cargaK_eval ks Bs 0 [] [] [] [] [] none none false
  simp only [Nat.zero_add] at hK
  have hI : potenciaTick^[1]
      (some (potenciaLimitadaCfg .inicia (Bs.map some) [] []
        (List.replicate ks.length ()) [] [] [] (some none) none false)) =
      some (potenciaLimitadaCfg .cargaB (Bs.map some) [()] []
        (List.replicate ks.length ()) [] [] [] (some none) none false) := by rfl
  have hB := potencia_cargaB_eval Bs 0 [()] [] (List.replicate ks.length ()) [] []
    (some none) none false
  simp only [Nat.zero_add] at hB
  have hR := potencia_rodadas_eval ks.length Bs.length 1 [] none none false
  rw [potenciaLimitadaRestante_um] at hR
  simp only [List.append_nil] at hR
  have h01 := potenciaLimitada_compor potenciaTick hK hI
  have h02 := potenciaLimitada_compor potenciaTick h01 hB
  have hAll := potenciaLimitada_compor potenciaTick h02 hR
  have ht : potenciaLimitadaSteps ks.length Bs.length =
      potenciaLimitadaRodadaSteps ks.length Bs.length 1 +
        (2 * Bs.length + 1 + (1 + (2 * ks.length + 1))) := by
    unfold potenciaLimitadaSteps
    omega
  rw [ht]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [potenciaLimitadaCfg, initialCfg, potenciaLimitadaProgram, potenciaTick, flip] using hAll

/-- A potência limitada de dois números unários é computada por uma TM2 concreta,
com saída `id` e relógio quadrático no comprimento do par codificado. -/
noncomputable def potenciaLimitada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × List Unit => Fronteira418.parListas Unit p.1 p.2)
      id (fun p : List Unit × List Unit =>
        List.replicate (potenciaLimitada p.1.length p.2.length) ()) := by
  let tempo : Polynomial ℕ := 32 * (Polynomial.X + 1) ^ 2
  refine
    { tm := compile potenciaLimitadaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ks, Bs⟩
  have h := compile_evalsToInTime potenciaLimitadaProgram (potenciaLimitada_run ks Bs)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile potenciaLimitadaProgram)
      (Fronteira418.parListas Unit ks Bs)
      (some (List.replicate (potenciaLimitada ks.length Bs.length) ()))
      (potenciaLimitadaSteps ks.length Bs.length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hb := potenciaLimitadaSteps_le ks.length Bs.length
  simpa [tempo, Fronteira418.parListas, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_pow, Polynomial.eval_ofNat, Polynomial.eval_X, Nat.add_assoc] using hb

end PotenciaLimitadaTM2

section CasaNumericaLimitada

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Recorrência da casa quando a potência atual `H=2^k` está disponível em
unário.  A divisão por dois ocorre antes de cada bit. -/
def casaPorPotencia : ℕ → ℕ → ℕ → List Bool
  | 0, _, _ => []
  | k + 1, H, i =>
      let h := H / 2
      (if i < h then false else true) ::
        casaPorPotencia k h (if i < h then i else i - h)

/-- Com a potência exata, a recorrência por halving é `casaNumerica`, inclusive
para índices fora da faixa canônica. -/
theorem casaPorPotencia_pow (k i : ℕ) :
    casaPorPotencia k (2 ^ k) i = casaNumerica k i := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
      have hdiv : 2 ^ (k + 1) / 2 = 2 ^ k := by
        rw [Nat.pow_succ]
        omega
      by_cases hi : i < 2 ^ k <;> simp [casaPorPotencia, casaNumerica, hdiv, hi, ih]

/-- Casa com detector de orçamento.  A ordem dos argumentos é `k`, `B`, `i`;
`none` nunca é interpretado como uma casa. -/
def casaNumericaLimitada (k B i : ℕ) : Option (List Bool) :=
  if potenciaLimitada k B = B + 1 then none else some (casaNumerica k i)

/-- Sem saturação, a casa é devolvida exatamente. -/
theorem casaNumericaLimitada_some {k B i : ℕ} (h : 2 ^ k ≤ B) :
    casaNumericaLimitada k B i = some (casaNumerica k i) := by
  unfold casaNumericaLimitada
  rw [if_neg]
  rw [potenciaLimitada_eq_pow h]
  omega

/-- Se `B < 2^k`, o detector produz `none`, inclusive para `B=0`. -/
theorem casaNumericaLimitada_none {k B i : ℕ} (h : B < 2 ^ k) :
    casaNumericaLimitada k B i = none := by
  unfold casaNumericaLimitada
  rw [if_pos]
  rw [potenciaLimitada_eq_min]
  exact min_eq_right (by omega)

/-- A ausência de saturação força a potência limitada a ser a potência exata. -/
theorem potenciaLimitada_eq_pow_of_ne_saturated {k B : ℕ}
    (h : potenciaLimitada k B ≠ B + 1) : potenciaLimitada k B = 2 ^ k := by
  by_cases hk : 2 ^ k ≤ B
  · exact potenciaLimitada_eq_pow hk
  · exfalso
    apply h
    rw [potenciaLimitada_eq_min]
    exact min_eq_right (by omega)

/-- Resposta operacional em função da potência já calculada. -/
def casaPorPotenciaResposta (k B H i : ℕ) : Option (List Bool) :=
  if H = B + 1 then none else some (casaPorPotencia k H i)

/-- A resposta sobre `H=potenciaLimitada k B` é exatamente a casa limitada. -/
theorem casaPorPotenciaResposta_potenciaLimitada (k B i : ℕ) :
    casaPorPotenciaResposta k B (potenciaLimitada k B) i = casaNumericaLimitada k B i := by
  unfold casaPorPotenciaResposta casaNumericaLimitada
  by_cases h : potenciaLimitada k B = B + 1
  · simp [h]
  · simp only [h, if_false]
    rw [potenciaLimitada_eq_pow_of_ne_saturated h, casaPorPotencia_pow]

/-- Entrada `(k,i,B)` em unário, com dois separadores. -/
def entradaCasa (ks is Bs : List Unit) : List (Option Unit) :=
  ks.map some ++ [none] ++ is.map some ++ [none] ++ Bs.map some

/-- Símbolo correspondente no alfabeto finito de frames unários. -/
def simboloCasa : Option Unit → UnaryFrameSym
  | some _ => .tick
  | none => .separator

/-- A mesma entrada no alfabeto `UnaryFrameSym`, com o terminador final exigido
por `encodeUnaryFrame`. -/
def entradaCasaFrame (ks is Bs : List Unit) : List UnaryFrameSym :=
  (entradaCasa ks is Bs).map simboloCasa ++ [UnaryFrameSym.separator]

/-- O codec de frames é a enumeração unária dos três campos. -/
theorem entradaCasaFrame_eq (ks is Bs : List Unit) :
    entradaCasaFrame ks is Bs =
      encodeUnaryFrame [ks.length, is.length, Bs.length] := by
  simp [entradaCasaFrame, entradaCasa, simboloCasa, encodeUnaryFrame,
    encodeUnaryFrameBlock, List.map_append, Function.comp_def, List.map_const']

/-- Código finito da saída: `none` e `some []` têm a mesma palavra, `[none]`; `some (b :: bits)` começa por `some b`. -/
def codificaOpcaoBits : Option (List Bool) → List (Option Bool)
  | none => [none]
  | some bits => bits.map some ++ [none]

/-- Forma produzida antes da reversão: `none` já está à frente da corrente
reversa de bits. -/
def codificaOpcaoBitsReversa : Option (List Bool) → List (Option Bool)
  | none => [none]
  | some bits => [none] ++ bits.reverse.map some

/-- A reversão operacional produz o codec público da opção. -/
theorem reverse_codificaOpcaoBitsReversa (r : Option (List Bool)) :
    (codificaOpcaoBitsReversa r).reverse = codificaOpcaoBits r := by
  cases r <;> simp [codificaOpcaoBitsReversa, codificaOpcaoBits]

/-- Controle da máquina que recebe `H,k,i,B` em frames unários. -/
inductive CasaBitsLabel : Type
  | cargaH | incCargaH | cargaHDuplicata | cargaK | guardaK | cargaI | guardaI | cargaB | incCargaB
  | preparaDetector | detector | detectorConsomeB | detectorHZero
  | satLimpaOriginal | satLimpaCopia | satLimpaBase | satLimpaK | satLimpaI | satEmite
  | limpaBaseRestante | restauraH | incRestauraH
  | carregaK | incCarregaK | carregaI | incCarregaI
  | bitLoop | divideH | divideHSegundo | guardaQuocienteH
  | restauraQuocienteH | incRestauraQuocienteH
  | comparaI | consomeH | contaParI | contaParIDuplicata
  | iEsgotou | restauraIFalse | incIFalse
  | restauraHFalse | incHFalse
  | hEsgotou | restauraHTrue | incHTrue
  | emiteFalse | emiteTrue | limpaHFinal | limpaIFinal | termina | fim
  deriving DecidableEq, Fintype

/-- Detector e gerador de bits por potência unária. -/
def casaBitsProgram : Program UnaryFrameSym (Option Bool) where
  Label := CasaBitsLabel
  main := .cargaH
  op
    | .cargaH => .popInput .cargaK fun s =>
        if s = .separator then .cargaK else .incCargaH
    | .incCargaH => .inc₁ .cargaHDuplicata
    | .cargaHDuplicata => .inc₂ .cargaH
    | .cargaK => .popInput .cargaI fun s =>
        if s = .separator then .cargaI else .guardaK
    | .guardaK => .pushWork₁ .tick .cargaK
    | .cargaI => .popInput .cargaB fun s =>
        if s = .separator then .cargaB else .guardaI
    | .guardaI => .pushWork₂ .tick .cargaI
    | .cargaB => .popInput .preparaDetector fun s =>
        if s = .separator then .preparaDetector else .incCargaB
    | .incCargaB => .inc₃ .cargaB
    | .preparaDetector => .inc₃ .detector
    | .detector => .dec₁ .detectorHZero .detectorConsomeB
    | .detectorConsomeB => .dec₃ .satLimpaOriginal .detector
    | .detectorHZero => .dec₃ .satLimpaOriginal .limpaBaseRestante
    | .satLimpaOriginal => .dec₁ .satLimpaCopia .satLimpaOriginal
    | .satLimpaCopia => .dec₂ .satLimpaBase .satLimpaCopia
    | .satLimpaBase => .dec₃ .satLimpaK .satLimpaBase
    | .satLimpaK => .popWork₁ .satLimpaI fun _ => .satLimpaK
    | .satLimpaI => .popWork₂ .satEmite fun _ => .satLimpaI
    | .satEmite => .pushOutput none .fim
    | .limpaBaseRestante => .dec₃ .restauraH .limpaBaseRestante
    | .restauraH => .dec₂ .carregaK .incRestauraH
    | .incRestauraH => .inc₁ .restauraH
    | .carregaK => .popWork₁ .carregaI fun _ => .incCarregaK
    | .incCarregaK => .inc₂ .carregaK
    | .carregaI => .popWork₂ .bitLoop fun _ => .incCarregaI
    | .incCarregaI => .inc₃ .carregaI
    | .bitLoop => .dec₂ .limpaHFinal .divideH
    | .divideH => .dec₁ .restauraQuocienteH .divideHSegundo
    | .divideHSegundo => .dec₁ .restauraQuocienteH .guardaQuocienteH
    | .guardaQuocienteH => .pushWork₁ .tick .divideH
    | .restauraQuocienteH => .popWork₁ .comparaI fun _ => .incRestauraQuocienteH
    | .incRestauraQuocienteH => .inc₁ .restauraQuocienteH
    | .comparaI => .dec₁ .hEsgotou .consomeH
    | .consomeH => .dec₃ .iEsgotou .contaParI
    | .contaParI => .pushWork₁ .tick .contaParIDuplicata
    | .contaParIDuplicata => .pushWork₂ .tick .comparaI
    | .iEsgotou => .inc₁ .restauraIFalse
    | .restauraIFalse => .popWork₂ .restauraHFalse fun _ => .incIFalse
    | .incIFalse => .inc₃ .restauraIFalse
    | .restauraHFalse => .popWork₁ .emiteFalse fun _ => .incHFalse
    | .incHFalse => .inc₁ .restauraHFalse
    | .hEsgotou => .popWork₂ .restauraHTrue fun _ => .hEsgotou
    | .restauraHTrue => .popWork₁ .emiteTrue fun _ => .incHTrue
    | .incHTrue => .inc₁ .restauraHTrue
    | .emiteFalse => .pushOutput (some false) .bitLoop
    | .emiteTrue => .pushOutput (some true) .bitLoop
    | .limpaHFinal => .dec₁ .limpaIFinal .limpaHFinal
    | .limpaIFinal => .dec₃ .termina .limpaIFinal
    | .termina => .pushOutput none .fim
    | .fim => .halt

/-- Configuração completa da máquina de bits. -/
def casaBitsCfg (rotulo : CasaBitsLabel) (entrada : List UnaryFrameSym)
    (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (contador₁ contador₂ contador₃ : List Unit) (saida : List (Option Bool) := [])
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg casaBitsProgram :=
  { initialCfg casaBitsProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := contador₁
    counter₂ := contador₂
    counter₃ := contador₃ }

abbrev casaBitsTick : Option (BuilderCfg casaBitsProgram) →
    Option (BuilderCfg casaBitsProgram) :=
  flip Option.bind (step casaBitsProgram)

/-- Composição das equações de iteração da máquina de bits. -/
private theorem casaBits_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Relógio exato dos bits após o detector, incluindo a limpeza final. -/
def casaBitsSteps : ℕ → ℕ → ℕ → ℕ
  | 0, H, i => H + i + 5
  | k + 1, H, i =>
      let h := H / 2
      if i < h then
        5 * h + H % 2 + 8 * i + 9 + casaBitsSteps k h i
      else
        12 * h + H % 2 + 7 + casaBitsSteps k h (i - h)

/-- Carga de `H` com duplicata no segundo contador. -/
private theorem casa_cargaH_eval (H base : ℕ) (R : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[3 * H + 1]
      (some (casaBitsCfg .cargaH (List.replicate H .tick ++ .separator :: R)
        [] [] (List.replicate base ()) (List.replicate base ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaK R [] []
        (List.replicate (base + H) ()) (List.replicate (base + H) ()) [] saida
        (some .separator) buffer₂ teste) := by
  induction H generalizing base buffer₁ with
  | zero =>
      simp [casaBitsTick, casaBitsCfg, casaBitsProgram, initialCfg, step, stepOp, flip]
  | succ H ih =>
      rw [show 3 * (H + 1) + 1 = (3 * H + 1) + 1 + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply,
        Function.iterate_succ_apply]
      change casaBitsTick^[3 * H + 1]
        (some (casaBitsCfg .cargaH (List.replicate H .tick ++ .separator :: R)
          [] [] (() :: List.replicate base ()) (() :: List.replicate base ()) [] saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 H] using
        ih (base + 1) (some .tick)

/-- Carga do campo `k` em `work₁`. -/
private theorem casa_cargaK_eval (K base : ℕ) (R : List UnaryFrameSym)
    (contador₁ contador₂ : List Unit) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * K + 1]
      (some (casaBitsCfg .cargaK (List.replicate K .tick ++ .separator :: R)
        (List.replicate base .tick) [] contador₁ contador₂ [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaI R (List.replicate (base + K) .tick) []
        contador₁ contador₂ [] saida (some .separator) buffer₂ teste) := by
  induction K generalizing base buffer₁ with
  | zero =>
      simp [casaBitsTick, casaBitsCfg, casaBitsProgram, initialCfg, step, stepOp, flip]
  | succ K ih =>
      rw [show 2 * (K + 1) + 1 = (2 * K + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * K + 1]
        (some (casaBitsCfg .cargaK (List.replicate K .tick ++ .separator :: R)
          (.tick :: List.replicate base .tick) [] contador₁ contador₂ [] saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 K] using
        ih (base + 1) (some .tick)

/-- Carga do campo `i` em `work₂`. -/
private theorem casa_cargaI_eval (I base : ℕ) (R : List UnaryFrameSym)
    (trabalho₁ : List UnaryFrameSym) (contador₁ contador₂ : List Unit)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * I + 1]
      (some (casaBitsCfg .cargaI (List.replicate I .tick ++ .separator :: R)
        trabalho₁ (List.replicate base .tick) contador₁ contador₂ [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaB R trabalho₁ (List.replicate (base + I) .tick)
        contador₁ contador₂ [] saida (some .separator) buffer₂ teste) := by
  induction I generalizing base buffer₁ with
  | zero =>
      simp [casaBitsTick, casaBitsCfg, casaBitsProgram, initialCfg, step, stepOp, flip]
  | succ I ih =>
      rw [show 2 * (I + 1) + 1 = (2 * I + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * I + 1]
        (some (casaBitsCfg .cargaI (List.replicate I .tick ++ .separator :: R)
          trabalho₁ (.tick :: List.replicate base .tick) contador₁ contador₂ [] saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 I] using
        ih (base + 1) (some .tick)

/-- Carga do campo `B` no terceiro contador. -/
private theorem casa_cargaB_eval (B base : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (contador₁ contador₂ : List Unit)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * B + 1]
      (some (casaBitsCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator]) trabalho₁ trabalho₂
        contador₁ contador₂ (List.replicate base ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .preparaDetector [] trabalho₁ trabalho₂ contador₁ contador₂
        (List.replicate (base + B) ()) saida (some .separator) buffer₂ teste) := by
  induction B generalizing base buffer₁ with
  | zero =>
      simp [casaBitsTick, casaBitsCfg, casaBitsProgram, initialCfg, step, stepOp, flip]
  | succ B ih =>
      rw [show 2 * (B + 1) + 1 = (2 * B + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * B + 1]
        (some (casaBitsCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator]) trabalho₁ trabalho₂
          contador₁ contador₂ (() :: List.replicate base ()) saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 B] using
        ih (base + 1) (some .tick)

/-- Detector no caso `H < B+1`; a cópia de `H` fica intacta. -/
private theorem casa_detector_menor_eval (H C : ℕ) (hHC : H < C)
    (copia : List Unit) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * H + 2]
      (some (casaBitsCfg .detector [] trabalho₁ trabalho₂ (List.replicate H ())
        copia (List.replicate C ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .limpaBaseRestante [] trabalho₁ trabalho₂ [] copia
        (List.replicate (C - H - 1) ()) saida buffer₁ buffer₂ true) := by
  induction H generalizing C teste with
  | zero =>
      cases C with
      | zero => omega
      | succ C => rfl
  | succ H ih =>
      cases C with
      | zero => omega
      | succ C =>
          rw [show 2 * (H + 1) + 2 = (2 * H + 2) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change casaBitsTick^[2 * H + 2]
            (some (casaBitsCfg .detector [] trabalho₁ trabalho₂
              (List.replicate H ()) copia (List.replicate C ()) saida
              buffer₁ buffer₂ true)) = _
          simpa using ih C (by omega) true

/-- Detector no caso `B+1 ≤ H`, incluindo igualdade e entradas fora da
invariante canônica. -/
private theorem casa_detector_saturado_eval (H C : ℕ) (hCH : C ≤ H)
    (copia : List Unit) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * C + 2]
      (some (casaBitsCfg .detector [] trabalho₁ trabalho₂ (List.replicate H ())
        copia (List.replicate C ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaOriginal [] trabalho₁ trabalho₂
        (List.replicate (H - C - 1) ()) copia [] saida buffer₁ buffer₂ false) := by
  induction C generalizing H teste with
  | zero =>
      cases H with
      | zero => rfl
      | succ H => rfl
  | succ C ih =>
      cases H with
      | zero => omega
      | succ H =>
          rw [show 2 * (C + 1) + 2 = (2 * C + 2) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change casaBitsTick^[2 * C + 2]
            (some (casaBitsCfg .detector [] trabalho₁ trabalho₂
              (List.replicate H ()) copia (List.replicate C ()) saida
              buffer₁ buffer₂ true)) = _
          simpa using ih H (by omega) true

/-- Drenagem do contador original no caminho saturado. -/
private theorem casa_satLimpaOriginal_eval (d H : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .satLimpaOriginal [] trabalho₁ trabalho₂
        (List.replicate d ()) (List.replicate H ()) [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaCopia [] trabalho₁ trabalho₂ []
        (List.replicate H ()) [] saida buffer₁ buffer₂ false) := by
  induction d generalizing teste with
  | zero => rfl
  | succ d ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Drenagem da cópia de `H` no caminho saturado. -/
private theorem casa_satLimpaCopia_eval (H K I : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[H + 1]
      (some (casaBitsCfg .satLimpaCopia [] (List.replicate K .tick)
        (List.replicate I .tick) [] (List.replicate H ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaBase [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ false) := by
  induction H generalizing teste with
  | zero => rfl
  | succ H ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Limpeza da base residual no caminho saturado. -/
private theorem casa_satLimpaBase_eval (d K I : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .satLimpaBase [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] (List.replicate d ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaK [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ false) := by
  induction d generalizing teste with
  | zero => rfl
  | succ d ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Drenagem de `k` preservado em `work₁` no caminho saturado. -/
private theorem casa_satLimpaK_eval (K I : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[K + 1]
      (some (casaBitsCfg .satLimpaK [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaI [] [] (List.replicate I .tick) [] [] []
        saida none buffer₂ teste) := by
  induction K generalizing buffer₁ with
  | zero => rfl
  | succ K ih => rw [Function.iterate_succ_apply]; exact ih (some .tick)

/-- Drenagem de `i` preservado em `work₂` no caminho saturado. -/
private theorem casa_satLimpaI_eval (I : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[I + 1]
      (some (casaBitsCfg .satLimpaI [] [] (List.replicate I .tick) [] [] []
        saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satEmite [] [] [] [] [] [] saida buffer₁ none teste) := by
  induction I generalizing buffer₂ with
  | zero => rfl
  | succ I ih => rw [Function.iterate_succ_apply]; exact ih (some .tick)

/-- Limpeza da diferença `B-H` no caminho não saturado. -/
private theorem casa_limpaBaseRestante_eval (d H : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .limpaBaseRestante [] trabalho₁ trabalho₂ []
        (List.replicate H ()) (List.replicate d ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraH [] trabalho₁ trabalho₂ []
        (List.replicate H ()) [] saida buffer₁ buffer₂ false) := by
  induction d generalizing teste with
  | zero => rfl
  | succ d ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Restauração de `H` a partir do segundo contador. -/
private theorem casa_restauraH_eval (H base : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * H + 1]
      (some (casaBitsCfg .restauraH [] trabalho₁ trabalho₂
        (List.replicate base ()) (List.replicate H ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .carregaK [] trabalho₁ trabalho₂
        (List.replicate (base + H) ()) [] [] saida buffer₁ buffer₂ false) := by
  induction H generalizing base teste with
  | zero => rfl
  | succ H ih =>
      rw [show 2 * (H + 1) + 1 = (2 * H + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * H + 1]
        (some (casaBitsCfg .restauraH [] trabalho₁ trabalho₂
          (() :: List.replicate base ()) (List.replicate H ()) [] saida
          buffer₁ buffer₂ true)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 H] using
        ih (base + 1) true

/-- Carga de `k` de `work₁` para o segundo contador. -/
private theorem casa_carregaK_eval (K base : ℕ) (H : List Unit)
    (trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * K + 1]
      (some (casaBitsCfg .carregaK [] (List.replicate K .tick) trabalho₂ H
        (List.replicate base ()) [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .carregaI [] [] trabalho₂ H (List.replicate (base + K) ()) []
        saida none buffer₂ teste) := by
  induction K generalizing base buffer₁ with
  | zero => rfl
  | succ K ih =>
      rw [show 2 * (K + 1) + 1 = (2 * K + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * K + 1]
        (some (casaBitsCfg .carregaK [] (List.replicate K .tick) trabalho₂ H
          (() :: List.replicate base ()) [] saida (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 K] using
        ih (base + 1) (some .tick)

/-- Carga de `i` de `work₂` para o terceiro contador. -/
private theorem casa_carregaI_eval (I base H K : ℕ) (saida : List (Option Bool))
    (buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * I + 1]
      (some (casaBitsCfg .carregaI [] [] (List.replicate I .tick)
        (List.replicate H ()) (List.replicate K ()) (List.replicate base ()) saida
        none buffer₂ teste)) =
      some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ())
        (List.replicate K ()) (List.replicate (base + I) ()) saida
        none none teste) := by
  induction I generalizing base buffer₂ with
  | zero => rfl
  | succ I ih =>
      rw [show 2 * (I + 1) + 1 = (2 * I + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * I + 1]
        (some (casaBitsCfg .carregaI [] [] (List.replicate I .tick)
          (List.replicate H ()) (List.replicate K ()) (() :: List.replicate base ())
          saida none (some .tick) teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 I] using
        ih (base + 1) (some .tick)

/-- Halving destrutivo de `H`, preservando o quociente em `work₁`. -/
private theorem casa_divideH_eval (H t k i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[3 * (H / 2) + 1 + H % 2]
      (some (casaBitsCfg .divideH [] (List.replicate t .tick) []
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraQuocienteH [] (List.replicate (t + H / 2) .tick) []
        [] (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ false) := by
  induction H using Nat.strong_induction_on generalizing t teste with
  | h H ih =>
      cases H with
      | zero => rfl
      | succ H =>
          cases H with
          | zero => rfl
          | succ H =>
              rw [show 3 * ((H + 2) / 2) + 1 + (H + 2) % 2 =
                  (3 * (H / 2) + 1 + H % 2) + 1 + 1 + 1 by omega,
                Function.iterate_succ_apply, Function.iterate_succ_apply,
                Function.iterate_succ_apply]
              change casaBitsTick^[3 * (H / 2) + 1 + H % 2]
                (some (casaBitsCfg .divideH [] (.tick :: List.replicate t .tick) []
                  (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
                  buffer₁ buffer₂ true)) = _
              simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm,
                Nat.add_left_comm] using ih H (by omega) (t + 1) true

/-- Restauração do quociente `H/2` no primeiro contador. -/
private theorem casa_restauraQuocienteH_eval (q base k i : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * q + 1]
      (some (casaBitsCfg .restauraQuocienteH [] (List.replicate q UnaryFrameSym.tick) []
        (List.replicate base ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .comparaI [] [] [] (List.replicate (base + q) ())
        (List.replicate k ()) (List.replicate i ()) saida none buffer₂ teste) := by
  induction q generalizing base buffer₁ with
  | zero => rfl
  | succ q ih =>
      rw [show 2 * (q + 1) + 1 = (2 * q + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * q + 1]
        (some (casaBitsCfg .restauraQuocienteH [] (List.replicate q UnaryFrameSym.tick) []
          (() :: List.replicate base ()) (List.replicate k ()) (List.replicate i ()) saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 q] using
        ih (base + 1) (some .tick)

/-- Comparação `i < H`, guardando as unidades necessárias para restaurar ambos. -/
private theorem casa_comparaI_menor_eval (i H t k : ℕ) (hiH : i < H)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[4 * i + 2]
      (some (casaBitsCfg .comparaI [] (List.replicate t .tick) (List.replicate t .tick)
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .iEsgotou [] (List.replicate (t + i) .tick)
        (List.replicate (t + i) .tick) (List.replicate (H - i - 1) ())
        (List.replicate k ()) [] saida buffer₁ buffer₂ false) := by
  induction i generalizing H t teste with
  | zero =>
      cases H with
      | zero => omega
      | succ H => rfl
  | succ i ih =>
      cases H with
      | zero => omega
      | succ H =>
          rw [show 4 * (i + 1) + 2 = (4 * i + 2) + 1 + 1 + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change casaBitsTick^[4 * i + 2]
            (some (casaBitsCfg .comparaI [] (.tick :: List.replicate t .tick)
              (.tick :: List.replicate t .tick) (List.replicate H ())
              (List.replicate k ()) (List.replicate i ()) saida
              buffer₁ buffer₂ true)) = _
          simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm,
            Nat.add_left_comm] using ih H (t + 1) (by omega) true

/-- Comparação `H ≤ i`, preservando o novo valor `i-H`. -/
private theorem casa_comparaI_maior_eval (H i t k : ℕ) (hHi : H ≤ i)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[4 * H + 1]
      (some (casaBitsCfg .comparaI [] (List.replicate t .tick) (List.replicate t .tick)
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .hEsgotou [] (List.replicate (t + H) .tick)
        (List.replicate (t + H) .tick) [] (List.replicate k ())
        (List.replicate (i - H) ()) saida buffer₁ buffer₂ false) := by
  induction H generalizing i t teste with
  | zero => rfl
  | succ H ih =>
      cases i with
      | zero => omega
      | succ i =>
          rw [show 4 * (H + 1) + 1 = (4 * H + 1) + 1 + 1 + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change casaBitsTick^[4 * H + 1]
            (some (casaBitsCfg .comparaI [] (.tick :: List.replicate t .tick)
              (.tick :: List.replicate t .tick) (List.replicate H ())
              (List.replicate k ()) (List.replicate i ()) saida
              buffer₁ buffer₂ true)) = _
          simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm,
            Nat.add_left_comm] using ih i (t + 1) (by omega) true

/-- Restauração de `i` no ramo falso. -/
private theorem casa_restauraIFalse_eval (t baseI H K : ℕ)
    (trabalho₁ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraIFalse [] trabalho₁ (List.replicate t .tick)
        (List.replicate H ()) (List.replicate K ()) (List.replicate baseI ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraHFalse [] trabalho₁ [] (List.replicate H ())
        (List.replicate K ()) (List.replicate (baseI + t) ()) saida buffer₁ none teste) := by
  induction t generalizing baseI buffer₂ with
  | zero => rfl
  | succ t ih =>
      rw [show 2 * (t + 1) + 1 = (2 * t + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * t + 1]
        (some (casaBitsCfg .restauraIFalse [] trabalho₁ (List.replicate t .tick)
          (List.replicate H ()) (List.replicate K ()) (() :: List.replicate baseI ())
          saida buffer₁ (some .tick) teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 t] using
        ih (baseI + 1) (some .tick)

/-- Restauração de `H` no ramo falso. -/
private theorem casa_restauraHFalse_eval (t baseH i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraHFalse [] (List.replicate t .tick) []
        (List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .emiteFalse [] [] [] (List.replicate (baseH + t) ())
        (List.replicate K ()) (List.replicate i ()) saida none buffer₂ teste) := by
  induction t generalizing baseH buffer₁ with
  | zero => rfl
  | succ t ih =>
      rw [show 2 * (t + 1) + 1 = (2 * t + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * t + 1]
        (some (casaBitsCfg .restauraHFalse [] (List.replicate t .tick) []
          (() :: List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 t] using
        ih (baseH + 1) (some .tick)

/-- Descarte da duplicata de `i` no ramo verdadeiro. -/
private theorem casa_hEsgotou_eval (t H i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[t + 1]
      (some (casaBitsCfg .hEsgotou [] (List.replicate H .tick)
        (List.replicate t .tick) [] (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraHTrue [] (List.replicate H .tick) [] []
        (List.replicate K ()) (List.replicate i ()) saida buffer₁ none teste) := by
  induction t generalizing buffer₂ with
  | zero => rfl
  | succ t ih => rw [Function.iterate_succ_apply]; exact ih (some .tick)

/-- Restauração de `H` no ramo verdadeiro. -/
private theorem casa_restauraHTrue_eval (t baseH i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraHTrue [] (List.replicate t .tick) []
        (List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .emiteTrue [] [] [] (List.replicate (baseH + t) ())
        (List.replicate K ()) (List.replicate i ()) saida none buffer₂ teste) := by
  induction t generalizing baseH buffer₁ with
  | zero => rfl
  | succ t ih =>
      rw [show 2 * (t + 1) + 1 = (2 * t + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change casaBitsTick^[2 * t + 1]
        (some (casaBitsCfg .restauraHTrue [] (List.replicate t .tick) []
          (() :: List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 t] using
        ih (baseH + 1) (some .tick)

/-- Limpeza final de `H`. -/
private theorem casa_limpaHFinal_eval (H i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[H + 1]
      (some (casaBitsCfg .limpaHFinal [] [] [] (List.replicate H ()) []
        (List.replicate i ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .limpaIFinal [] [] [] [] [] (List.replicate i ())
        saida buffer₁ buffer₂ false) := by
  induction H generalizing teste with
  | zero => rfl
  | succ H ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Limpeza final do resíduo de `i`. -/
private theorem casa_limpaIFinal_eval (i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[i + 1]
      (some (casaBitsCfg .limpaIFinal [] [] [] [] [] (List.replicate i ())
        saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .termina [] [] [] [] [] [] saida
        buffer₁ buffer₂ false) := by
  induction i generalizing teste with
  | zero => rfl
  | succ i ih => rw [Function.iterate_succ_apply]; exact ih true

/-- Execução completa dos `k` bits, antes da reversão do codec de saída. -/
private theorem casaBits_eval (k H i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[casaBitsSteps k H i]
      (some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ())
        (List.replicate k ()) (List.replicate i ()) saida buffer₁ buffer₂ teste)) =
      some (haltCfg casaBitsProgram
        (codificaOpcaoBitsReversa (some (casaPorPotencia k H i)) ++ saida)) := by
  induction k generalizing H i saida buffer₁ buffer₂ teste with
  | zero =>
      have h0 : casaBitsTick^[1]
          (some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ()) []
            (List.replicate i ()) saida buffer₁ buffer₂ teste)) =
          some (casaBitsCfg .limpaHFinal [] [] [] (List.replicate H ()) []
            (List.replicate i ()) saida buffer₁ buffer₂ false) := by rfl
      have hH := casa_limpaHFinal_eval H i saida buffer₁ buffer₂ false
      have hI := casa_limpaIFinal_eval i saida buffer₁ buffer₂ false
      have hT : casaBitsTick^[1]
          (some (casaBitsCfg .termina [] [] [] [] [] [] saida
            buffer₁ buffer₂ false)) =
          some (casaBitsCfg .fim [] [] [] [] [] [] (none :: saida)
            buffer₁ buffer₂ false) := by rfl
      have hF : casaBitsTick^[1]
          (some (casaBitsCfg .fim [] [] [] [] [] [] (none :: saida)
            buffer₁ buffer₂ false)) =
          some (haltCfg casaBitsProgram (none :: saida)) := by rfl
      have h := casaBits_compor casaBitsTick
        (casaBits_compor casaBitsTick
          (casaBits_compor casaBitsTick (casaBits_compor casaBitsTick h0 hH) hI) hT) hF
      simpa [casaBitsSteps, casaPorPotencia, codificaOpcaoBitsReversa,
        Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using h
  | succ k ih =>
      have hmod : H % 2 + 2 * (H / 2) = H := Nat.mod_add_div H 2
      have hbit : casaBitsTick^[1]
          (some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ())
            (List.replicate (k + 1) ()) (List.replicate i ()) saida
            buffer₁ buffer₂ teste)) =
          some (casaBitsCfg .divideH [] [] [] (List.replicate H ())
            (List.replicate k ()) (List.replicate i ()) saida
            buffer₁ buffer₂ true) := by rfl
      have hD := casa_divideH_eval H 0 k i saida buffer₁ buffer₂ true
      simp only [Nat.zero_add] at hD
      have hQ := casa_restauraQuocienteH_eval (H / 2) 0 k i saida buffer₁ buffer₂ false
      simp only [Nat.zero_add] at hQ
      by_cases hi : i < H / 2
      · have hC := casa_comparaI_menor_eval i (H / 2) 0 k hi saida none buffer₂ false
        simp only [Nat.zero_add] at hC
        have hI0 : casaBitsTick^[1]
            (some (casaBitsCfg .iEsgotou [] (List.replicate i .tick)
              (List.replicate i .tick) (List.replicate (H / 2 - i - 1) ())
              (List.replicate k ()) [] saida none buffer₂ false)) =
            some (casaBitsCfg .restauraIFalse [] (List.replicate i .tick)
              (List.replicate i .tick) (List.replicate (H / 2 - i) ())
              (List.replicate k ()) [] saida none buffer₂ false) := by
          have hsub : H / 2 - i - 1 + 1 = H / 2 - i := by omega
          have hrep : () :: List.replicate (H / 2 - i - 1) () =
              List.replicate (H / 2 - i) () := by
            rw [← hsub]
            rfl
          have hstep : casaBitsTick^[1]
              (some (casaBitsCfg .iEsgotou [] (List.replicate i .tick)
                (List.replicate i .tick) (List.replicate (H / 2 - i - 1) ())
                (List.replicate k ()) [] saida none buffer₂ false)) =
              some (casaBitsCfg .restauraIFalse [] (List.replicate i .tick)
                (List.replicate i .tick) (() :: List.replicate (H / 2 - i - 1) ())
                (List.replicate k ()) [] saida none buffer₂ false) := by
            simp [casaBitsTick, casaBitsCfg, casaBitsProgram, initialCfg, step, stepOp, flip]
          simpa only [hrep] using hstep
        have hRI := casa_restauraIFalse_eval i 0 (H / 2 - i) k
          (List.replicate i .tick) saida none buffer₂ false
        simp only [Nat.zero_add] at hRI
        have hRH := casa_restauraHFalse_eval i (H / 2 - i) i k saida none none false
        rw [show H / 2 - i + i = H / 2 by omega] at hRH
        have hE : casaBitsTick^[1]
            (some (casaBitsCfg .emiteFalse [] [] [] (List.replicate (H / 2) ())
              (List.replicate k ()) (List.replicate i ()) saida none none false)) =
            some (casaBitsCfg .bitLoop [] [] [] (List.replicate (H / 2) ())
              (List.replicate k ()) (List.replicate i ()) (some false :: saida)
              none none false) := by rfl
        have hrec := ih (H / 2) i (some false :: saida) none none false
        have h00 := casaBits_compor casaBitsTick hbit hD
        have h01 := casaBits_compor casaBitsTick h00 hQ
        have h02 := casaBits_compor casaBitsTick h01 hC
        have h03 := casaBits_compor casaBitsTick h02 hI0
        have h04 := casaBits_compor casaBitsTick h03 hRI
        have h05 := casaBits_compor casaBitsTick h04 hRH
        have h06 := casaBits_compor casaBitsTick h05 hE
        have hAll := casaBits_compor casaBitsTick h06 hrec
        simp only [casaBitsSteps, casaPorPotencia, codificaOpcaoBitsReversa, hi,
          if_true, List.reverse_cons, List.map_cons, List.map_append,
          List.map_nil, List.append_assoc] at hAll ⊢
        convert hAll using 1
        · ring
        · rfl
      · have hHi : H / 2 ≤ i := by omega
        have hC := casa_comparaI_maior_eval (H / 2) i 0 k hHi saida none buffer₂ false
        simp only [Nat.zero_add] at hC
        have hClear := casa_hEsgotou_eval (H / 2) (H / 2) (i - H / 2) k
          saida none buffer₂ false
        have hRH := casa_restauraHTrue_eval (H / 2) 0 (i - H / 2) k saida none none false
        simp only [Nat.zero_add] at hRH
        have hE : casaBitsTick^[1]
            (some (casaBitsCfg .emiteTrue [] [] [] (List.replicate (H / 2) ())
              (List.replicate k ()) (List.replicate (i - H / 2) ()) saida
              none none false)) =
            some (casaBitsCfg .bitLoop [] [] [] (List.replicate (H / 2) ())
              (List.replicate k ()) (List.replicate (i - H / 2) ())
              (some true :: saida) none none false) := by rfl
        have hrec := ih (H / 2) (i - H / 2) (some true :: saida) none none false
        have h00 := casaBits_compor casaBitsTick hbit hD
        have h01 := casaBits_compor casaBitsTick h00 hQ
        have h02 := casaBits_compor casaBitsTick h01 hC
        have h03 := casaBits_compor casaBitsTick h02 hClear
        have h04 := casaBits_compor casaBitsTick h03 hRH
        have h05 := casaBits_compor casaBitsTick h04 hE
        have hAll := casaBits_compor casaBitsTick h05 hrec
        simp only [casaBitsSteps, casaPorPotencia, codificaOpcaoBitsReversa, hi,
          if_false, List.reverse_cons, List.map_cons, List.map_append,
          List.map_nil, List.append_assoc] at hAll ⊢
        convert hAll using 1
        · ring
        · rfl

/-- Relógio depois das cargas: detector, restauração/cargas no caso não saturado,
ou limpeza total no caso saturado. -/
def casaBitsDepoisCargaSteps (H k i B : ℕ) : ℕ :=
  if H < B + 1 then
    (2 * H + 2) + (B - H + 1) + (2 * H + 1) + (2 * k + 1) +
      (2 * i + 1) + casaBitsSteps k H i
  else
    (2 * (B + 1) + 2) + (H - (B + 1) - 1 + 1) + (H + 1) + 1 +
      (k + 1) + (i + 1) + 1 + 1

/-- Relógio builder total sobre `encodeUnaryFrame [H,k,i,B]`. -/
def casaBitsTotalSteps (H k i B : ℕ) : ℕ :=
  (3 * H + 1) + (2 * k + 1) + (2 * i + 1) + (2 * B + 1) + 1 +
    casaBitsDepoisCargaSteps H k i B

/-- Execução pública da máquina de detector e bits. -/
def casaBits_run (H k i B : ℕ) (hH : H ≤ B + 1) :
    EvalsToInTime (step casaBitsProgram)
      (initialCfg casaBitsProgram (encodeUnaryFrame [H, k, i, B]))
      (some (haltCfg casaBitsProgram
        (codificaOpcaoBitsReversa (casaPorPotenciaResposta k B H i))))
      (casaBitsTotalSteps H k i B) := by
  have h0 := casa_cargaH_eval H 0
    (List.replicate k UnaryFrameSym.tick ++ .separator :: encodeUnaryFrame [i, B]) [] none none false
  simp only [Nat.zero_add] at h0
  have h1 := casa_cargaK_eval k 0
    (List.replicate i .tick ++ .separator :: encodeUnaryFrame [B])
    (List.replicate H ()) (List.replicate H ()) [] (some .separator) none false
  simp only [Nat.zero_add] at h1
  have h2 := casa_cargaI_eval i 0 (List.replicate B .tick ++ [UnaryFrameSym.separator]) (List.replicate k UnaryFrameSym.tick)
    (List.replicate H ()) (List.replicate H ()) [] (some .separator) none false
  simp only [Nat.zero_add] at h2
  have h3 := casa_cargaB_eval B 0 (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick)
    (List.replicate H ()) (List.replicate H ()) [] (some .separator) none false
  simp only [Nat.zero_add] at h3
  simp only [encodeUnaryFrame, encodeUnaryFrameBlock, List.flatMap_cons,
    List.flatMap_nil, List.append_assoc, List.cons_append, List.nil_append] at h0 h1 h2 h3
  have h4 : casaBitsTick^[1]
      (some (casaBitsCfg .preparaDetector [] (List.replicate k UnaryFrameSym.tick)
        (List.replicate i .tick) (List.replicate H ()) (List.replicate H ())
        (List.replicate B ()) [] (some .separator) none false)) =
      some (casaBitsCfg .detector [] (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick)
        (List.replicate H ()) (List.replicate H ()) (List.replicate (B + 1) ())
        [] (some .separator) none false) := by rfl
  by_cases hmenor : H < B + 1
  · have hD := casa_detector_menor_eval H (B + 1) hmenor (List.replicate H ())
      (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick) [] (some .separator) none false
    rw [show B + 1 - H - 1 = B - H by omega] at hD
    have hBase := casa_limpaBaseRestante_eval (B - H) H
      (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick) [] (some .separator) none true
    have hR := casa_restauraH_eval H 0 (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick)
      [] (some .separator) none false
    simp only [Nat.zero_add] at hR
    have hK := casa_carregaK_eval k 0 (List.replicate H ()) (List.replicate i .tick)
      [] (some .separator) none false
    simp only [Nat.zero_add] at hK
    have hI := casa_carregaI_eval i 0 H k [] none false
    simp only [Nat.zero_add] at hI
    have hBits := casaBits_eval k H i [] none none false
    have h01 := casaBits_compor casaBitsTick h0 h1
    have h02 := casaBits_compor casaBitsTick h01 h2
    have h03 := casaBits_compor casaBitsTick h02 h3
    have h04 := casaBits_compor casaBitsTick h03 h4
    have h05 := casaBits_compor casaBitsTick h04 hD
    have h06 := casaBits_compor casaBitsTick h05 hBase
    have h07 := casaBits_compor casaBitsTick h06 hR
    have h08 := casaBits_compor casaBitsTick h07 hK
    have h09 := casaBits_compor casaBitsTick h08 hI
    have hAll := casaBits_compor casaBitsTick h09 hBits
    have hne : H ≠ B + 1 := by omega
    refine ⟨⟨casaBitsTotalSteps H k i B, ?_⟩, le_rfl⟩
    simp only [casaBitsTotalSteps, casaBitsDepoisCargaSteps, casaPorPotenciaResposta,
      hmenor, if_true] at hAll ⊢
    simp [casaBitsCfg, initialCfg, encodeUnaryFrame, encodeUnaryFrameBlock,
      casaBitsTick, List.append_assoc, hne, codificaOpcaoBitsReversa,
      show casaBitsProgram.main = CasaBitsLabel.cargaH from rfl] at hAll ⊢
    ring_nf at hAll ⊢
    exact hAll
  · have hHC : B + 1 ≤ H := by omega
    have hEq : H = B + 1 := by omega
    have hD := casa_detector_saturado_eval H (B + 1) hHC (List.replicate H ())
      (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick) [] (some .separator) none false
    have hO := casa_satLimpaOriginal_eval (H - (B + 1) - 1) H
      (List.replicate k UnaryFrameSym.tick) (List.replicate i .tick) [] (some .separator) none false
    have hC := casa_satLimpaCopia_eval H k i [] (some .separator) none false
    have hB0 := casa_satLimpaBase_eval 0 k i [] (some .separator) none false
    have hK0 := casa_satLimpaK_eval k i [] (some .separator) none false
    have hI0 := casa_satLimpaI_eval i [] none none false
    have hE : casaBitsTick^[1]
        (some (casaBitsCfg .satEmite [] [] [] [] [] [] [] none none false)) =
        some (casaBitsCfg .fim [] [] [] [] [] [] [none] none none false) := by rfl
    have hF : casaBitsTick^[1]
        (some (casaBitsCfg .fim [] [] [] [] [] [] [none] none none false)) =
        some (haltCfg casaBitsProgram [none]) := by rfl
    have h01 := casaBits_compor casaBitsTick h0 h1
    have h02 := casaBits_compor casaBitsTick h01 h2
    have h03 := casaBits_compor casaBitsTick h02 h3
    have h04 := casaBits_compor casaBitsTick h03 h4
    have h05 := casaBits_compor casaBitsTick h04 hD
    have h06 := casaBits_compor casaBitsTick h05 hO
    have h07 := casaBits_compor casaBitsTick h06 hC
    have h08 := casaBits_compor casaBitsTick h07 hB0
    have h09 := casaBits_compor casaBitsTick h08 hK0
    have h10 := casaBits_compor casaBitsTick h09 hI0
    have h11 := casaBits_compor casaBitsTick h10 hE
    have hAll := casaBits_compor casaBitsTick h11 hF
    refine ⟨⟨casaBitsTotalSteps H k i B, ?_⟩, le_rfl⟩
    simp only [casaBitsTotalSteps, casaBitsDepoisCargaSteps, casaPorPotenciaResposta,
      hEq, if_true] at hAll ⊢
    simp [casaBitsCfg, initialCfg, encodeUnaryFrame, encodeUnaryFrameBlock,
      casaBitsTick, List.append_assoc, codificaOpcaoBitsReversa] at hAll ⊢
    ring_nf at hAll ⊢
    exact hAll

/-- Cota quadrática folgada da recorrência de bits, incluindo índices fora da
faixa e os resíduos de halving. -/
theorem casaBitsSteps_le (k H i : ℕ) :
    casaBitsSteps k H i ≤ 16 * (k + 1) * (H + i + 2) ^ 2 := by
  induction k generalizing H i with
  | zero =>
      simp [casaBitsSteps]
      nlinarith [Nat.zero_le H, Nat.zero_le i]
  | succ k ih =>
      have hdiv : H / 2 ≤ H := Nat.div_le_self H 2
      have hmod : H % 2 < 2 := Nat.mod_lt _ (by omega)
      have hleft : (H / 2 + i + 2) ^ 2 ≤ (H + i + 2) ^ 2 :=
        Nat.pow_le_pow_left (by omega) 2
      have hright : (H / 2 + (i - H / 2) + 2) ^ 2 ≤ (H + i + 2) ^ 2 :=
        Nat.pow_le_pow_left (by omega) 2
      by_cases hi : i < H / 2
      · have hrec := ih (H / 2) i
        simp only [casaBitsSteps, hi, if_true]
        nlinarith [hrec, hleft]
      · have hrec := ih (H / 2) (i - H / 2)
        simp only [casaBitsSteps, hi, if_false]
        nlinarith [hrec, hright]

/-- Cota cúbica folgada de toda a execução, incluindo cargas, detector e
limpeza de saturação. -/
theorem casaBitsTotalSteps_le (H k i B : ℕ) (hH : H ≤ B + 1) :
    casaBitsTotalSteps H k i B ≤ 128 * (H + k + i + B + 5) ^ 3 := by
  have hbits := casaBitsSteps_le k H i
  have hpow : (H + i + 2) ^ 2 ≤ (H + k + i + B + 5) ^ 2 :=
    Nat.pow_le_pow_left (by omega) 2
  have hmul : (k + 1) * (H + i + 2) ^ 2 ≤
      (H + k + i + B + 5) * (H + k + i + B + 5) ^ 2 := by
    apply Nat.mul_le_mul
    · omega
    · exact hpow
  have hbits' : casaBitsSteps k H i ≤ 16 * (H + k + i + B + 5) ^ 3 := by
    calc
      casaBitsSteps k H i ≤ 16 * ((k + 1) * (H + i + 2) ^ 2) := by
        simpa [Nat.mul_assoc] using hbits
      _ ≤ 16 * ((H + k + i + B + 5) * (H + k + i + B + 5) ^ 2) :=
        Nat.mul_le_mul_left _ hmul
      _ = 16 * (H + k + i + B + 5) ^ 3 := by ring
  have hX : 1 ≤ H + k + i + B + 5 := by omega
  have hX2 : 1 ≤ (H + k + i + B + 5) ^ 2 := by
    simpa using Nat.pow_le_pow_left hX 2
  have hX3 : H + k + i + B + 5 ≤ (H + k + i + B + 5) ^ 3 := by
    calc
      H + k + i + B + 5 = (H + k + i + B + 5) * 1 := by simp
      _ ≤ (H + k + i + B + 5) * (H + k + i + B + 5) ^ 2 :=
        Nat.mul_le_mul_left _ hX2
      _ = (H + k + i + B + 5) ^ 3 := by ring
  have hBH : B - H ≤ B := by omega
  have hsub : H - (B + 1) - 1 + 1 ≤ H + 1 := by omega
  unfold casaBitsTotalSteps casaBitsDepoisCargaSteps
  by_cases h : H < B + 1 <;> simp only [h, if_true, if_false] <;>
    nlinarith [hX3, hBH, hsub]

/-- Entrada da versão TM2 restrita: além de `k,B,i`, carrega a testemunha
unária `H = potenciaLimitada k B`, que pode ser produzida pela máquina anterior. -/
inductive EntradaCasaLimitada where
  | intro (k b i h : ℕ) (potencia : h = potenciaLimitada k b)

/-- Projeção do campo `k`. -/
def EntradaCasaLimitada.k (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro k _ _ _ _ => k

/-- Projeção do campo `b`. -/
def EntradaCasaLimitada.b (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ b _ _ _ => b

/-- Projeção do campo `i`. -/
def EntradaCasaLimitada.i (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ _ i _ _ => i

/-- Projeção da potência carregada `h`. -/
def EntradaCasaLimitada.h (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ _ _ h _ => h

/-- Invariante da entrada restrita. -/
theorem EntradaCasaLimitada.potencia (e : EntradaCasaLimitada) :
    e.h = potenciaLimitada e.k e.b := by
  cases e with
  | intro k b i h p =>
      simpa [EntradaCasaLimitada.h, EntradaCasaLimitada.k, EntradaCasaLimitada.b] using p

/-- Codec finito da entrada restrita. -/
def codificaEntradaCasaLimitada (e : EntradaCasaLimitada) : List UnaryFrameSym :=
  encodeUnaryFrame [e.h, e.k, e.i, e.b]

/-- Contrato TM2 da casa com orçamento na entrada restrita.  O relógio é cúbico
no tamanho do frame; a composição que produz `H` não é escondida neste bloco. -/
noncomputable def casaNumericaLimitada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaCasaLimitada codificaOpcaoBits
      (fun e : EntradaCasaLimitada => casaNumericaLimitada e.k e.b e.i) := by
  let tempo : Polynomial ℕ := 128 * (Polynomial.X + 1) ^ 3
  let base : Turing.TM2ComputableInPolyTime codificaEntradaCasaLimitada id
      (fun e : EntradaCasaLimitada =>
        codificaOpcaoBitsReversa (casaNumericaLimitada e.k e.b e.i)) := by
    refine
      { tm := compile casaBitsProgram
        inputAlphabet := Equiv.refl _
        outputAlphabet := Equiv.refl _
        time := tempo
        outputsFun := ?_ }
    intro e
    have hlim : e.h ≤ e.b + 1 := by
      rw [e.potencia]
      exact potenciaLimitada_le e.k e.b
    have h := compile_evalsToInTime casaBitsProgram
      (casaBits_run e.h e.k e.i e.b hlim)
    have hresp : casaPorPotenciaResposta e.k e.b e.h e.i =
        casaNumericaLimitada e.k e.b e.i := by
      rw [e.potencia]
      exact casaPorPotenciaResposta_potenciaLimitada e.k e.b e.i
    simp only [compile, Equiv.refl]
    simp only [List.map_id]
    have hcompiled : Turing.TM2OutputsInTime (compile casaBitsProgram)
        (codificaEntradaCasaLimitada e)
        (some (codificaOpcaoBitsReversa (casaNumericaLimitada e.k e.b e.i)))
        (casaBitsTotalSteps e.h e.k e.i e.b) := by
      unfold Turing.TM2OutputsInTime
      simp only [Option.map_some]
      rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
      simpa [codificaEntradaCasaLimitada, hresp] using h
    refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
    have hb := casaBitsTotalSteps_le e.h e.k e.i e.b hlim
    simp [tempo, codificaEntradaCasaLimitada, Polynomial.eval_add,
      Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_ofNat,
      Polynomial.eval_X, Nat.add_assoc]
    ring_nf at hb ⊢
    exact hb
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch base
    (reverse_computableInPolyTime (Γ := Option Bool))
  let C := Classical.choice composed
  refine
    { tm := C.tm
      inputAlphabet := C.inputAlphabet
      outputAlphabet := C.outputAlphabet
      time := C.time
      outputsFun := ?_ }
  intro e
  have h := C.outputsFun e
  simpa only [Function.comp_def, id_eq, reverse_codificaOpcaoBitsReversa] using h

end CasaNumericaLimitada

section CasaSemTestemunha

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle do adaptador que seleciona `(k,B)` e descarta `i`. -/
inductive PotenciaPrepLabel : Type
  | cargaK | cargaKNo | pulaI | cargaB | cargaBNo | emiteB | emiteBNo | marca | emiteK | emiteKNo | fim
  deriving DecidableEq, Fintype

/-- Adaptador direto do frame `(k,i,B)` ao par `(k,B)` usado pela potência. -/
def potenciaPrepProgram : Program UnaryFrameSym (Option Unit) where
  Label := PotenciaPrepLabel
  main := .cargaK
  op
    | .cargaK => .popInput .pulaI fun s =>
        if s = .separator then .pulaI else .cargaKNo
    | .cargaKNo => .pushWork₁ .tick .cargaK
    | .pulaI => .popInput .cargaB fun s =>
        if s = .separator then .cargaB else .pulaI
    | .cargaB => .popInput .emiteB fun s =>
        if s = .separator then .emiteB else .cargaBNo
    | .cargaBNo => .pushWork₂ .tick .cargaB
    | .emiteB => .popWork₂ .marca fun _ => .emiteBNo
    | .emiteBNo => .pushOutput (some ()) .emiteB
    | .marca => .pushOutput none .emiteK
    | .emiteK => .popWork₁ .fim fun _ => .emiteKNo
    | .emiteKNo => .pushOutput (some ()) .emiteK
    | .fim => .halt

/-- Configuração do adaptador de potência. -/
def potenciaPrepCfg (rotulo : PotenciaPrepLabel) (entrada : List UnaryFrameSym)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Unit) := [])
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg potenciaPrepProgram :=
  { initialCfg potenciaPrepProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }

abbrev potenciaPrepTick : Option (BuilderCfg potenciaPrepProgram) →
    Option (BuilderCfg potenciaPrepProgram) :=
  flip Option.bind (step potenciaPrepProgram)

private theorem potenciaPrep_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem potenciaPrep_cargaK_eval (K base i B : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * K + 1]
      (some (potenciaPrepCfg .cargaK
        (List.replicate K .tick ++ .separator :: encodeUnaryFrame [i, B])
        (List.replicate base .tick) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .pulaI (encodeUnaryFrame [i, B])
        (List.replicate (base + K) .tick) [] saida (some .separator) buffer₂ teste) := by
  induction K generalizing base buffer₁ with
  | zero =>
      simp [potenciaPrepTick, potenciaPrepCfg, potenciaPrepProgram, initialCfg,
        step, stepOp, flip]
  | succ K ih =>
      rw [show 2 * (K + 1) + 1 = (2 * K + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaPrepTick^[2 * K + 1]
        (some (potenciaPrepCfg .cargaK
          (List.replicate K .tick ++ .separator :: encodeUnaryFrame [i, B])
          (.tick :: List.replicate base .tick) [] saida (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 K] using
        ih (base + 1) (some .tick)

private theorem potenciaPrep_pulaI_eval (i K B : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[i + 1]
      (some (potenciaPrepCfg .pulaI
        (List.replicate i .tick ++ .separator :: encodeUnaryFrame [B])
        (List.replicate K .tick) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .cargaB (encodeUnaryFrame [B])
        (List.replicate K .tick) [] saida (some .separator) buffer₂ teste) := by
  induction i generalizing buffer₁ with
  | zero =>
      simp [potenciaPrepTick, potenciaPrepCfg, potenciaPrepProgram, initialCfg,
        step, stepOp, flip]
  | succ i ih =>
      rw [Function.iterate_succ_apply]
      exact ih (some .tick)

private theorem potenciaPrep_cargaB_eval (B K base : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * B + 1]
      (some (potenciaPrepCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator])
        (List.replicate K .tick) (List.replicate base .tick) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .emiteB [] (List.replicate K .tick)
        (List.replicate (base + B) .tick) saida (some .separator) buffer₂ teste) := by
  induction B generalizing base buffer₁ with
  | zero =>
      simp [potenciaPrepTick, potenciaPrepCfg, potenciaPrepProgram, initialCfg,
        step, stepOp, flip]
  | succ B ih =>
      rw [show 2 * (B + 1) + 1 = (2 * B + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaPrepTick^[2 * B + 1]
        (some (potenciaPrepCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator])
          (List.replicate K .tick) (.tick :: List.replicate base .tick) saida
          (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 B] using
        ih (base + 1) (some .tick)

private theorem potenciaPrep_emiteB_eval (B K : ℕ) (saida : List (Option Unit))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * B + 1]
      (some (potenciaPrepCfg .emiteB [] (List.replicate K .tick)
        (List.replicate B .tick) saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .marca [] (List.replicate K .tick) []
        (List.replicate B (some ()) ++ saida) buffer₁ none teste) := by
  induction B generalizing saida buffer₂ with
  | zero => rfl
  | succ B ih =>
      rw [show 2 * (B + 1) + 1 = (2 * B + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaPrepTick^[2 * B + 1]
        (some (potenciaPrepCfg .emiteB [] (List.replicate K .tick)
          (List.replicate B .tick) (some () :: saida) buffer₁ (some .tick) teste)) = _
      simpa [List.replicate_succ', List.append_assoc] using
        ih (some () :: saida) (some .tick)

private theorem potenciaPrep_emiteK_eval (K : ℕ) (saida : List (Option Unit))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * K + 1]
      (some (potenciaPrepCfg .emiteK [] (List.replicate K .tick) [] saida
        buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .fim [] [] []
        (List.replicate K (some ()) ++ saida) none buffer₂ teste) := by
  induction K generalizing saida buffer₁ with
  | zero => rfl
  | succ K ih =>
      rw [show 2 * (K + 1) + 1 = (2 * K + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaPrepTick^[2 * K + 1]
        (some (potenciaPrepCfg .emiteK [] (List.replicate K .tick) []
          (some () :: saida) (some .tick) buffer₂ teste)) = _
      simpa [List.replicate_succ', List.append_assoc] using
        ih (some () :: saida) (some .tick)

/-- Relógio exato do adaptador `(k,i,B) ↦ (k,B)`. -/
def potenciaPrepSteps (k i B : ℕ) : ℕ := 4 * k + 4 * B + i + 7

/-- Execução do adaptador de potência. -/
def potenciaPrep_run (k i B : ℕ) :
    EvalsToInTime (step potenciaPrepProgram)
      (initialCfg potenciaPrepProgram (encodeUnaryFrame [k, i, B]))
      (some (haltCfg potenciaPrepProgram
        (Fronteira418.parListas Unit (List.replicate k ()) (List.replicate B ()))))
      (potenciaPrepSteps k i B) := by
  have hK := potenciaPrep_cargaK_eval k 0 i B [] none none false
  simp only [Nat.zero_add] at hK
  have hI := potenciaPrep_pulaI_eval i k B [] (some .separator) none false
  have hB := potenciaPrep_cargaB_eval B k 0 [] (some .separator) none false
  simp only [Nat.zero_add] at hB
  simp only [encodeUnaryFrame, encodeUnaryFrameBlock, List.flatMap_cons,
    List.flatMap_nil, List.append_assoc, List.cons_append, List.nil_append] at hK hI hB
  have hEB := potenciaPrep_emiteB_eval B k [] (some .separator) none false
  simp only [List.append_nil] at hEB
  have hM : potenciaPrepTick^[1]
      (some (potenciaPrepCfg .marca [] (List.replicate k UnaryFrameSym.tick) []
        (List.replicate B (some ())) (some .separator) none false)) =
      some (potenciaPrepCfg .emiteK [] (List.replicate k UnaryFrameSym.tick) []
        (none :: List.replicate B (some ())) (some .separator) none false) := by rfl
  have hEK := potenciaPrep_emiteK_eval k (none :: List.replicate B (some ()))
    (some .separator) none false
  have hF : potenciaPrepTick^[1]
      (some (potenciaPrepCfg .fim [] [] []
        (List.replicate k (some ()) ++ (none :: List.replicate B (some ())))
        none none false)) =
      some (haltCfg potenciaPrepProgram
        (List.replicate k (some ()) ++ (none :: List.replicate B (some ())))) := by rfl
  have h := potenciaPrep_compor potenciaPrepTick
    (potenciaPrep_compor potenciaPrepTick
      (potenciaPrep_compor potenciaPrepTick
        (potenciaPrep_compor potenciaPrepTick
          (potenciaPrep_compor potenciaPrepTick
            (potenciaPrep_compor potenciaPrepTick hK hI) hB) hEB) hM) hEK) hF
  let n : ℕ := 1 + (2 * k + 1 + (1 + (2 * B + 1 +
    (2 * B + 1 + (i + 1 + (2 * k + 1))))))
  refine ⟨⟨n, ?_⟩, ?_⟩
  · simpa [n, potenciaPrepCfg, initialCfg, Fronteira418.parListas,
      encodeUnaryFrame, encodeUnaryFrameBlock, List.append_assoc,
      potenciaPrepProgram, potenciaPrepTick, flip] using h
  · simp [n, potenciaPrepSteps]
    omega

/-- Toda lista de `Unit` é sua reconstrução unária pelo comprimento. -/
private theorem list_unit_replicate (xs : List Unit) : List.replicate xs.length () = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.replicate_succ, ih]

/-- A seleção `(k,i,B) ↦ (k,B)` tem relógio polinomial explícito. -/
noncomputable def potenciaPrep_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      (fun p : List Unit × List Unit => Fronteira418.parListas Unit p.1 p.2)
      (fun p : List Unit × (List Unit × List Unit) => (p.1, p.2.2)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 8
  refine
    { tm := compile potenciaPrepProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ks, is, Bs⟩
  have h := compile_evalsToInTime potenciaPrepProgram
    (potenciaPrep_run ks.length is.length Bs.length)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile potenciaPrepProgram)
      (entradaCasaFrame ks is Bs)
      (some (Fronteira418.parListas Unit ks Bs)) (potenciaPrepSteps ks.length is.length Bs.length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    simpa [entradaCasaFrame_eq, list_unit_replicate] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, potenciaPrepSteps, entradaCasaFrame, entradaCasa,
    List.length_append, List.length_map, List.length_cons, List.length_nil,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]
  omega

/-- Controle da transformação de uma lista unária em um bloco com separador. -/
inductive PotenciaBlocoLabel : Type
  | move | marca | emite | emiteNo | fim
  deriving DecidableEq, Fintype

/-- Adaptador linear `xs ↦ encodeUnaryFrameBlock xs.length`. -/
def potenciaBlocoProgram : Program Unit UnaryFrameSym where
  Label := PotenciaBlocoLabel
  main := .move
  op
    | .move => .moveInputWork₁ .marca fun _ => .move
    | .marca => .pushOutput .separator .emite
    | .emite => .popWork₁ .fim fun _ => .emiteNo
    | .emiteNo => .pushOutput .tick .emite
    | .fim => .halt

/-- Configuração do adaptador de bloco. -/
def potenciaBlocoCfg (rotulo : PotenciaBlocoLabel) (entrada : List Unit)
    (trabalho : List Unit) (saida : List UnaryFrameSym := [])
    (buffer : Option Unit := none) (teste : Bool := false) :
    BuilderCfg potenciaBlocoProgram :=
  { initialCfg potenciaBlocoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    work₁ := trabalho }

abbrev potenciaBlocoTick : Option (BuilderCfg potenciaBlocoProgram) →
    Option (BuilderCfg potenciaBlocoProgram) :=
  flip Option.bind (step potenciaBlocoProgram)

private theorem potenciaBloco_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem potenciaBloco_move_eval (n base : ℕ) (saida : List UnaryFrameSym)
    (buffer : Option Unit) (teste : Bool) :
    potenciaBlocoTick^[n + 1]
      (some (potenciaBlocoCfg .move (List.replicate n ())
        (List.replicate base ()) saida buffer teste)) =
      some (potenciaBlocoCfg .marca [] (List.replicate (base + n) ())
        saida none teste) := by
  induction n generalizing base buffer with
  | zero =>
      simp [potenciaBlocoTick, potenciaBlocoCfg, potenciaBlocoProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      change potenciaBlocoTick^[n + 1]
        (some (potenciaBlocoCfg .move (List.replicate n ())
          (() :: List.replicate base ()) saida (some ()) teste)) = _
      simpa [List.replicate_succ, Nat.add_assoc, Nat.add_comm 1 n] using
        ih (base + 1) (some ())

private theorem potenciaBloco_emite_eval (n : ℕ) (saida : List UnaryFrameSym)
    (buffer : Option Unit) (teste : Bool) :
    potenciaBlocoTick^[2 * n + 1]
      (some (potenciaBlocoCfg .emite [] (List.replicate n ()) saida buffer teste)) =
      some (potenciaBlocoCfg .fim [] [] (List.replicate n .tick ++ saida)
        none teste) := by
  induction n generalizing saida buffer with
  | zero => rfl
  | succ n ih =>
      rw [show 2 * (n + 1) + 1 = (2 * n + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change potenciaBlocoTick^[2 * n + 1]
        (some (potenciaBlocoCfg .emite [] (List.replicate n ())
          (.tick :: saida) (some ()) teste)) = _
      simpa [List.replicate_succ', List.append_assoc] using ih (.tick :: saida) (some ())

/-- Relógio do adaptador de bloco unário. -/
def potenciaBlocoSteps (n : ℕ) : ℕ := 3 * n + 4

/-- Execução do adaptador de bloco unário. -/
def potenciaBloco_run (n : ℕ) :
    EvalsToInTime (step potenciaBlocoProgram)
      (initialCfg potenciaBlocoProgram (List.replicate n ()))
      (some (haltCfg potenciaBlocoProgram (encodeUnaryFrameBlock n)))
      (potenciaBlocoSteps n) := by
  have hM := potenciaBloco_move_eval n 0 [] none false
  simp only [Nat.zero_add] at hM
  have hSep : potenciaBlocoTick^[1]
      (some (potenciaBlocoCfg .marca [] (List.replicate n ()) [] none false)) =
      some (potenciaBlocoCfg .emite [] (List.replicate n ()) [UnaryFrameSym.separator] none false) := by rfl
  have hE := potenciaBloco_emite_eval n [UnaryFrameSym.separator] none false
  have hF : potenciaBlocoTick^[1]
      (some (potenciaBlocoCfg .fim [] [] (List.replicate n .tick ++ [UnaryFrameSym.separator]) none false)) =
      some (haltCfg potenciaBlocoProgram (List.replicate n .tick ++ [UnaryFrameSym.separator])) := by rfl
  have h := potenciaBloco_compor potenciaBlocoTick
    (potenciaBloco_compor potenciaBlocoTick
      (potenciaBloco_compor potenciaBlocoTick hM hSep) hE) hF
  let nSteps : ℕ := 1 + (2 * n + 1 + (1 + (n + 1)))
  refine ⟨⟨nSteps, ?_⟩, ?_⟩
  · simpa [nSteps, potenciaBlocoCfg, initialCfg, potenciaBlocoProgram,
      potenciaBlocoTick, flip, encodeUnaryFrameBlock, List.append_assoc] using h
  · simp [nSteps, potenciaBlocoSteps]
    omega

/-- A transformação da potência em bloco unário tem relógio polinomial. -/
noncomputable def potenciaParaBloco_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (fun xs : List Unit => encodeUnaryFrameBlock xs.length) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 5
  refine
    { tm := compile potenciaBlocoProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro xs
  have h := compile_evalsToInTime potenciaBlocoProgram (potenciaBloco_run xs.length)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile potenciaBlocoProgram)
      xs (some (encodeUnaryFrameBlock xs.length)) (potenciaBlocoSteps xs.length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    simpa [list_unit_replicate] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, potenciaBlocoSteps, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_ofNat, Polynomial.eval_X]
  omega

/-- Interface pública sem `H`: a máquina adaptadora constrói internamente a
entrada restrita e a prova `rfl` corresponde à saída da TM2 de potência. -/
noncomputable def casaNumericaLimitada_semTestemunha_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      codificaOpcaoBits
      (fun p : List Unit × (List Unit × List Unit) =>
        casaNumericaLimitada p.1.length p.2.2.length p.2.1.length) := by
  let e0 := fun p : List Unit × (List Unit × List Unit) =>
    entradaCasaFrame p.1 p.2.1 p.2.2
  let P0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    potenciaPrep_computaEmTempoPolinomial potenciaLimitada_computaEmTempoPolinomial
  let P1 := Classical.choice P0
  let P2 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch P1
    potenciaParaBloco_computaEmTempoPolinomial
  let PB := Classical.choice P2
  let F0 := scanCopy_computableInPolyTime (Γ := UnaryFrameSym)
  let F : Turing.TM2ComputableInPolyTime e0 id e0 := by
    refine
      { tm := F0.tm
        inputAlphabet := F0.inputAlphabet
        outputAlphabet := F0.outputAlphabet
        time := F0.time
        outputsFun := ?_ }
    intro p
    exact F0.outputsFun (e0 p)
  let J := fixedPairSameInputConcat_computableInPolyTime
    (fun s : UnaryFrameSym => (s, s)) (fun a _ => a) (by intro s; rfl) PB F
  let A : Turing.TM2ComputableInPolyTime e0 codificaEntradaCasaLimitada
      (fun p : List Unit × (List Unit × List Unit) =>
        EntradaCasaLimitada.intro p.1.length p.2.2.length p.2.1.length
          (potenciaLimitada p.1.length p.2.2.length) rfl) := by
    refine
      { tm := J.tm
        inputAlphabet := J.inputAlphabet
        outputAlphabet := J.outputAlphabet
        time := J.time
        outputsFun := ?_ }
    intro p
    have h := J.outputsFun p
    simpa [e0, codificaEntradaCasaLimitada, entradaCasaFrame_eq, Function.comp_def,
      encodeUnaryFrame, encodeUnaryFrameBlock, List.append_assoc,
      EntradaCasaLimitada.h, EntradaCasaLimitada.k, EntradaCasaLimitada.i,
      EntradaCasaLimitada.b] using h
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    casaNumericaLimitada_computaEmTempoPolinomial
  let C := Classical.choice C0
  refine
    { tm := C.tm
      inputAlphabet := C.inputAlphabet
      outputAlphabet := C.outputAlphabet
      time := C.time
      outputsFun := ?_ }
  intro p
  have h := C.outputsFun p
  simpa [e0, Function.comp_def, EntradaCasaLimitada.h, EntradaCasaLimitada.k,
    EntradaCasaLimitada.i, EntradaCasaLimitada.b] using h

end CasaSemTestemunha

section ParserFormulaTotal

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Fases finitas do parser: cláusula, literal, após `fimF`, testemunha ou
inválido. -/
inductive ParserFormulaFase : Type
  | clausula | literal | depoisFormula | testemunha | invalido
  deriving DecidableEq, Fintype

/-- Estado semântico completo; a TM2 usará apenas a fase e o bit de testemunha
não vazia, nunca os índices ou as listas como controle finito. -/
structure ParserFormulaEstado where
  fase : ParserFormulaFase
  polaridade : Bool
  indice : ℕ
  atual : List (ℕ × Bool)
  clausulas : FormulaCrua
  bits : List Bool

/-- Estado inicial: fórmula ainda não terminada, nenhum bit de testemunha. -/
def parserFormulaInicial : ParserFormulaEstado :=
  ⟨.clausula, false, 0, [], [], []⟩

/-- Transição total do parser, incluindo todos os casos inválidos. -/
def parserFormulaPasso (s : ParserFormulaEstado) : Simbolo → ParserFormulaEstado
  | .litT =>
      match s.fase with
      | .clausula => { s with fase := .literal, polaridade := true, indice := 0 }
      | .literal =>
          { s with fase := .literal, atual := ((s.indice, s.polaridade) :: s.atual), polaridade := true, indice := 0 }
      | _ => { s with fase := .invalido }
  | .litF =>
      match s.fase with
      | .clausula => { s with fase := .literal, polaridade := false, indice := 0 }
      | .literal =>
          { s with fase := .literal, atual := ((s.indice, s.polaridade) :: s.atual), polaridade := false, indice := 0 }
      | _ => { s with fase := .invalido }
  | .tick =>
      match s.fase with
      | .literal => { s with indice := s.indice + 1 }
      | _ => { s with fase := .invalido }
  | .fimC =>
      match s.fase with
      | .clausula =>
          { s with clausulas := s.atual :: s.clausulas, atual := [] }
      | .literal =>
          { s with fase := .clausula, clausulas := ((s.indice, s.polaridade) :: s.atual) :: s.clausulas, atual := [] }
      | _ => { s with fase := .invalido }
  | .fimF =>
      match s.fase with
      | .clausula => { s with fase := .depoisFormula }
      | _ => { s with fase := .invalido }
  | .sep =>
      match s.fase with
      | .depoisFormula => { s with fase := .testemunha }
      | _ => { s with fase := .invalido }
  | .um =>
      match s.fase with
      | .testemunha => { s with bits := true :: s.bits }
      | _ => { s with fase := .invalido }
  | .zero =>
      match s.fase with
      | .testemunha => { s with bits := false :: s.bits }
      | _ => { s with fase := .invalido }

/-- Parser público total.  A aceitação exige fim de fórmula, separador e
testemunha vazia. -/
def decodificaSoFormulaTotal (word : List Simbolo) : Option FormulaCrua :=
  let s := word.foldl parserFormulaPasso parserFormulaInicial
  if s.fase = .testemunha then
    if s.bits = [] then some (s.clausulas.reverse.map List.reverse) else none
  else
    none

/-- Código finito da resposta; `none` e `some []` são distintos. -/
def codificaRespostaParser : Option FormulaCrua → List (Option Simbolo)
  | none => [none]
  | some f => (codificaSoFormula f).map some ++ [none]

/-- Prefixo de cláusulas já terminadas, antes de `fimF`. -/
def parserClausulasPrefixo (cs : FormulaCrua) : List Simbolo :=
  cs.reverse.flatMap fun C => codificaClausula C.reverse

/-- Invariante de prefixo: cada estado não inválido descreve exatamente a palavra
lida até agora. -/
def parserFormulaPrefixo (s : ParserFormulaEstado) : Option (List Simbolo) :=
  match s.fase with
  | .clausula =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral)
  | .literal =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++
          codificaLiteral (s.indice, s.polaridade))
  | .depoisFormula =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++ [.fimF])
  | .testemunha =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++ [.fimF, .sep] ++
          codificaBits s.bits.reverse)
  | .invalido => none

/-- Antes da fase de testemunha não há bits acumulados. -/
def parserFormulaBitsOk (s : ParserFormulaEstado) : Prop :=
  match s.fase with
  | .testemunha | .invalido => True
  | _ => s.bits = []

/-- A transição válida acrescenta exatamente o símbolo lido ao prefixo. -/
theorem parserFormulaPrefixo_passo (s : ParserFormulaEstado) (a : Simbolo)
    (hnew : (parserFormulaPasso s a).fase ≠ .invalido)
    (hbits : parserFormulaBitsOk s) :
    parserFormulaPrefixo (parserFormulaPasso s a) =
      (parserFormulaPrefixo s).map (fun w => w ++ [a]) := by
  cases a <;> cases hf : s.fase <;>
    simp_all [parserFormulaPasso, parserFormulaPrefixo, parserFormulaBitsOk,
      parserClausulasPrefixo, codificaLiteral, codificaClausula, codificaBits,
      List.reverse_cons, List.flatMap_append, List.append_assoc,
      List.replicate_succ']

/-- O estado inválido permanece inválido sob qualquer continuação. -/
theorem parserFormulaInvalido_foldl (rest : List Simbolo) (s : ParserFormulaEstado)
    (hs : s.fase = .invalido) : (rest.foldl parserFormulaPasso s).fase = .invalido := by
  induction rest generalizing s with
  | nil => exact hs
  | cons a rest ih =>
      simp only [List.foldl_cons]
      apply ih
      cases a <;> simp [parserFormulaPasso, hs]

/-- A condição sobre bits é preservada por qualquer transição válida. -/
theorem parserFormulaBitsOk_passo (s : ParserFormulaEstado) (a : Simbolo)
    (hnew : (parserFormulaPasso s a).fase ≠ .invalido)
    (hbits : parserFormulaBitsOk s) : parserFormulaBitsOk (parserFormulaPasso s a) := by
  cases a <;> cases hfs : s.fase <;>
    simp_all [parserFormulaPasso, parserFormulaBitsOk]

/-- O prefixo de uma continuação válida é a palavra anterior concatenada a ela. -/
theorem parserFormulaPrefixo_foldl (rest : List Simbolo) :
    ∀ (s : ParserFormulaEstado) (w : List Simbolo),
      parserFormulaPrefixo s = some w → parserFormulaBitsOk s →
      (rest.foldl parserFormulaPasso s).fase ≠ .invalido →
      parserFormulaPrefixo (rest.foldl parserFormulaPasso s) = some (w ++ rest) := by
  induction rest with
  | nil => intro s w h _ _; simpa using h
  | cons a rest ih =>
      intro s w h hbits hvalid
      simp only [List.foldl_cons]
      have hnew : (parserFormulaPasso s a).fase ≠ .invalido := by
        intro hinv
        apply hvalid
        exact parserFormulaInvalido_foldl rest _ hinv
      have hbitsNext := parserFormulaBitsOk_passo s a hnew hbits
      have hnext : parserFormulaPrefixo (parserFormulaPasso s a) = some (w ++ [a]) := by
        rw [parserFormulaPrefixo_passo s a hnew hbits, h]
        rfl
      simpa [List.append_assoc] using
        ih (parserFormulaPasso s a) (w ++ [a]) hnext hbitsNext hvalid

/-- A palavra lida desde o estado inicial é exatamente o prefixo de um estado
final não inválido. -/
theorem parserFormulaPrefixo_total (word : List Simbolo)
    (hvalid : (word.foldl parserFormulaPasso parserFormulaInicial).fase ≠ .invalido) :
    parserFormulaPrefixo (word.foldl parserFormulaPasso parserFormulaInicial) =
      some word := by
  apply parserFormulaPrefixo_foldl word parserFormulaInicial [] rfl _ hvalid
  simp [parserFormulaBitsOk, parserFormulaInicial]

/-- Fora de uma cláusula/literal em construção, `atual` já foi esvaziado. -/
def parserFormulaAtualOk (s : ParserFormulaEstado) : Prop :=
  match s.fase with
  | .clausula | .depoisFormula | .testemunha => s.atual = []
  | _ => True

/-- Essa invariante é preservada por toda transição, inclusive as inválidas. -/
theorem parserFormulaAtualOk_passo (s : ParserFormulaEstado) (a : Simbolo)
    (h : parserFormulaAtualOk s) : parserFormulaAtualOk (parserFormulaPasso s a) := by
  cases a <;> cases hf : s.fase <;>
    simp_all [parserFormulaPasso, parserFormulaAtualOk]

/-- A invariante de `atual` vale após qualquer palavra. -/
theorem parserFormulaAtualOk_foldl (word : List Simbolo) :
    ∀ s, parserFormulaAtualOk s → parserFormulaAtualOk (word.foldl parserFormulaPasso s) := by
  induction word with
  | nil => intro s h; exact h
  | cons a word ih =>
      intro s h
      exact ih (parserFormulaPasso s a) (parserFormulaAtualOk_passo s a h)

/-- Todo aceite do parser é literalmente a codificação pública da fórmula
reconhecida, sem palavras inválidas aceitas acidentalmente. -/
theorem decodificaSoFormulaTotal_eq_some {word : List Simbolo} {f : FormulaCrua}
    (h : decodificaSoFormulaTotal word = some f) : word = codificaSoFormula f := by
  let s := word.foldl parserFormulaPasso parserFormulaInicial
  have hAtualOk : parserFormulaAtualOk s :=
    parserFormulaAtualOk_foldl word parserFormulaInicial (by
      simp [parserFormulaAtualOk, parserFormulaInicial])
  unfold decodificaSoFormulaTotal at h
  change (if s.fase = .testemunha then
    if s.bits = [] then some (s.clausulas.reverse.map List.reverse) else none
    else none) = some f at h
  by_cases hfase : s.fase = .testemunha
  · by_cases hbits : s.bits = []
    · have hAtual : s.atual = [] := by
        simpa [parserFormulaAtualOk, hfase] using hAtualOk
      have hout : s.clausulas.reverse.map List.reverse = f := by
        simpa [hfase, hbits] using h
      have hp := parserFormulaPrefixo_total word (by
        change s.fase ≠ .invalido
        simp [hfase])
      change parserFormulaPrefixo s = some word at hp
      simp [parserFormulaPrefixo, hfase, hbits, hAtual,
        parserClausulasPrefixo, codificaSoFormula, codificaEntrada, codificaFormula,
        codificaBits, List.append_assoc] at hp ⊢
      have hmap := congrArg (fun l : FormulaCrua => l.flatMap codificaClausula) hout
      simp only [List.flatMap_map] at hmap
      exact hp.symm.trans (congrArg (fun w => w ++ [Simbolo.fimF, Simbolo.sep]) hmap)
    · simp [hfase, hbits] at h
  · simp [hfase] at h

/-- Ticks incrementam o índice de um literal em construção. -/
theorem parserFormulaTicks_exec (i : ℕ) :
    ∀ s : ParserFormulaEstado, s.fase = .literal →
      (List.replicate i Simbolo.tick).foldl parserFormulaPasso s =
        { s with indice := s.indice + i } := by
  induction i with
  | zero => intro s _; simp
  | succ i ih =>
      intro s hf
      simp only [List.replicate_succ, List.foldl_cons]
      rw [parserFormulaPasso, hf]
      let s' : ParserFormulaEstado := { s with indice := s.indice + 1 }
      have hs' : s'.fase = .literal := by simp [s', hf]
      simpa [s', hf, Nat.add_assoc, Nat.add_comm 1 i] using ih s' hs'

/-- Um literal encontrado durante outro literal arquiva o anterior e começa um
novo índice. -/
theorem parserFormulaLiteral_literal (i : ℕ) (b : Bool) (s : ParserFormulaEstado)
    (hf : s.fase = .literal) :
    (codificaLiteral (i, b)).foldl parserFormulaPasso s =
      { fase := .literal, polaridade := b, indice := i,
        atual := (s.indice, s.polaridade) :: s.atual,
        clausulas := s.clausulas, bits := s.bits } := by
  cases b <;>
    simp [codificaLiteral, List.foldl_cons, parserFormulaPasso, hf,
      parserFormulaTicks_exec]

/-- O primeiro literal de uma cláusula começa sem arquivar outro literal. -/
theorem parserFormulaLiteral_clausula (i : ℕ) (b : Bool) (s : ParserFormulaEstado)
    (hf : s.fase = .clausula) :
    (codificaLiteral (i, b)).foldl parserFormulaPasso s =
      { fase := .literal, polaridade := b, indice := i,
        atual := s.atual, clausulas := s.clausulas, bits := s.bits } := by
  cases b <;>
    simp [codificaLiteral, List.foldl_cons, parserFormulaPasso, hf,
      parserFormulaTicks_exec]

/-- Processa o restante de uma cláusula e seu `fimC`, preservando a ordem inversa
usada pelo acumulador. -/
theorem parserFormulaRestoClausula_exec (rest : List (ℕ × Bool)) :
    ∀ s : ParserFormulaEstado, s.fase = .literal →
      ∃ pol idx,
        (rest.flatMap codificaLiteral ++ [Simbolo.fimC]).foldl parserFormulaPasso s =
          { fase := .clausula, polaridade := pol,
            indice := idx, atual := [],
            clausulas := (rest.reverse ++ [(s.indice, s.polaridade)] ++ s.atual) ::
              s.clausulas,
            bits := s.bits } := by
  induction rest with
  | nil => intro s hf; exact ⟨s.polaridade, s.indice, by simp [parserFormulaPasso, hf]⟩
  | cons p rest ih =>
      intro s hf
      rcases p with ⟨i, b⟩
      simp only [List.flatMap_cons, List.cons_append, List.append_assoc,
        List.foldl_append]
      rw [parserFormulaLiteral_literal i b s hf]
      let s' : ParserFormulaEstado :=
        { fase := .literal, polaridade := b, indice := i,
          atual := (s.indice, s.polaridade) :: s.atual,
          clausulas := s.clausulas, bits := s.bits }
      have hs' : s'.fase = .literal := rfl
      obtain ⟨pol, idx, hrest⟩ := ih s' hs'
      refine ⟨pol, idx, ?_⟩
      simpa [s', List.reverse_cons, List.append_assoc] using hrest

/-- Processa uma cláusula completa, com uma configuração final explícita a menos
da polaridade e do índice irrelevantes para a próxima cláusula. -/
theorem parserFormulaClausula_exec (C : List (ℕ × Bool)) (s : ParserFormulaEstado)
    (hf : s.fase = .clausula) :
    ∃ pol idx,
      (codificaClausula C).foldl parserFormulaPasso s =
        ⟨.clausula, pol, idx, [], (C.reverse ++ s.atual) :: s.clausulas, s.bits⟩ := by
  cases C with
  | nil =>
      refine ⟨s.polaridade, s.indice, ?_⟩
      simp [codificaClausula, parserFormulaPasso, hf]
  | cons p C =>
      rcases p with ⟨i, b⟩
      simp only [codificaClausula, List.flatMap_cons,
        List.append_assoc, List.foldl_append]
      rw [parserFormulaLiteral_clausula i b s hf]
      let s' : ParserFormulaEstado :=
        { fase := .literal, polaridade := b, indice := i,
          atual := s.atual, clausulas := s.clausulas, bits := s.bits }
      have hs' : s'.fase = .literal := rfl
      obtain ⟨pol, idx, hrest⟩ := parserFormulaRestoClausula_exec C s' hs'
      refine ⟨pol, idx, ?_⟩
      simpa [s', List.reverse_cons, List.append_assoc] using hrest

/-- Processa uma lista de cláusulas, acumulando suas reversas na ordem inversa. -/
theorem parserFormulaClausulas_exec (fs : FormulaCrua) :
    ∀ (pol : Bool) (idx : ℕ) (cs : FormulaCrua),
      ∃ pol' idx',
        (fs.flatMap codificaClausula).foldl parserFormulaPasso
          ⟨.clausula, pol, idx, [], cs, []⟩ =
        ⟨.clausula, pol', idx', [], (fs.map List.reverse).reverse ++ cs, []⟩ := by
  induction fs with
  | nil => intro pol idx cs; exact ⟨pol, idx, rfl⟩
  | cons C fs ih =>
      intro pol idx cs
      obtain ⟨pol₁, idx₁, hC⟩ := parserFormulaClausula_exec C
        ⟨.clausula, pol, idx, [], cs, []⟩ rfl
      obtain ⟨pol₂, idx₂, hfs⟩ := ih pol₁ idx₁ (C.reverse :: cs)
      refine ⟨pol₂, idx₂, ?_⟩
      simp only [List.flatMap_cons, List.foldl_append]
      rw [hC]
      simpa [List.reverse_cons, List.append_assoc] using hfs

/-- Round-trip público e total: toda fórmula codificada é recuperada exatamente. -/
theorem decodificaSoFormulaTotal_canonico (f : FormulaCrua) :
    decodificaSoFormulaTotal (codificaSoFormula f) = some f := by
  obtain ⟨pol, idx, h⟩ := parserFormulaClausulas_exec f false 0 []
  simp [decodificaSoFormulaTotal, codificaSoFormula, codificaEntrada, codificaFormula,
    codificaBits, List.foldl_append, h, parserFormulaPasso, parserFormulaInicial,
    List.map_map, List.reverse_reverse]

/-- Projeção finita do parser: apenas a fase e o predicado `bits = []` são
necessários para decidir a aceitação. -/
def parserFormulaResumoPasso (fase : ParserFormulaFase) (bitsVazios : Bool)
    (a : Simbolo) : ParserFormulaFase × Bool :=
  let s := parserFormulaPasso
    { fase := fase, polaridade := false, indice := 0, atual := [],
      clausulas := [], bits := if bitsVazios then [] else [false] } a
  (s.fase, s.bits.isEmpty)

/-- A projeção finita calcula exatamente a fase e o estado dos bits do parser
completo, sem armazenar índices ou cláusulas na etiqueta. -/
theorem parserFormulaResumoPasso_correto (s : ParserFormulaEstado) (a : Simbolo) :
    parserFormulaResumoPasso s.fase s.bits.isEmpty a =
      ((parserFormulaPasso s a).fase, (parserFormulaPasso s a).bits.isEmpty) := by
  cases a <;> cases hf : s.fase <;> cases hb : s.bits <;>
    simp_all [parserFormulaResumoPasso, parserFormulaPasso]

/-- Controle finito da TM2.  Os argumentos são todos finitos; nenhum índice ou
cláusula entra no controle. -/
inductive ParserFormulaTM2Label : Type
  | leitura (fase : ParserFormulaFase) (bitsVazios : Bool)
  | guarda (a : Simbolo) (fase : ParserFormulaFase) (bitsVazios : Bool)
  | drena | rejeita | marca | emite | emiteSimbolo (a : Simbolo) | fim
  deriving DecidableEq, Fintype

/-- Dois passos por símbolo: retirar da entrada e guardar em `work₂`.  No fim da
entrada, o próprio `popInput` escolhe o ramo de aceitação ou rejeição. -/
def parserFormulaProgram : Program Simbolo (Option Simbolo) where
  Label := ParserFormulaTM2Label
  main := .leitura .clausula true
  op
    | .leitura fase bitsVazios =>
        .popInput
          (if fase = .testemunha ∧ bitsVazios = true then .marca else .drena)
          (fun a =>
            let r := parserFormulaResumoPasso fase bitsVazios a
            .guarda a r.1 r.2)
    | .guarda a fase bitsVazios => .pushWork₂ a (.leitura fase bitsVazios)
    | .drena => .popWork₂ .rejeita (fun _ => .drena)
    | .rejeita => .pushOutput none .fim
    | .marca => .pushOutput none .emite
    | .emite => .popWork₂ .fim (fun a => .emiteSimbolo a)
    | .emiteSimbolo a => .pushOutput (some a) .emite
    | .fim => .halt

/-- Configuração explícita da TM2; `work₁` e os três contadores permanecem
sempre vazios. -/
def parserFormulaCfg (rotulo : ParserFormulaTM2Label) (entrada trabalho : List Simbolo)
    (saida : List (Option Simbolo) := []) (buffer₁ buffer₂ : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg parserFormulaProgram :=
  { initialCfg parserFormulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₂ := trabalho }

abbrev parserFormulaTick : Option (BuilderCfg parserFormulaProgram) →
    Option (BuilderCfg parserFormulaProgram) :=
  flip Option.bind (step parserFormulaProgram)

/-- Composição de equações de iteração na ordem temporal das fases. -/
private theorem parserFormula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A leitura termina com a entrada vazia, `work₂ = rest.reverse ++ trabalho` e
a etiqueta de decisão determinada pelo resumo do estado final. -/
private theorem parserFormula_leitura_eval (rest : List Simbolo)
    (s : ParserFormulaEstado) (trabalho : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[2 * rest.length + 1]
      (some (parserFormulaCfg (.leitura s.fase s.bits.isEmpty) rest trabalho saida
        buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg
        (if (rest.foldl parserFormulaPasso s).fase = .testemunha ∧
            (rest.foldl parserFormulaPasso s).bits.isEmpty = true then .marca else .drena)
        [] (rest.reverse ++ trabalho) saida none buffer₂ teste) := by
  induction rest generalizing s trabalho buffer₁ with
  | nil =>
      simp [parserFormulaTick, parserFormulaCfg, parserFormulaProgram,
        initialCfg, step, stepOp, flip]
  | cons a rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 1 =
        (2 * rest.length + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change parserFormulaTick^[2 * rest.length + 1]
        (some (parserFormulaCfg
          (.leitura (parserFormulaResumoPasso s.fase s.bits.isEmpty a).1
            (parserFormulaResumoPasso s.fase s.bits.isEmpty a).2)
          rest (a :: trabalho) saida (some a) buffer₂ teste)) = _
      simp only [parserFormulaResumoPasso_correto]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (parserFormulaPasso s a) (a :: trabalho) (some a)

/-- A emissão desempilha `xs` e produz `xs.reverse`, cada símbolo protegido por
`some`, antes da saída já acumulada. -/
private theorem parserFormula_emite_eval (xs : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[2 * xs.length + 1]
      (some (parserFormulaCfg .emite [] xs saida buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg .fim [] [] ((xs.reverse.map some) ++ saida)
        buffer₁ none teste) := by
  induction xs generalizing saida buffer₂ with
  | nil => rfl
  | cons a xs ih =>
      rw [List.length_cons, show 2 * (xs.length + 1) + 1 =
        (2 * xs.length + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change parserFormulaTick^[2 * xs.length + 1]
        (some (parserFormulaCfg .emite [] xs (some a :: saida)
          buffer₁ (some a) teste)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (some a :: saida) (some a)

/-- A rejeição drena todo `work₂`, sem tocar na saída, e deixa os buffers de
trabalho limpos antes de emitir o marcador `none`. -/
private theorem parserFormula_drena_eval (xs : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[xs.length + 1]
      (some (parserFormulaCfg .drena [] xs saida buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg .rejeita [] [] saida buffer₁ none teste) := by
  induction xs generalizing buffer₂ with
  | nil => rfl
  | cons a xs ih =>
      rw [List.length_cons, Function.iterate_succ_apply]
      change parserFormulaTick^[xs.length + 1]
        (some (parserFormulaCfg .drena [] xs saida buffer₁ (some a) teste)) = _
      exact ih (some a)

/-- Relógio linear comum aos ramos válido e inválido. -/
def parserFormulaSteps (n : ℕ) : ℕ := 4 * n + 4

/-- Execução total do parser na TM2, incluindo limpeza das pilhas e buffers. -/
def parserFormula_run (input : List Simbolo) :
    EvalsToInTime (step parserFormulaProgram)
      (initialCfg parserFormulaProgram input)
      (some (haltCfg parserFormulaProgram
        (codificaRespostaParser (decodificaSoFormulaTotal input))))
      (parserFormulaSteps input.length) := by
  let s := input.foldl parserFormulaPasso parserFormulaInicial
  have hR := parserFormula_leitura_eval input parserFormulaInicial [] [] none none false
  change parserFormulaTick^[2 * input.length + 1]
      (some (parserFormulaCfg
        (.leitura parserFormulaInicial.fase parserFormulaInicial.bits.isEmpty)
        input [] [] none none false)) =
    some (parserFormulaCfg
      (if s.fase = .testemunha ∧ s.bits.isEmpty = true then .marca else .drena)
      [] (input.reverse ++ []) [] none none false) at hR
  simp only [List.append_nil] at hR
  by_cases hv : s.fase = .testemunha ∧ s.bits.isEmpty = true
  · have hbits : s.bits = [] := by simpa using hv.2
    let f : FormulaCrua := s.clausulas.reverse.map List.reverse
    have hdec : decodificaSoFormulaTotal input = some f := by
      unfold decodificaSoFormulaTotal
      change (if s.fase = .testemunha then
        if s.bits = [] then some f else none else none) = some f
      simp [hv.1, hbits]
    have hinput : input = codificaSoFormula f := decodificaSoFormulaTotal_eq_some hdec
    rw [if_pos hv] at hR
    have hM : parserFormulaTick^[1]
        (some (parserFormulaCfg .marca [] input.reverse [] none none false)) =
        some (parserFormulaCfg .emite [] input.reverse [none] none none false) := by rfl
    have hE := parserFormula_emite_eval input.reverse [none] none none false
    have hF : parserFormulaTick^[1]
        (some (parserFormulaCfg .fim [] []
          ((input.reverse.reverse.map some) ++ [none]) none none false)) =
        some (haltCfg parserFormulaProgram ((input.reverse.reverse.map some) ++ [none])) := by
      rfl
    have h := parserFormula_compor parserFormulaTick
      (parserFormula_compor parserFormulaTick
        (parserFormula_compor parserFormulaTick hR hM) hE) hF
    let nSteps : ℕ := 1 + (2 * input.length + 1 + (1 + (2 * input.length + 1)))
    refine ⟨⟨nSteps, ?_⟩, ?_⟩
    · rw [hdec, hinput]
      simpa [nSteps, parserFormulaCfg, initialCfg, parserFormulaProgram,
        parserFormulaTick, flip, parserFormulaInicial, codificaRespostaParser, hinput,
        List.length_reverse, List.reverse_reverse] using h
    · simp [nSteps, parserFormulaSteps]
      omega
  · have hdec : decodificaSoFormulaTotal input = none := by
      unfold decodificaSoFormulaTotal
      change (if s.fase = .testemunha then
        if s.bits = [] then some (s.clausulas.reverse.map List.reverse) else none
        else none) = none
      by_cases hfase : s.fase = .testemunha
      · have hbits : s.bits ≠ [] := by
          intro hb
          apply hv
          exact ⟨hfase, by simp [hb]⟩
        simp [hfase, hbits]
      · simp [hfase]
    rw [if_neg hv] at hR
    have hD := parserFormula_drena_eval input.reverse [] none none false
    simp only [List.length_reverse] at hD
    have hN : parserFormulaTick^[1]
        (some (parserFormulaCfg .rejeita [] [] [] none none false)) =
        some (parserFormulaCfg .fim [] [] [none] none none false) := by rfl
    have hF : parserFormulaTick^[1]
        (some (parserFormulaCfg .fim [] [] [none] none none false)) =
        some (haltCfg parserFormulaProgram [none]) := by rfl
    have h := parserFormula_compor parserFormulaTick
      (parserFormula_compor parserFormulaTick
        (parserFormula_compor parserFormulaTick hR hD) hN) hF
    let nSteps : ℕ := 1 + (1 + (input.length + 1 + (2 * input.length + 1)))
    refine ⟨⟨nSteps, ?_⟩, ?_⟩
    · simpa [nSteps, parserFormulaCfg, initialCfg, parserFormulaProgram,
        parserFormulaTick, flip, parserFormulaInicial, hdec, codificaRespostaParser] using h
    · simp [nSteps, parserFormulaSteps]
      omega

/-- O parser total é computável em tempo polinomial por uma TM2 explícita, com
saída codificada sem confundir rejeição e fórmula vazia. -/
noncomputable def decodificaSoFormulaTotal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id codificaRespostaParser
      decodificaSoFormulaTotal := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 5
  refine
    { tm := compile parserFormulaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro input
  have h := compile_evalsToInTime parserFormulaProgram (parserFormula_run input)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile parserFormulaProgram)
      input (some (codificaRespostaParser (decodificaSoFormulaTotal input)))
      (parserFormulaSteps input.length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, parserFormulaSteps, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_ofNat, Polynomial.eval_X]

end ParserFormulaTotal







section RodadaPomboSerial

/-- Estado de controle da iteração: `pronto none` é esgotamento, enquanto
`andando` ainda não tem resposta. -/
inductive StatusPomboSerial : Type
  | andando
  | pronto (resposta : Option Bool)
  deriving DecidableEq, Repr

/-- Estado concreto, sem provas embutidas.  A fórmula restante é dado do estado. -/
structure EstadoPomboSerial where
  global : ℕ
  k : ℕ
  q : ℕ
  p : ℕ
  i : ℕ
  resto : FormulaCrua
  status : StatusPomboSerial

/-- Uma etapa pública da recursão, já traduzida para `Option Bool`. -/
def comparaPomboNumericoPasso (global k q p i : ℕ) (f : FormulaCrua) : Option Bool :=
  if 2 ^ k + 1 ≤ q then
    some (decide (f = []))
  else
    match f with
    | [] => some false
    | C :: rest =>
        if global < custoCelulaPomboGlobal k then
          none
        else if C = clausulaCrua k p q (casaNumerica k i) then
          let e := proximoEstadoPomboNumerico k q p i
          comparaPomboNumerico (global - custoCelulaPomboGlobal k)
            k e.1 e.2.1 e.2.2 rest
        else
          some false

/-- A equação de passo é exatamente a equação recursiva já verificada. -/
theorem comparaPomboNumerico_eq_passo (global k q p i : ℕ) (f : FormulaCrua) :
    comparaPomboNumerico global k q p i f =
      comparaPomboNumericoPasso global k q p i f := by
  conv_lhs =>
    unfold comparaPomboNumerico
    rw [comparaPomboNumericoEstado.eq_def]
  by_cases hq : 2 ^ k + 1 ≤ q
  · simp [comparaPomboNumericoPasso, hq]
  · cases f with
    | nil => simp [comparaPomboNumericoPasso, hq]
    | cons C rest =>
        by_cases hg : global < custoCelulaPomboGlobal k
        · simp [comparaPomboNumericoPasso, hq, hg]
        · by_cases hC : C = clausulaCrua k p q (casaNumerica k i)
          · simp [comparaPomboNumericoPasso, comparaPomboNumerico, hq, hg, hC]
          · simp [comparaPomboNumericoPasso, hq, hg, hC]

/-- Uma iteração serializada.  A casa usa o orçamento global como corte; se o
corte satura, a iteração conclui `none`, sem afirmar equivalência com a recursão
ideal nesse caso. -/
def passoPomboSerial (s : EstadoPomboSerial) : EstadoPomboSerial :=
  match s.status with
  | .pronto _ => s
  | .andando =>
      if 2 ^ s.k + 1 ≤ s.q then
        { s with status := .pronto (some (decide (s.resto = []))) }
      else
        match s.resto with
        | [] => { s with status := .pronto (some false) }
        | C :: rest =>
            if s.global < custoCelulaPomboGlobal s.k then
              { s with status := .pronto none }
            else
              match casaNumericaLimitada s.k s.global s.i with
              | none => { s with status := .pronto none }
              | some casa =>
                  if C = clausulaCrua s.k s.p s.q casa then
                    let e := proximoEstadoPomboNumerico s.k s.q s.p s.i
                    { global := s.global - custoCelulaPomboGlobal s.k
                      k := s.k, q := e.1, p := e.2.1, i := e.2.2
                      resto := rest, status := .andando }
                  else
                    { s with status := .pronto (some false) }

/-- Leitura semântica de um estado: um estado pronto já carrega sua resposta;
um estado ativo usa o comparador recursivo existente. -/
def semanticaPomboSerial (s : EstadoPomboSerial) : Option Bool :=
  match s.status with
  | .pronto resposta => resposta
  | .andando => comparaPomboNumerico s.global s.k s.q s.p s.i s.resto

/-- Leitura ativa depois de uma única reescrita recursiva controlada. -/
theorem semanticaPomboSerial_andando (s : EstadoPomboSerial)
    (hs : s.status = .andando) :
    semanticaPomboSerial s = comparaPomboNumericoPasso s.global s.k s.q s.p s.i s.resto := by
  simp [semanticaPomboSerial, hs, comparaPomboNumerico_eq_passo]

/-- O valor de uma casa produzida sem saturação é a casa ideal. -/
theorem casaNumericaLimitada_valor {k global i : ℕ} {casa : List Bool}
    (h : casaNumericaLimitada k global i = some casa) : casa = casaNumerica k i := by
  unfold casaNumericaLimitada at h
  split at h
  · simp at h
  · exact (Option.some.inj h).symm

/-- Estados prontos são idempotentes pela iteração. -/
theorem passoPomboSerial_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (hs : s.status = .pronto r) : passoPomboSerial s = s := by
  simp [passoPomboSerial, hs]

/-- Correção direcional sem hipótese de orçamento: qualquer resposta booleana
produzida pela iteração é a resposta da recursão original.  A saturação só pode
introduzir `none`, nunca trocar um veredito booleano. -/
theorem passoPomboSerial_sound {s : EstadoPomboSerial} {b : Bool}
    (h : semanticaPomboSerial (passoPomboSerial s) = some b) :
    semanticaPomboSerial s = some b := by
  cases hs : s.status with
  | pronto r =>
      simpa [passoPomboSerial, semanticaPomboSerial, hs] using h
  | andando =>
      rw [semanticaPomboSerial_andando s hs]
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · simpa [passoPomboSerial, semanticaPomboSerial, hs, hq,
          comparaPomboNumericoPasso] using h
      · cases hr : s.resto with
        | nil =>
            simpa [passoPomboSerial, semanticaPomboSerial, hs, hq, hr,
              comparaPomboNumericoPasso] using h
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg] at h
            · cases hc : casaNumericaLimitada s.k s.global s.i with
              | none =>
                  simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg, hc] at h
              | some casa =>
                  have hcasa := casaNumericaLimitada_valor hc
                  subst casa
                  by_cases hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)
                  · simpa [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg, hc,
                      hC, comparaPomboNumericoPasso] using h
                  · simpa [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg, hc,
                      hC, comparaPomboNumericoPasso] using h

/-- Sob `2^k≤global`, o corte da casa não satura e a iteração preserva
exatamente a semântica, inclusive o resultado `none`. -/
theorem passoPomboSerial_semantica_of_potencia_le (s : EstadoPomboSerial)
    (hpow : 2 ^ s.k ≤ s.global) :
    semanticaPomboSerial (passoPomboSerial s) = semanticaPomboSerial s := by
  cases hs : s.status with
  | pronto r => simp [passoPomboSerial, semanticaPomboSerial, hs]
  | andando =>
      rw [semanticaPomboSerial_andando s hs]
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · simp [passoPomboSerial, semanticaPomboSerial, hs, hq,
          comparaPomboNumericoPasso]
      · cases hr : s.resto with
        | nil =>
            simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr,
              comparaPomboNumericoPasso]
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg,
                comparaPomboNumericoPasso]
            · by_cases hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)
              · simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg,
                  casaNumericaLimitada_some hpow, hC,
                  comparaPomboNumericoPasso]
              · simp [passoPomboSerial, semanticaPomboSerial, hs, hq, hr, hg,
                  casaNumericaLimitada_some hpow, hC,
                  comparaPomboNumericoPasso]

/-- Forma exata do avanço: desconta o custo, consome a cabeça e aplica a
transição lexicográfica existente. -/
theorem passoPomboSerial_avanca (s : EstadoPomboSerial) (C : List (ℕ × Bool))
    (rest : FormulaCrua) (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hq : ¬ 2 ^ s.k + 1 ≤ s.q) (hg : ¬ s.global < custoCelulaPomboGlobal s.k)
    (hpow : 2 ^ s.k ≤ s.global)
    (hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) :
    passoPomboSerial s =
      let e := proximoEstadoPomboNumerico s.k s.q s.p s.i
      { global := s.global - custoCelulaPomboGlobal s.k
        k := s.k, q := e.1, p := e.2.1, i := e.2.2
        resto := rest, status := .andando } := by
  simp [passoPomboSerial, hs, hr, hq, hg, casaNumericaLimitada_some hpow, hC]

/-- Estado inicial da travessia numérica. -/
def estadoPomboSerialInicial (global k : ℕ) (f : FormulaCrua) : EstadoPomboSerial :=
  ⟨global, k, 1, 0, 0, f, .andando⟩

/-- Um aceite serializado desde o estado inicial certifica exatamente a fórmula
canônica, herdando a correção já provada do comparador. -/
theorem estadoPomboSerialInicial_sound {global k : ℕ} {f : FormulaCrua}
    (h : semanticaPomboSerial (estadoPomboSerialInicial global k f) = some true) :
    pomboCruo k = f := by
  apply comparaPomboNumerico_correcao
  simpa [estadoPomboSerialInicial, semanticaPomboSerial] using h

/-- Contador unário terminado por `sep`. -/
def codificaContadorPombo (n : ℕ) : List Simbolo :=
  List.replicate n .tick ++ [.sep]

/-- Status em dois símbolos; os quatro valores são distintos por construção. -/
def codificaStatusPombo : StatusPomboSerial → List Simbolo
  | .andando => [.um, .um]
  | .pronto none => [.um, .zero]
  | .pronto (some false) => [.zero, .litF]
  | .pronto (some true) => [.zero, .litT]

/-- Leitura total do status. -/
def decodificaStatusPombo : List Simbolo → Option StatusPomboSerial
  | [.um, .um] => some .andando
  | [.um, .zero] => some (.pronto none)
  | [.zero, .litF] => some (.pronto (some false))
  | [.zero, .litT] => some (.pronto (some true))
  | _ => none

/-- Leitura de um contador e do sufixo ainda não consumido. -/
def decodificaContadorPombo : List Simbolo → Option (ℕ × List Simbolo)
  | .tick :: rest =>
      (fun p => (p.1 + 1, p.2)) <$> decodificaContadorPombo rest
  | .sep :: rest => some (0, rest)
  | _ => none

/-- Codec do estado completo; a fórmula está materialmente presente na fita. -/
def codificaPomboSerial (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo s.global ++ codificaContadorPombo s.k ++
    codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status

/-- Decodificador total.  Os dois últimos símbolos são o status; o prefixo
anterior a eles é validado pelo parser total de fórmulas. -/
def decodificaPomboSerial (w : List Simbolo) : Option EstadoPomboSerial := do
  let ⟨global, w⟩ ← decodificaContadorPombo w
  let ⟨k, w⟩ ← decodificaContadorPombo w
  let ⟨q, w⟩ ← decodificaContadorPombo w
  let ⟨p, w⟩ ← decodificaContadorPombo w
  let ⟨i, w⟩ ← decodificaContadorPombo w
  let corte := w.length - 2
  let resto ← decodificaSoFormulaTotal (w.take corte)
  let status ← decodificaStatusPombo (w.drop corte)
  return (⟨global, k, q, p, i, resto, status⟩ : EstadoPomboSerial)

/-- Leitura exata de um contador seguido de qualquer sufixo. -/
theorem decodificaContadorPombo_prefixo (n : ℕ) (rest : List Simbolo) :
    decodificaContadorPombo (codificaContadorPombo n ++ rest) = some (n, rest) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp [codificaContadorPombo, List.append_assoc] at ih
      simp [codificaContadorPombo, List.replicate_succ, decodificaContadorPombo, ih]

@[simp] theorem decodificaStatusPombo_codifica (status : StatusPomboSerial) :
    decodificaStatusPombo (codificaStatusPombo status) = some status := by
  cases status with
  | andando => rfl
  | pronto r => cases r with
    | none => rfl
    | some b => cases b <;> rfl

@[simp] theorem codificaStatusPombo_length (status : StatusPomboSerial) :
    (codificaStatusPombo status).length = 2 := by
  cases status with
  | andando => rfl
  | pronto r => cases r with
    | none => rfl
    | some b => cases b <;> rfl

/-- Round-trip do estado completo, incluindo fórmula e os três resultados
possíveis `none`, `some false` e `some true`. -/
theorem decodificaPomboSerial_codifica (s : EstadoPomboSerial) :
    decodificaPomboSerial (codificaPomboSerial s) = some s := by
  simp [decodificaPomboSerial, codificaPomboSerial,
    List.append_assoc, decodificaContadorPombo_prefixo,
    decodificaSoFormulaTotal_canonico]

/-- O codec é injetivo porque o decodificador total inverte toda imagem. -/
theorem codificaPomboSerial_injective : Function.Injective codificaPomboSerial := by
  intro a b h
  have hab : some a = some b := by
    rw [← decodificaPomboSerial_codifica a, ← decodificaPomboSerial_codifica b, h]
  exact Option.some.inj hab

/-- Um aceite já produzido pela iteração inicial continua certificando a fórmula
canônica; esgotamento `none` não é tratado como aceite. -/
theorem passoPomboSerialInicial_sound {global k : ℕ} {f : FormulaCrua}
    (h : semanticaPomboSerial (passoPomboSerial (estadoPomboSerialInicial global k f)) =
      some true) : pomboCruo k = f :=
  estadoPomboSerialInicial_sound (passoPomboSerial_sound h)

/-!
`passoPomboSerial` é uma função sobre o estado serializado; a sua TM2 não é composta neste módulo.
Mais abaixo saem do estado, cada um numa TM2, a cláusula esperada
(`clausulaEsperadaTotal_computaEmTempoPolinomial`), a preparação da comparação
(`preparaComparacaoPombo_computaEmTempoPolinomial`), o bit da comparação
(`bitComparacaoPombo_computaEmTempoPolinomial`) e o desconto do orçamento
(`descontaGlobalPombo_computaEmTempoPolinomial`); a TM2 da iteração inteira está em
`TGLExt.OReconhecedorDoPomboNaFita`.  Do bloco
`clausulaCrua`, a cláusula inteira tem produtor TM2 em tempo polinomial na mesma entrada
(`montaClausulaPombo_computaEmTempoPolinomial`, mais abaixo), e a primeira cláusula de `resto` tem
extrator TM2 (`separaCabecaFormula_computaEmTempoPolinomial`, mais abaixo) [REAL].
-/

end RodadaPomboSerial

section MontagemClausulaPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Entrada da montagem, sem provas embutidas. -/
structure EntradaClausulaPombo where
  k : ℕ
  p : ℕ
  q : ℕ
  casa : List Bool

/-- Cada bit ocupa um campo unário de valor zero ou um. -/
def valorBitClausula (b : Bool) : ℕ := if b then 1 else 0

/-- Codec finito total: três contadores seguidos dos campos da casa. -/
def codificaEntradaClausulaPombo (e : EntradaClausulaPombo) : List UnaryFrameSym :=
  encodeUnaryFrame ([e.k, e.p, e.q] ++ e.casa.map valorBitClausula)

/-- Lado `p` da cláusula, antes do terminador `fimC`. -/
def ladoClausulaPombo (k p : ℕ) (h : List Bool) : List (ℕ × Bool) :=
  (List.range k).map fun b => (p * k + b, !(h[b]?.getD false))

/-- Fita do lado `p`, na ordem original dos índices. -/
def codificaLadoClausulaPombo (k p : ℕ) (h : List Bool) : List Simbolo :=
  (ladoClausulaPombo k p h).flatMap codificaLiteral

/-- Recursão usada pela máquina: índice atual, quantidade restante e sufixo de
bits ainda não consumido. -/
def codificaLadoPomboDesde (indice : ℕ) : ℕ → List Bool → List Simbolo
  | 0, _ => []
  | restantes + 1, bits =>
      codificaLiteral (indice, !(bits[0]?.getD false)) ++
        codificaLadoPomboDesde (indice + 1) restantes (bits.drop 1)

/-- A recursão operacional cobre um `range'` arbitrário, inclusive bits ausentes. -/
theorem codificaLadoPomboDesde_range' (indice b n : ℕ) (h : List Bool) :
    codificaLadoPomboDesde (indice + b) n (h.drop b) =
      (List.range' b n).flatMap fun x =>
        codificaLiteral (indice + x, !(h[x]?.getD false)) := by
  induction n generalizing b with
  | zero => rfl
  | succ n ih =>
      rw [List.range'_succ]
      simp only [codificaLadoPomboDesde, List.flatMap_cons]
      have hbit : (h.drop b)[0]?.getD false = h[b]?.getD false := by
        simp [List.getElem?_drop]
      have hdrop : (h.drop b).drop 1 = h.drop (b + 1) := by
        simp [List.drop_drop]
      have harith : indice + b + 1 = indice + (b + 1) := by omega
      rw [hbit, hdrop, harith, ih (b + 1)]

/-- O lado público é a recursão iniciada em `p*k`, com todos os bits. -/
theorem codificaLadoClausulaPombo_eq_desde (k p : ℕ) (h : List Bool) :
    codificaLadoClausulaPombo k p h = codificaLadoPomboDesde (p * k) k h := by
  have hrec := codificaLadoPomboDesde_range' (p * k) 0 k h
  simpa [codificaLadoClausulaPombo, ladoClausulaPombo, List.range_eq_range',
    List.flatMap_map] using hrec.symm

/-- Controle da máquina direta do lado `p`. -/
inductive MontaLadoPomboLabel : Type
  | cargaK | guardaK | cargaP | incrementaP | descartaQ
  | externo | restauraK | incRestauraK | interno | internoConta | internoGuarda | normaliza
  | finalK | finalKInc | rodada | casa | fechaFalsa | emiteT | emiteF | limpaBufferCasa
  | ticks | ticksEmite | ticksConta | restauraIndice | restauraIndiceInc | incrementaIndice
  | limpaEntrada | limpaIndice | fim | erro
  deriving DecidableEq, Fintype

/-- Programa TM2 direto do lado `p` de uma cláusula.  A saída nasce invertida por `pushOutput`; a
reversão é composta em `montaLadoClausulaPombo_computaEmTempoPolinomial` [REAL]. -/
def montaLadoPomboProgram : Program UnaryFrameSym Simbolo where
  Label := MontaLadoPomboLabel
  main := .cargaK
  op
    | .cargaK => .popInput .erro fun s => if s = .separator then .cargaP else .guardaK
    | .guardaK => .pushWork₁ .tick .cargaK
    | .cargaP => .popInput .erro fun s => if s = .separator then .descartaQ else .incrementaP
    | .incrementaP => .inc₂ .cargaP
    | .descartaQ => .popInput .externo fun s => if s = .separator then .externo else .descartaQ
    | .externo => .dec₂ .finalK .restauraK
    | .restauraK => .popWork₁ .interno fun _ => .incRestauraK
    | .incRestauraK => .inc₁ .restauraK
    | .interno => .dec₁ .normaliza .internoConta
    | .internoConta => .inc₃ .internoGuarda
    | .internoGuarda => .pushWork₂ .tick .interno
    | .normaliza => .moveWork₂Work₁ .externo fun _ => .normaliza
    | .finalK => .popWork₁ .rodada fun _ => .finalKInc
    | .finalKInc => .inc₁ .finalK
    | .rodada => .dec₁ .limpaEntrada .casa
    | .casa => .popInput .emiteT fun
        | .tick => .fechaFalsa
        | .separator => .emiteT
        | _ => .erro
    | .fechaFalsa => .popInput .erro fun s => if s = .separator then .emiteF else .erro
    | .emiteT => .pushOutput .litT .limpaBufferCasa
    | .emiteF => .pushOutput .litF .limpaBufferCasa
    | .limpaBufferCasa => .popWork₁ .ticks (fun _ => .erro)
    | .ticks => .dec₃ .restauraIndice .ticksEmite
    | .ticksEmite => .pushOutput .tick .ticksConta
    | .ticksConta => .inc₂ .ticks
    | .restauraIndice => .dec₂ .incrementaIndice .restauraIndiceInc
    | .restauraIndiceInc => .inc₃ .restauraIndice
    | .incrementaIndice => .inc₃ .rodada
    | .limpaEntrada => .popInput .limpaIndice fun _ => .limpaEntrada
    | .limpaIndice => .dec₃ .fim .limpaIndice
    | .fim => .halt
    | .erro => .halt

/-- Configuração explícita de todos os recursos do programa. -/
def montaLadoPomboCfg (rotulo : MontaLadoPomboLabel)
    (entrada : List UnaryFrameSym) (saida : List Simbolo)
    (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (contador₁ contador₂ contador₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg montaLadoPomboProgram :=
  { initialCfg montaLadoPomboProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := contador₁
    counter₂ := contador₂
    counter₃ := contador₃ }

abbrev montaLadoPomboTick : Option (BuilderCfg montaLadoPomboProgram) →
    Option (BuilderCfg montaLadoPomboProgram) :=
  flip Option.bind (step montaLadoPomboProgram)

private theorem replicate_cons_append {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = a :: (List.replicate n a ++ rest) := by
  calc
    List.replicate n a ++ a :: rest = (List.replicate n a ++ [a]) ++ rest := by
      simp [List.append_assoc]
    _ = List.replicate (n + 1) a ++ rest := by rw [List.replicate_succ']
    _ = (a :: List.replicate n a) ++ rest := by rw [List.replicate_succ]
    _ = a :: (List.replicate n a ++ rest) := by simp

private theorem montaLadoPombo_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem montaLado_cargaK_eval (k : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .cargaK
        (List.replicate k UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] [] c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .cargaP rest saida
        (List.replicate k UnaryFrameSym.tick ++ trabalho) [] [] c₂ c₃ (some .separator) buffer₂) := by
  induction k generalizing trabalho buffer₁ with
  | zero =>
      simp only [List.replicate_zero, List.nil_append, Nat.mul_zero, Nat.zero_add,
        Function.iterate_one]
      rfl
  | succ k ih =>
      rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      have h2 : montaLadoPomboTick (montaLadoPomboTick
          (some (montaLadoPomboCfg .cargaK
            (.tick :: (List.replicate k UnaryFrameSym.tick ++ .separator :: rest)) saida trabalho [] []
            c₂ c₃ buffer₁ buffer₂))) =
          some (montaLadoPomboCfg .cargaK
            (List.replicate k UnaryFrameSym.tick ++ .separator :: rest) saida (.tick :: trabalho)
            [] [] c₂ c₃ (some .tick) buffer₂) := by rfl
      rw [h2]
      simpa [replicate_cons_append] using ih (.tick :: trabalho) (some .tick)

private theorem montaLado_cargaP_eval (p : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₁ c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * p + 1]
      (some (montaLadoPomboCfg .cargaP
        (List.replicate p UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] c₁ c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .descartaQ rest saida trabalho []
        c₁ (List.replicate p () ++ c₂) c₃ (some .separator) buffer₂) := by
  induction p generalizing c₂ buffer₁ with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ p ih =>
      rw [show 2 * (p + 1) + 1 = (2 * p + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      change montaLadoPomboTick^[2 * p + 1]
        (some (montaLadoPomboCfg .cargaP
          (List.replicate p UnaryFrameSym.tick ++ .separator :: rest) saida trabalho []
          c₁ (() :: c₂) c₃ (some .tick) buffer₂)) = _
      simpa [replicate_cons_append, List.append_assoc] using ih (() :: c₂) (some .tick)

private theorem montaLado_descartaQ_eval (q : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₁ c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[q + 1]
      (some (montaLadoPomboCfg .descartaQ
        (List.replicate q UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] c₁ c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .externo rest saida trabalho [] c₁ c₂ c₃
        (some .separator) buffer₂) := by
  induction q generalizing buffer₁ with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ q ih =>
      rw [show q + 1 + 1 = (q + 1) + 1 by omega, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      exact ih (some .tick)

private theorem montaLado_restauraK_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .restauraK entrada saida
        (List.replicate k UnaryFrameSym.tick) trabalho₂ c₁ c₂ c₃ buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .interno entrada saida [] trabalho₂
        (List.replicate k () ++ c₁) c₂ c₃ none buffer₂ teste) := by
  induction k generalizing c₁ buffer₁ with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ k ih =>
      rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      simpa [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip, replicate_cons_append, List.append_assoc] using
        ih (() :: c₁) (some .tick)

private theorem montaLado_interno_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym) (c₂ base : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[3 * k + 1]
      (some (montaLadoPomboCfg .interno entrada saida [] trabalho₂
        (List.replicate k ()) c₂ base buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .normaliza entrada saida []
        (List.replicate k UnaryFrameSym.tick ++ trabalho₂) [] c₂ (List.replicate k () ++ base)
        buffer₁ buffer₂) := by
  induction k generalizing trabalho₂ base with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ k ih =>
      rw [show 3 * (k + 1) + 1 = (3 * k + 1) + 1 + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      change montaLadoPomboTick^[3 * k + 1]
        (some (montaLadoPomboCfg .interno entrada saida []
          (.tick :: trabalho₂) (List.replicate k ()) c₂ (() :: base)
          buffer₁ buffer₂ teste)) = _
      simpa [replicate_cons_append, List.append_assoc] using ih (.tick :: trabalho₂) (() :: base)

private theorem montaLado_normaliza_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₁ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[k + 1]
      (some (montaLadoPomboCfg .normaliza entrada saida trabalho₁
        (List.replicate k UnaryFrameSym.tick) c₁ c₂ c₃ buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .externo entrada saida
        (List.replicate k UnaryFrameSym.tick ++ trabalho₁) [] c₁ c₂ c₃ buffer₁ none) := by
  induction k generalizing trabalho₁ buffer₂ with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ k ih =>
      rw [show k + 1 + 1 = (k + 1) + 1 by omega, Function.iterate_succ_apply]
      simp only [List.replicate_succ, List.cons_append]
      simpa [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip, replicate_cons_append, List.append_assoc] using
        ih (.tick :: trabalho₁) (some .tick)

private theorem montaLado_finalK_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .finalK entrada saida
        (List.replicate k UnaryFrameSym.tick) trabalho₂ c₁ c₂ c₃ buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .rodada entrada saida [] trabalho₂
        (List.replicate k () ++ c₁) c₂ c₃ none buffer₂) := by
  induction k generalizing c₁ buffer₁ with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ k ih =>
      rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h2 : montaLadoPomboTick (montaLadoPomboTick
          (some (montaLadoPomboCfg .finalK entrada saida
            (.tick :: List.replicate k UnaryFrameSym.tick) trabalho₂ c₁ c₂ c₃ buffer₁ buffer₂))) =
          some (montaLadoPomboCfg .finalK entrada saida (List.replicate k UnaryFrameSym.tick) trabalho₂
            (() :: c₁) c₂ c₃ (some .tick) buffer₂) := by rfl
      rw [h2]
      simpa [replicate_cons_append] using ih (() :: c₁) (some .tick)

/-- Número de passos de `montaLadoPomboProgram` de `.externo` ao fim da fase de produto, o iterado de
`montaLado_produto_eval`: `2k + 2` para `p = 0` e `6k + 4` a mais por unidade de `p`. -/
def produtoMontaLadoSteps : ℕ → ℕ → ℕ
  | 0, k => 2 * k + 2
  | p + 1, k => 6 * k + 4 + produtoMontaLadoSteps p k

private theorem montaLado_produto_eval (p k base : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (buffer₁ : Option UnaryFrameSym) :
    montaLadoPomboTick^[produtoMontaLadoSteps p k]
      (some (montaLadoPomboCfg .externo entrada saida
        (List.replicate k UnaryFrameSym.tick) [] [] (List.replicate p ()) (List.replicate base ())
        buffer₁ none)) =
      some (montaLadoPomboCfg .rodada entrada saida [] []
        (List.replicate k ()) [] (List.replicate (base + p * k) ()) none none) := by
  induction p generalizing base buffer₁ with
  | zero =>
      have h0 : montaLadoPomboTick^[1]
          (some (montaLadoPomboCfg .externo entrada saida
            (List.replicate k UnaryFrameSym.tick) [] [] [] (List.replicate base ()) buffer₁ none)) =
          some (montaLadoPomboCfg .finalK entrada saida
            (List.replicate k UnaryFrameSym.tick) [] [] [] (List.replicate base ()) buffer₁ none) := by
        simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
          initialCfg, step, stepOp, flip]
      have hF := montaLado_finalK_eval k entrada saida [] [] [] (List.replicate base ()) buffer₁ none
      simp only [List.append_nil] at hF
      have h := montaLadoPombo_compor montaLadoPomboTick h0 hF
      simpa [produtoMontaLadoSteps] using h
  | succ p ih =>
      have h0 : montaLadoPomboTick^[1]
          (some (montaLadoPomboCfg .externo entrada saida
            (List.replicate k UnaryFrameSym.tick) [] [] (List.replicate (p + 1) ())
            (List.replicate base ()) buffer₁ none)) =
          some (montaLadoPomboCfg .restauraK entrada saida
            (List.replicate k UnaryFrameSym.tick) [] [] (List.replicate p ())
            (List.replicate base ()) buffer₁ none true) := by
        simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
          initialCfg, step, stepOp, flip, List.replicate_succ]
      have hR := montaLado_restauraK_eval k entrada saida [] [] (List.replicate p ())
        (List.replicate base ()) buffer₁ none true
      simp only [List.append_nil] at hR
      have hI := montaLado_interno_eval k entrada saida [] (List.replicate p ())
        (List.replicate base ()) none none true
      simp only [List.append_nil, ← List.replicate_add] at hI
      have hN := montaLado_normaliza_eval k entrada saida [] []
        (List.replicate p ()) (List.replicate (k + base) ()) none none
      simp only [List.append_nil] at hN
      have hP := ih (k + base) none
      have h := montaLadoPombo_compor montaLadoPomboTick
        (montaLadoPombo_compor montaLadoPomboTick
          (montaLadoPombo_compor montaLadoPomboTick
            (montaLadoPombo_compor montaLadoPomboTick h0 hR) hI) hN) hP
      rw [show k + base + p * k = base + (p + 1) * k by ring] at h
      convert h using 1
      simp only [produtoMontaLadoSteps]
      ring

/-- Sufixo de casa no mesmo formato da entrada. -/
def codificaCasaPombo (bits : List Bool) : List UnaryFrameSym :=
  encodeUnaryFrame (bits.map valorBitClausula)

/-- Marcador esperado para o bit atual, incluindo o padrão `false` fora da lista. -/
def marcadorCasaPombo (bits : List Bool) : Simbolo :=
  if !(bits[0]?.getD false) then .litT else .litF

/-- Leitura, emissão do marcador e limpeza do buffer de uma casa. -/
def casaClausulaSteps : List Bool → ℕ
  | [] => 3
  | false :: _ => 3
  | true :: _ => 4

private theorem montaLado_casa_eval (bits : List Bool) (saida : List Simbolo)
    (c₁ : List Unit) (indice : ℕ) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[casaClausulaSteps bits]
      (some (montaLadoPomboCfg .casa (codificaCasaPombo bits) saida [] []
        c₁ [] (List.replicate indice ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .ticks (codificaCasaPombo (bits.drop 1))
        (marcadorCasaPombo bits :: saida) [] [] c₁ [] (List.replicate indice ())
        none buffer₂ teste) := by
  cases bits with
  | nil =>
      simp [casaClausulaSteps, codificaCasaPombo, marcadorCasaPombo, encodeUnaryFrame,
        montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | cons b bits =>
      cases b <;>
        simp [casaClausulaSteps, codificaCasaPombo, marcadorCasaPombo, encodeUnaryFrame,
          encodeUnaryFrameBlock, valorBitClausula, montaLadoPomboTick,
          montaLadoPomboCfg, montaLadoPomboProgram, initialCfg, step, stepOp, flip]

private theorem montaLado_ticks_eval (n : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (c₁ c₂ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[3 * n + 1]
      (some (montaLadoPomboCfg .ticks entrada saida [] [] c₁ c₂
        (List.replicate n ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .restauraIndice entrada
        (List.replicate n .tick ++ saida) [] [] c₁ (List.replicate n () ++ c₂) []
        buffer₁ buffer₂ false) := by
  induction n generalizing saida c₂ teste with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      rw [show 3 * (n + 1) + 1 = (3 * n + 1) + 1 + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h3 : montaLadoPomboTick (montaLadoPomboTick (montaLadoPomboTick
          (some (montaLadoPomboCfg .ticks entrada saida [] [] c₁ c₂
            (() :: List.replicate n ()) buffer₁ buffer₂ teste)))) =
          some (montaLadoPomboCfg .ticks entrada (Simbolo.tick :: saida) [] []
            c₁ (() :: c₂) (List.replicate n ()) buffer₁ buffer₂ true) := by rfl
      rw [h3]
      simpa [replicate_cons_append] using ih (Simbolo.tick :: saida) (() :: c₂) true

private theorem montaLado_restauraIndice_eval (n : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (c₁ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[2 * n + 2]
      (some (montaLadoPomboCfg .restauraIndice entrada saida [] [] c₁
        (List.replicate n ()) c₃ buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .rodada entrada saida [] [] c₁ []
        (List.replicate (n + 1) () ++ c₃) buffer₁ buffer₂ false) := by
  induction n generalizing c₃ teste with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      rw [show 2 * (n + 1) + 2 = (2 * n + 2) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h2 : montaLadoPomboTick (montaLadoPomboTick
          (some (montaLadoPomboCfg .restauraIndice entrada saida [] [] c₁
            (() :: List.replicate n ()) c₃ buffer₁ buffer₂ teste))) =
          some (montaLadoPomboCfg .restauraIndice entrada saida [] [] c₁
            (List.replicate n ()) (() :: c₃) buffer₁ buffer₂ true) := by rfl
      rw [h2]
      simpa [List.replicate_succ, replicate_cons_append] using ih (() :: c₃) true

/-- Custo da emissão de todos os literais restantes, incluindo o teste final
que leva à limpeza da entrada. -/
def emissaoMontaLadoSteps (indice : ℕ) : ℕ → List Bool → ℕ
  | 0, _ => 1
  | restantes + 1, bits =>
      1 + casaClausulaSteps bits + (3 * indice + 1) + (2 * indice + 2) +
        emissaoMontaLadoSteps (indice + 1) restantes (bits.drop 1)

private theorem montaLado_emissao_eval (restantes : ℕ) (indice : ℕ) (bits : List Bool)
    (saida : List Simbolo) :
    montaLadoPomboTick^[emissaoMontaLadoSteps indice restantes bits]
      (some (montaLadoPomboCfg .rodada (codificaCasaPombo bits) saida [] []
        (List.replicate restantes ()) [] (List.replicate indice ()) none none false)) =
      some (montaLadoPomboCfg .limpaEntrada (codificaCasaPombo (bits.drop restantes))
        ((codificaLadoPomboDesde indice restantes bits).reverse ++ saida) [] [] [] []
        (List.replicate (indice + restantes) ()) none none false) := by
  induction restantes generalizing indice bits saida with
  | zero => rfl
  | succ restantes ih =>
      have h0 : montaLadoPomboTick^[1]
          (some (montaLadoPomboCfg .rodada (codificaCasaPombo bits) saida [] []
            (List.replicate (restantes + 1) ()) [] (List.replicate indice ())
            none none false)) =
          some (montaLadoPomboCfg .casa (codificaCasaPombo bits) saida [] []
            (List.replicate restantes ()) [] (List.replicate indice ())
            none none true) := by rfl
      have hC := montaLado_casa_eval bits saida (List.replicate restantes ()) indice
        none none true
      have hT := montaLado_ticks_eval indice (codificaCasaPombo (bits.drop 1))
        (marcadorCasaPombo bits :: saida) (List.replicate restantes ()) [] none none true
      have hR := montaLado_restauraIndice_eval indice (codificaCasaPombo (bits.drop 1))
        (List.replicate indice Simbolo.tick ++ marcadorCasaPombo bits :: saida)
        (List.replicate restantes ()) [] none none false
      simp only [List.append_nil] at hT hR
      have hRest := ih (indice + 1) (bits.drop 1)
        (List.replicate indice Simbolo.tick ++ marcadorCasaPombo bits :: saida)
      have h := montaLadoPombo_compor montaLadoPomboTick
        (montaLadoPombo_compor montaLadoPomboTick
          (montaLadoPombo_compor montaLadoPomboTick
            (montaLadoPombo_compor montaLadoPomboTick h0 hC) hT) hR) hRest
      rw [show (bits.drop 1).drop restantes = bits.drop (restantes + 1) by simp] at h
      rw [show indice + 1 + restantes = indice + (restantes + 1) by omega] at h
      simp [emissaoMontaLadoSteps, codificaLadoPomboDesde, codificaLiteral,
        marcadorCasaPombo, List.reverse_append, List.reverse_cons, List.append_assoc] at h ⊢
      convert h using 1
      congr 1
      omega

/-- Drenagem da casa excedente. -/
private theorem montaLado_limpaEntrada_eval (rest : List UnaryFrameSym)
    (saida : List Simbolo) (indice : ℕ) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[rest.length + 1]
      (some (montaLadoPomboCfg .limpaEntrada rest saida [] [] [] []
        (List.replicate indice ()) buffer₁ buffer₂ false)) =
      some (montaLadoPomboCfg .limpaIndice [] saida [] [] [] []
        (List.replicate indice ()) none buffer₂ false) := by
  induction rest generalizing buffer₁ with
  | nil =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | cons a rest ih =>
      rw [List.length_cons, Function.iterate_succ_apply]
      exact ih (some a)

private theorem montaLado_limpaIndice_eval (n : ℕ) (saida : List Simbolo)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[n + 1]
      (some (montaLadoPomboCfg .limpaIndice [] saida [] [] [] []
        (List.replicate n ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .fim [] saida [] [] [] [] [] buffer₁ buffer₂ false) := by
  induction n generalizing teste with
  | zero =>
      simp [montaLadoPomboTick, montaLadoPomboCfg, montaLadoPomboProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      exact ih true

/-- Limpeza completa depois da emissão reversa. -/
def limpezaMontaLadoSteps (rest : List UnaryFrameSym) (indice : ℕ) : ℕ :=
  rest.length + 1 + (indice + 1) + 1

/-- Relógio exato da máquina direta do lado `p`. -/
def montaLadoPomboSteps (e : EntradaClausulaPombo) : ℕ :=
  (2 * e.k + 1) + (2 * e.p + 1) + (e.q + 1) +
    produtoMontaLadoSteps e.p e.k +
    emissaoMontaLadoSteps (e.p * e.k) e.k e.casa +
    limpezaMontaLadoSteps (codificaCasaPombo (e.casa.drop e.k)) (e.p * e.k + e.k)

/-- Execução completa de `montaLadoPomboProgram`, da configuração inicial com
`codificaEntradaClausulaPombo e` até `haltCfg` (todas as pilhas, exceto a saída, vazias), em exatamente
`montaLadoPomboSteps e` passos, com saída `(codificaLadoClausulaPombo e.k e.p e.casa).reverse` [REAL]. -/
def montaLadoPombo_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step montaLadoPomboProgram)
      (initialCfg montaLadoPomboProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg montaLadoPomboProgram (codificaLadoClausulaPombo e.k e.p e.casa).reverse))
      (montaLadoPomboSteps e) := by
  have hK := montaLado_cargaK_eval e.k
    (encodeUnaryFrame ([e.p, e.q] ++ e.casa.map valorBitClausula)) [] [] [] [] none none
  have hP := montaLado_cargaP_eval e.p
    (encodeUnaryFrame ([e.q] ++ e.casa.map valorBitClausula)) []
    (List.replicate e.k UnaryFrameSym.tick) [] [] [] (some .separator) none
  have hQ := montaLado_descartaQ_eval e.q (codificaCasaPombo e.casa) []
    (List.replicate e.k UnaryFrameSym.tick) [] (List.replicate e.p ()) []
    (some .separator) none
  simp only [encodeUnaryFrame, encodeUnaryFrameBlock, codificaCasaPombo,
    List.flatMap_cons, List.cons_append, List.nil_append, List.append_nil,
    List.append_assoc] at hK hP hQ
  have hM := montaLado_produto_eval e.p e.k 0 (codificaCasaPombo e.casa) []
    (some .separator)
  simp only [List.replicate_zero, Nat.zero_add] at hM
  have hE := montaLado_emissao_eval e.k (e.p * e.k) e.casa []
  simp only [List.append_nil] at hE
  have hD := montaLado_limpaEntrada_eval (codificaCasaPombo (e.casa.drop e.k))
    ((codificaLadoPomboDesde (e.p * e.k) e.k e.casa).reverse) (e.p * e.k + e.k)
    none none
  have hL := montaLado_limpaIndice_eval (e.p * e.k + e.k)
    ((codificaLadoPomboDesde (e.p * e.k) e.k e.casa).reverse) none none false
  have hF : montaLadoPomboTick^[1]
      (some (montaLadoPomboCfg .fim [] (codificaLadoPomboDesde (e.p * e.k) e.k e.casa).reverse
        [] [] [] [] [] none none false)) =
      some (haltCfg montaLadoPomboProgram
        (codificaLadoPomboDesde (e.p * e.k) e.k e.casa).reverse) := by rfl
  have h := montaLadoPombo_compor montaLadoPomboTick
    (montaLadoPombo_compor montaLadoPomboTick
      (montaLadoPombo_compor montaLadoPomboTick
        (montaLadoPombo_compor montaLadoPomboTick
          (montaLadoPombo_compor montaLadoPomboTick
            (montaLadoPombo_compor montaLadoPomboTick
              (montaLadoPombo_compor montaLadoPomboTick hK hP) hQ) hM) hE) hD) hL) hF
  rw [← codificaLadoClausulaPombo_eq_desde] at h
  refine ⟨⟨montaLadoPomboSteps e, ?_⟩, le_rfl⟩
  simp [montaLadoPomboCfg, initialCfg, montaLadoPomboProgram, montaLadoPomboTick,
    codificaEntradaClausulaPombo, codificaCasaPombo, encodeUnaryFrame, encodeUnaryFrameBlock,
    List.append_assoc, montaLadoPomboSteps, limpezaMontaLadoSteps] at h ⊢
  convert h using 1
  congr 1
  omega

/-- Forma fechada do custo do produto. -/
theorem produtoMontaLadoSteps_eq (p k : ℕ) :
    produtoMontaLadoSteps p k = p * (6 * k + 4) + (2 * k + 2) := by
  induction p with
  | zero => simp [produtoMontaLadoSteps]
  | succ p ih =>
      simp only [produtoMontaLadoSteps]
      rw [ih]
      ring

/-- Cada casa custa no máximo quatro passos antes dos ticks do índice. -/
theorem casaClausulaSteps_le (bits : List Bool) : casaClausulaSteps bits ≤ 4 := by
  cases bits with
  | nil => simp [casaClausulaSteps]
  | cons b bits => cases b <;> simp [casaClausulaSteps]

/-- Cota uniforme da emissão, mesmo quando a casa termina antes dos índices. -/
theorem emissaoMontaLadoSteps_le (indice restantes : ℕ) (bits : List Bool) :
    emissaoMontaLadoSteps indice restantes bits ≤
      restantes * (5 * (indice + restantes) + 8) + 1 := by
  induction restantes generalizing indice bits with
  | zero => simp [emissaoMontaLadoSteps]
  | succ restantes ih =>
      have hc := casaClausulaSteps_le bits
      have hr := ih (indice + 1) (bits.drop 1)
      simp only [emissaoMontaLadoSteps]
      nlinarith

/-- Cada campo de uma casa tem no máximo dois símbolos. -/
theorem codificaCasaPombo_length_le (bits : List Bool) :
    (codificaCasaPombo bits).length ≤ 2 * bits.length := by
  induction bits with
  | nil => simp [codificaCasaPombo, encodeUnaryFrame]
  | cons b bits ih =>
      cases b <;>
        simp [codificaCasaPombo, encodeUnaryFrame, encodeUnaryFrameBlock,
          valorBitClausula] at ih ⊢ <;> omega

/-- Os campos explícitos são limitados pelo tamanho total serializado. -/
theorem entradaClausulaPombo_campos_le (e : EntradaClausulaPombo) :
    e.k + e.p + e.q + 3 + e.casa.length ≤ (codificaEntradaClausulaPombo e).length := by
  have hcasa : e.casa.length ≤ (e.casa.map fun b => valorBitClausula b + 1).sum := by
    induction e.casa with
    | nil => simp
    | cons b bits ih =>
        cases b <;> simp [valorBitClausula] <;> omega
  simp [codificaEntradaClausulaPombo, List.map_map, Function.comp_def]
  omega

/-- `montaLadoPomboSteps e ≤ 64·(|codificaEntradaClausulaPombo e| + 1)³`: cota cúbica no comprimento
da entrada, somando carga, produto, emissão e limpeza [REAL]. -/
theorem montaLadoPomboSteps_le (e : EntradaClausulaPombo) :
    montaLadoPomboSteps e ≤ 64 * ((codificaEntradaClausulaPombo e).length + 1) ^ 3 := by
  let N := (codificaEntradaClausulaPombo e).length
  have hfields : e.k + e.p + e.q + 3 + e.casa.length ≤ N := by
    simpa [N] using entradaClausulaPombo_campos_le e
  have hk : e.k ≤ N := by omega
  have hp : e.p ≤ N := by omega
  have hq : e.q ≤ N := by omega
  have hh : e.casa.length ≤ N := by omega
  have hpk : e.p * e.k ≤ N * N := Nat.mul_le_mul hp hk
  have hprod : produtoMontaLadoSteps e.p e.k ≤ N * (6 * N + 4) + (2 * N + 2) := by
    rw [produtoMontaLadoSteps_eq]
    exact Nat.add_le_add (Nat.mul_le_mul hp (by omega)) (by omega)
  have hinner : 5 * (e.p * e.k + e.k) + 8 ≤ 5 * (N * N + N) + 8 := by
    nlinarith
  have hemit0 := emissaoMontaLadoSteps_le (e.p * e.k) e.k e.casa
  have hemit : emissaoMontaLadoSteps (e.p * e.k) e.k e.casa ≤
      N * (5 * (N * N + N) + 8) + 1 := by
    calc
      _ ≤ e.k * (5 * (e.p * e.k + e.k) + 8) + 1 := hemit0
      _ ≤ e.k * (5 * (N * N + N) + 8) + 1 :=
        Nat.add_le_add_right (Nat.mul_le_mul_left _ hinner) 1
      _ ≤ N * (5 * (N * N + N) + 8) + 1 :=
        Nat.add_le_add_right (Nat.mul_le_mul_right _ hk) 1
  have hdrop : (codificaCasaPombo (e.casa.drop e.k)).length ≤ 2 * N := by
    calc
      _ ≤ 2 * (e.casa.drop e.k).length := codificaCasaPombo_length_le _
      _ ≤ 2 * e.casa.length := Nat.mul_le_mul_left _ (by simp)
      _ ≤ 2 * N := Nat.mul_le_mul_left _ hh
  change (2 * e.k + 1) + (2 * e.p + 1) + (e.q + 1) +
      produtoMontaLadoSteps e.p e.k + emissaoMontaLadoSteps (e.p * e.k) e.k e.casa +
      ((codificaCasaPombo (e.casa.drop e.k)).length + 1 + (e.p * e.k + e.k + 1) + 1) ≤
    64 * (N + 1) ^ 3
  nlinarith

/-- `Turing.TM2ComputableInPolyTime` da máquina compilada de `montaLadoPomboProgram`, com relógio
`64(X+1)³` e saída `(codificaLadoClausulaPombo e.k e.p e.casa).reverse` [REAL]. -/
noncomputable def montaLadoPomboReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => (codificaLadoClausulaPombo e.k e.p e.casa).reverse) := by
  let tempo : Polynomial ℕ := 64 * (Polynomial.X + 1) ^ 3
  refine
    { tm := compile montaLadoPomboProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro e
  have h := compile_evalsToInTime montaLadoPomboProgram (montaLadoPombo_run e)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile montaLadoPomboProgram)
      (codificaEntradaClausulaPombo e)
      (some (codificaLadoClausulaPombo e.k e.p e.casa).reverse)
      (montaLadoPomboSteps e) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_pow,
    Polynomial.eval_ofNat, Polynomial.eval_X] using montaLadoPomboSteps_le e

/-- `Turing.TM2ComputableInPolyTime` de `e ↦ codificaLadoClausulaPombo e.k e.p e.casa`: o lado `p` de
uma cláusula na ordem direta exigida por `List.range`, por composição (`comp_scratch`) do produtor
reverso com a reversão; a máquina composta é obtida por `Classical.choice` [REAL]. -/
noncomputable def montaLadoClausulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.p e.casa) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    montaLadoPomboReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro e
  have h := M.outputsFun e
  simpa [Function.comp_def] using h

end MontagemClausulaPombo

section LadoQClausulaPombo

/-- A entrada com `p` trocado por `q`: o produtor do lado `p`, aplicado a ela, dá o lado `q`. -/
def entradaClausulaLadoQ (e : EntradaClausulaPombo) : EntradaClausulaPombo :=
  { e with p := e.q }

/-- `Turing.TM2ComputableInPolyTime` de `e ↦ codificaLadoClausulaPombo e.k e.q e.casa`, lida na
codificação da entrada adaptada `entradaClausulaLadoQ e`: a máquina, os alfabetos e o relógio são os
de `montaLadoClausulaPombo_computaEmTempoPolinomial` [REAL]. -/
noncomputable def montaLadoClausulaPomboQ_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun e : EntradaClausulaPombo => codificaEntradaClausulaPombo (entradaClausulaLadoQ e))
      id (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.q e.casa) := by
  let M := montaLadoClausulaPombo_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro e
  have h := M.outputsFun (entradaClausulaLadoQ e)
  simpa [entradaClausulaLadoQ] using h

/-- A codificação do lado `p`, seguida da do lado `q` e de `fimC`, é a codificação da cláusula crua
`clausulaCrua e.k e.p e.q e.casa` [REAL]. -/
theorem codificaLadosClausulaPombo (e : EntradaClausulaPombo) :
    codificaLadoClausulaPombo e.k e.p e.casa ++
        codificaLadoClausulaPombo e.k e.q e.casa ++ [Simbolo.fimC] =
      codificaClausula (clausulaCrua e.k e.p e.q e.casa) := by
  simp [codificaLadoClausulaPombo, ladoClausulaPombo, clausulaCrua,
    codificaClausula, List.flatMap_append, List.append_assoc]

/-!
Uma TM2 da cláusula inteira pede a composição que dá a mesma entrada original aos
contratos de `p` e de `q`; o contrato de `q` acima lê a entrada adaptada
`entradaClausulaLadoQ e`, e a composição está mais abaixo
(`montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial`, `montaClausulaPombo_computaEmTempoPolinomial`) [REAL].
-/

end LadoQClausulaPombo

section PonteSameInputClausula

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle da ponte: o carregador reetiquetado e as fases one-shot de saída. -/
inductive PonteClausulaLabel : Type
  | carga (label : UnaryTripleLoaderLabel)
  | emiteK | emiteKTick | emiteKSep | descartaP
  | emiteQ1 | emiteQ1Tick | guardaQ1 | separaQ1
  | restauraQ | incRestauraQ
  | emiteQ2 | emiteQ2Tick | separaQ2
  | copiaCasa | emiteCasa (s : UnaryFrameSym) | fim
  deriving DecidableEq, Fintype

/-- Reetiquetagem genérica de instruções do carregador. -/
def ponteClausulaRelabelOp {Λ : Type} (tag : Λ → PonteClausulaLabel) :
    Op UnaryFrameSym UnaryFrameSym Λ → Op UnaryFrameSym UnaryFrameSym PonteClausulaLabel
  | .pushOutput symbol next => .pushOutput symbol (tag next)
  | .pushWork₁ symbol next => .pushWork₁ symbol (tag next)
  | .pushWork₂ symbol next => .pushWork₂ symbol (tag next)
  | .moveInputWork₁ empty moved => .moveInputWork₁ (tag empty) (fun s => tag (moved s))
  | .moveWork₁Input empty moved => .moveWork₁Input (tag empty) (fun s => tag (moved s))
  | .moveInputWork₂ empty moved => .moveInputWork₂ (tag empty) (fun s => tag (moved s))
  | .moveWork₂Input empty moved => .moveWork₂Input (tag empty) (fun s => tag (moved s))
  | .moveWork₁Work₂ empty moved => .moveWork₁Work₂ (tag empty) (fun s => tag (moved s))
  | .moveWork₂Work₁ empty moved => .moveWork₂Work₁ (tag empty) (fun s => tag (moved s))
  | .copyInputWorks empty copied => .copyInputWorks (tag empty) (fun s => tag (copied s))
  | .popInput empty next => .popInput (tag empty) (fun s => tag (next s))
  | .popWork₁ empty next => .popWork₁ (tag empty) (fun s => tag (next s))
  | .popWork₂ empty next => .popWork₂ (tag empty) (fun s => tag (next s))
  | .inc₁ next => .inc₁ (tag next)
  | .inc₂ next => .inc₂ (tag next)
  | .inc₃ next => .inc₃ (tag next)
  | .dec₁ zero succ => .dec₁ (tag zero) (tag succ)
  | .dec₂ zero succ => .dec₂ (tag zero) (tag succ)
  | .dec₃ zero succ => .dec₃ (tag zero) (tag succ)
  | .jump next => .jump (tag next)
  | .halt => .halt

/-- Programa one-shot que transforma `[k,p,q] ++ casa` em `[k,q,q] ++ casa`,
com saída inicialmente reversa. -/
def ponteClausulaProgram : Program UnaryFrameSym UnaryFrameSym where
  Label := PonteClausulaLabel
  main := .carga .load₁
  op
    | .carga .ready => .jump .emiteK
    | .carga label => ponteClausulaRelabelOp PonteClausulaLabel.carga ((unaryTripleLoaderProgramFor _).op label)
    | .emiteK => .dec₁ .emiteKSep .emiteKTick
    | .emiteKTick => .pushOutput UnaryFrameSym.tick .emiteK
    | .emiteKSep => .pushOutput UnaryFrameSym.separator .descartaP
    | .descartaP => .dec₂ .emiteQ1 .descartaP
    | .emiteQ1 => .dec₃ .separaQ1 .emiteQ1Tick
    | .emiteQ1Tick => .pushOutput UnaryFrameSym.tick .guardaQ1
    | .guardaQ1 => .pushWork₁ UnaryFrameSym.tick .emiteQ1
    | .separaQ1 => .pushOutput UnaryFrameSym.separator .restauraQ
    | .restauraQ => .popWork₁ .emiteQ2 (fun _ => .incRestauraQ)
    | .incRestauraQ => .inc₃ .restauraQ
    | .emiteQ2 => .dec₃ .separaQ2 .emiteQ2Tick
    | .emiteQ2Tick => .pushOutput UnaryFrameSym.tick .emiteQ2
    | .separaQ2 => .pushOutput UnaryFrameSym.separator .copiaCasa
    | .copiaCasa => .popInput .fim (fun s => .emiteCasa s)
    | .emiteCasa s => .pushOutput s .copiaCasa
    | .fim => .halt

/-- Configuração completa da ponte. -/
def ponteClausulaCfg (rotulo : PonteClausulaLabel)
    (entrada saida : List UnaryFrameSym) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym := none)
    (teste : Bool := false) : BuilderCfg ponteClausulaProgram :=
  { initialCfg ponteClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := c₁
    counter₂ := c₂
    counter₃ := c₃ }

/-- Reetiquetagem genérica de configuração, com a mesma etiqueta em ambos lados. -/
private def ponteClausulaMapCfg {P : Program UnaryFrameSym UnaryFrameSym}
    (tag : P.Label → PonteClausulaLabel) (c : BuilderCfg P) : BuilderCfg ponteClausulaProgram where
  label := c.label.map tag
  buffer₁ := c.buffer₁
  buffer₂ := c.buffer₂
  test := c.test
  input := c.input
  output := c.output
  work₁ := c.work₁
  work₂ := c.work₂
  counter₁ := c.counter₁
  counter₂ := c.counter₂
  counter₃ := c.counter₃

/-- Reetiquetagem de uma configuração do carregador. -/
def ponteClausulaLiftCfg (c : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym)) :
    BuilderCfg ponteClausulaProgram :=
  ponteClausulaMapCfg PonteClausulaLabel.carga c

private theorem ponteClausula_relabel_stepOp
    {P : Program UnaryFrameSym UnaryFrameSym} (tag : P.Label → PonteClausulaLabel)
    (op : Op UnaryFrameSym UnaryFrameSym P.Label) (c : BuilderCfg P) :
    stepOp (ponteClausulaRelabelOp tag op) (ponteClausulaMapCfg tag c) =
      ponteClausulaMapCfg tag (stepOp op c) := by
  rcases c with ⟨label, b₁, b₂, test, input, output, w₁, w₂, c₁, c₂, c₃⟩
  cases op <;> simp only [ponteClausulaRelabelOp, ponteClausulaMapCfg, stepOp] <;>
    first | rfl | split <;> rfl

private theorem ponteClausula_op_carga (label : UnaryTripleLoaderLabel)
    (hexit : label ≠ .ready) :
    ponteClausulaProgram.op (.carga label) =
      ponteClausulaRelabelOp PonteClausulaLabel.carga ((unaryTripleLoaderProgramFor UnaryFrameSym).op label) := by
  cases label <;> simp_all [ponteClausulaProgram]

private theorem ponteClausula_lift_step
    (c : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym))
    (hexit : c.label ≠ some .ready) :
    step ponteClausulaProgram (ponteClausulaLiftCfg c) =
      Option.map ponteClausulaLiftCfg (step (unaryTripleLoaderProgramFor UnaryFrameSym) c) := by
  unfold step
  rw [show (ponteClausulaLiftCfg c).label = c.label.map .carga by rfl]
  cases hlabel : c.label with
  | none => rfl
  | some label =>
      have hlabelExit : label ≠ .ready := by
        intro h
        apply hexit
        simpa [hlabel] using congrArg some h
      simp only [Option.map_some]
      rw [ponteClausula_op_carga label hlabelExit]
      exact congrArg some
        (ponteClausula_relabel_stepOp PonteClausulaLabel.carga
          ((unaryTripleLoaderProgramFor UnaryFrameSym).op label) c)

private theorem ponteClausula_iterate_none {σ : Type} (f : σ → Option σ) : ∀ n : ℕ,
    (flip Option.bind f)^[n] none = none := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      change (flip Option.bind f)^[n] none = none
      exact ih

private theorem ponteClausula_halt_no_return
    (a b : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym))
    (ha : a.label = some .ready) (hb : b.label = some .ready) : ∀ n : ℕ,
    (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n]
      (step (unaryTripleLoaderProgramFor UnaryFrameSym) a) ≠ some b := by
  intro n
  let halted : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym) :=
    { a with label := none, buffer₁ := none, buffer₂ := none, test := false }
  have hstep : step (unaryTripleLoaderProgramFor UnaryFrameSym) a = some halted := by
    unfold step
    rw [ha]
    simp [unaryTripleLoaderProgramFor, stepOp, halted]
  cases n with
  | zero =>
      rw [hstep]
      intro h
      have hlabel := congrArg (fun cfg => cfg.label) (Option.some.inj h)
      simp [halted, hb] at hlabel
  | succ n =>
      rw [hstep, Function.iterate_succ_apply]
      change (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n]
        (step (unaryTripleLoaderProgramFor UnaryFrameSym) halted) ≠ some b
      have hnone : step (unaryTripleLoaderProgramFor UnaryFrameSym) halted = none := rfl
      rw [hnone, ponteClausula_iterate_none]
      simp

private theorem ponteClausula_lift_iterations :
    ∀ n : ℕ, ∀ a b : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym),
      (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n] (some a) = some b →
      b.label = some .ready →
      (flip Option.bind (step ponteClausulaProgram))^[n]
        (some (ponteClausulaLiftCfg a)) = some (ponteClausulaLiftCfg b) := by
  intro n
  induction n with
  | zero =>
      intro a b h _
      injection h with hab
      simp [hab]
  | succ n ih =>
      intro a b h hb
      rw [Function.iterate_succ_apply] at h ⊢
      change (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n]
        (step _ a) = some b at h
      change (flip Option.bind (step ponteClausulaProgram))^[n]
        (step ponteClausulaProgram (ponteClausulaLiftCfg a)) = some (ponteClausulaLiftCfg b)
      have haexit : a.label ≠ some .ready := by
        intro ha
        exact ponteClausula_halt_no_return a b ha hb n h
      cases hsource : step (unaryTripleLoaderProgramFor UnaryFrameSym) a with
      | none =>
          rw [hsource, ponteClausula_iterate_none] at h
          contradiction
      | some c =>
          have hsim := ponteClausula_lift_step a haexit
          rw [hsource] at hsim
          simp only [Option.map_some] at hsim
          rw [hsim]
          rw [hsource] at h
          exact ih c b h hb

/-- O carregador é correto dentro do programa one-shot. -/
def ponteClausula_loader_run (k p q : ℕ) (tail : List UnaryFrameSym) :
    EvalsToInTime (step ponteClausulaProgram)
      (ponteClausulaLiftCfg (unaryTripleLoaderCfgFor .load₁ none
        (encodeUnaryFrame [k, p, q] ++ tail) [] [] [] [] [] []))
      (some (ponteClausulaLiftCfg (unaryTripleLoaderReadyCfgFor k p q tail [] [] [])))
      (unaryTripleLoaderSteps k p q) := by
  have sourceRun := unaryTripleLoader_runFor (Δ := UnaryFrameSym)
    k p q tail [] [] []
  refine ⟨⟨sourceRun.steps, ?_⟩, sourceRun.steps_le_m⟩
  exact ponteClausula_lift_iterations sourceRun.steps _ _ sourceRun.evals_in_steps rfl

private theorem ponteClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private def ponteClausula_evalOfIterate {P : Program UnaryFrameSym UnaryFrameSym}
    {a b : BuilderCfg P} {n : ℕ}
    (h : (flip Option.bind (step P))^[n] (some a) = some b) :
    EvalsToInTime (step P) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩

private theorem ponteClausula_replicate_cons {α : Type} (n : ℕ) (a : α)
    (rest : List α) :
    List.replicate n a ++ a :: rest = a :: (List.replicate n a ++ rest) := by
  calc
    List.replicate n a ++ a :: rest = (List.replicate n a ++ [a]) ++ rest := by
      simp [List.append_assoc]
    _ = List.replicate (n + 1) a ++ rest := by rw [List.replicate_succ']
    _ = (a :: List.replicate n a) ++ rest := by rw [List.replicate_succ]
    _ = a :: (List.replicate n a ++ rest) := by simp

private theorem ponteClausula_emiteK_eval (k : ℕ) (tail saida : List UnaryFrameSym)
    (c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * k + 2]
      (some (ponteClausulaCfg .emiteK tail saida [] [] (List.replicate k ()) c₂ c₃
        buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .descartaP tail
        ((List.replicate k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse ++ saida) [] [] [] c₂ c₃
        buffer₁ buffer₂ false) := by
  induction k generalizing saida teste with
  | zero =>
      simp [ponteClausulaCfg, ponteClausulaProgram, initialCfg, step, stepOp, flip]
  | succ k ih =>
      rw [show 2 * (k + 1) + 2 = (2 * k + 2) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h2 : (flip Option.bind (step ponteClausulaProgram))
          ((flip Option.bind (step ponteClausulaProgram))
            (some (ponteClausulaCfg .emiteK tail saida [] []
              (() :: List.replicate k ()) c₂ c₃ buffer₁ buffer₂ teste))) =
          some (ponteClausulaCfg .emiteK tail (UnaryFrameSym.tick :: saida) [] []
            (List.replicate k ()) c₂ c₃ buffer₁ buffer₂ true) := by rfl
      rw [h2]
      simpa [List.replicate_succ, List.reverse_cons, List.append_assoc] using
        ih (UnaryFrameSym.tick :: saida) true

private theorem ponteClausula_descartaP_eval (p : ℕ) (tail saida : List UnaryFrameSym)
    (c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[p + 1]
      (some (ponteClausulaCfg .descartaP tail saida [] [] [] (List.replicate p ()) c₃
        buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .emiteQ1 tail saida [] [] [] [] c₃
        buffer₁ buffer₂ false) := by
  induction p generalizing teste with
  | zero =>
      simp [ponteClausulaCfg, ponteClausulaProgram, initialCfg, step, stepOp, flip]
  | succ p ih =>
      rw [Function.iterate_succ_apply]
      exact ih true

private theorem ponteClausula_emiteQ1_eval (q : ℕ) (tail saida trabalho : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[3 * q + 1]
      (some (ponteClausulaCfg .emiteQ1 tail saida trabalho [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .separaQ1 tail
        (List.replicate q UnaryFrameSym.tick ++ saida)
        (List.replicate q UnaryFrameSym.tick ++ trabalho) [] [] [] [] buffer₁ buffer₂ false) := by
  induction q generalizing saida trabalho teste with
  | zero =>
      simp [ponteClausulaCfg, ponteClausulaProgram, initialCfg, step, stepOp, flip]
  | succ q ih =>
      rw [show 3 * (q + 1) + 1 = (3 * q + 1) + 1 + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h3 : (flip Option.bind (step ponteClausulaProgram))
          ((flip Option.bind (step ponteClausulaProgram))
            ((flip Option.bind (step ponteClausulaProgram))
              (some (ponteClausulaCfg .emiteQ1 tail saida trabalho [] [] []
                (() :: List.replicate q ()) buffer₁ buffer₂ teste)))) =
          some (ponteClausulaCfg .emiteQ1 tail (UnaryFrameSym.tick :: saida) (UnaryFrameSym.tick :: trabalho)
            [] [] [] (List.replicate q ()) buffer₁ buffer₂ true) := by rfl
      rw [h3]
      simpa [ponteClausula_replicate_cons] using ih (UnaryFrameSym.tick :: saida) (UnaryFrameSym.tick :: trabalho) true

private theorem ponteClausula_restauraQ_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * q + 1]
      (some (ponteClausulaCfg .restauraQ tail saida (List.replicate q UnaryFrameSym.tick) []
        [] [] c₃ buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .emiteQ2 tail saida [] [] [] []
        (List.replicate q () ++ c₃) none buffer₂ teste) := by
  induction q generalizing c₃ buffer₁ with
  | zero =>
      simp [ponteClausulaCfg, ponteClausulaProgram, initialCfg, step, stepOp, flip]
  | succ q ih =>
      rw [show 2 * (q + 1) + 1 = (2 * q + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h2 : (flip Option.bind (step ponteClausulaProgram))
          ((flip Option.bind (step ponteClausulaProgram))
            (some (ponteClausulaCfg .restauraQ tail saida
              (UnaryFrameSym.tick :: List.replicate q UnaryFrameSym.tick) [] [] [] c₃ buffer₁ buffer₂ teste))) =
          some (ponteClausulaCfg .restauraQ tail saida (List.replicate q UnaryFrameSym.tick) []
            [] [] (() :: c₃) (some UnaryFrameSym.tick) buffer₂ teste) := by rfl
      rw [h2]
      simpa [ponteClausula_replicate_cons] using ih (() :: c₃) (some UnaryFrameSym.tick)

private theorem ponteClausula_emiteQ2_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * q + 1]
      (some (ponteClausulaCfg .emiteQ2 tail saida [] [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .separaQ2 tail (List.replicate q UnaryFrameSym.tick ++ saida)
        [] [] [] [] [] buffer₁ buffer₂ false) := by
  induction q generalizing saida teste with
  | zero =>
      simp [ponteClausulaCfg, ponteClausulaProgram, initialCfg, step, stepOp, flip]
  | succ q ih =>
      rw [show 2 * (q + 1) + 1 = (2 * q + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      have h2 : (flip Option.bind (step ponteClausulaProgram))
          ((flip Option.bind (step ponteClausulaProgram))
            (some (ponteClausulaCfg .emiteQ2 tail saida [] [] [] []
              (() :: List.replicate q ()) buffer₁ buffer₂ teste))) =
          some (ponteClausulaCfg .emiteQ2 tail (UnaryFrameSym.tick :: saida) [] [] [] []
            (List.replicate q ()) buffer₁ buffer₂ true) := by rfl
      rw [h2]
      simpa [List.replicate_succ, ponteClausula_replicate_cons] using
        ih (UnaryFrameSym.tick :: saida) true

/-- Custo de emitir duas cópias de `q`, com backup e restauração. -/
def ponteClausulaDuplaQSteps (q : ℕ) : ℕ :=
  1 + (2 * q + 1 + (2 * q + 1 + (1 + (3 * q + 1))))

private theorem ponteClausula_duplaQ_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[ponteClausulaDuplaQSteps q]
      (some (ponteClausulaCfg .emiteQ1 tail saida [] [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .copiaCasa tail
        (((List.replicate q UnaryFrameSym.tick ++ [UnaryFrameSym.separator]) ++
          (List.replicate q UnaryFrameSym.tick ++ [UnaryFrameSym.separator])).reverse ++ saida)
        [] [] [] [] [] none buffer₂ false) := by
  have h1 := ponteClausula_emiteQ1_eval q tail saida [] buffer₁ buffer₂ teste
  simp only [List.append_nil] at h1
  have hS1 : (flip Option.bind (step ponteClausulaProgram))^[1]
      (some (ponteClausulaCfg .separaQ1 tail (List.replicate q UnaryFrameSym.tick ++ saida)
        (List.replicate q UnaryFrameSym.tick) [] [] [] [] buffer₁ buffer₂ false)) =
      some (ponteClausulaCfg .restauraQ tail (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++ saida)
        (List.replicate q UnaryFrameSym.tick) [] [] [] [] buffer₁ buffer₂ false) := by rfl
  have hR := ponteClausula_restauraQ_eval q tail
    (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++ saida) [] buffer₁ buffer₂ false
  simp only [List.append_nil] at hR
  have h2 := ponteClausula_emiteQ2_eval q tail
    (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++ saida) none buffer₂ false
  have hS2 : (flip Option.bind (step ponteClausulaProgram))^[1]
      (some (ponteClausulaCfg .separaQ2 tail
        (List.replicate q UnaryFrameSym.tick ++
          (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++ saida))
        [] [] [] [] [] none buffer₂ false)) =
      some (ponteClausulaCfg .copiaCasa tail
        (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++
          (UnaryFrameSym.separator :: List.replicate q UnaryFrameSym.tick ++ saida))
        [] [] [] [] [] none buffer₂ false) := by rfl
  have h := ponteClausula_compor (flip Option.bind (step ponteClausulaProgram))
    (ponteClausula_compor (flip Option.bind (step ponteClausulaProgram))
      (ponteClausula_compor (flip Option.bind (step ponteClausulaProgram))
        (ponteClausula_compor (flip Option.bind (step ponteClausulaProgram)) h1 hS1) hR) h2) hS2
  simpa [ponteClausulaDuplaQSteps, List.reverse_append, List.append_assoc] using h

private theorem ponteClausula_copiaCasa_eval (casa saida : List UnaryFrameSym)
    (buffer₁ : Option UnaryFrameSym) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * casa.length + 1]
      (some (ponteClausulaCfg .copiaCasa casa saida [] [] [] [] [] buffer₁ none false)) =
      some (ponteClausulaCfg .fim [] (casa.reverse ++ saida) [] [] [] [] [] none none false) := by
  induction casa generalizing saida buffer₁ with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 1 =
        (2 * rest.length + 1) + 2 by omega, Function.iterate_add_apply]
      have h2 : (flip Option.bind (step ponteClausulaProgram))^[2]
          (some (ponteClausulaCfg .copiaCasa (a :: rest) saida [] [] [] [] []
            buffer₁ none false)) =
          some (ponteClausulaCfg .copiaCasa rest (a :: saida) [] [] [] [] []
            (some a) none false) := by rfl
      rw [h2]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

/-- Relógio público na ordem exata das fases compostas. -/
def ponteClausulaSteps (e : EntradaClausulaPombo) : ℕ :=
  1 + ((2 * (codificaCasaPombo e.casa).length + 1) +
    (ponteClausulaDuplaQSteps e.q + (e.p + 1 + (2 * e.k + 2 +
      (1 + unaryTripleLoaderSteps e.k e.p e.q)))))

/-- Execução pública completa da ponte, da entrada original à entrada adaptada
reversa, com pilhas, contadores e buffers limpos. -/
def ponteClausula_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step ponteClausulaProgram)
      (initialCfg ponteClausulaProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg ponteClausulaProgram
        (codificaEntradaClausulaPombo (entradaClausulaLadoQ e)).reverse))
      (ponteClausulaSteps e) := by
  have hL := ponteClausula_loader_run e.k e.p e.q (codificaCasaPombo e.casa)
  have hB : (flip Option.bind (step ponteClausulaProgram))^[1]
      (some (ponteClausulaLiftCfg (unaryTripleLoaderReadyCfgFor
        e.k e.p e.q (codificaCasaPombo e.casa) [] [] []))) =
      some (ponteClausulaCfg .emiteK (codificaCasaPombo e.casa) [] [] []
        (List.replicate e.k ()) (List.replicate e.p ()) (List.replicate e.q ())
        (some .separator) none false) := by rfl
  have hK := ponteClausula_emiteK_eval e.k (codificaCasaPombo e.casa) []
    (List.replicate e.p ()) (List.replicate e.q ()) (some .separator) none false
  simp only [List.append_nil] at hK
  have hP := ponteClausula_descartaP_eval e.p (codificaCasaPombo e.casa)
    ((List.replicate e.k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse)
    (List.replicate e.q ()) (some .separator) none false
  have hQ := ponteClausula_duplaQ_eval e.q (codificaCasaPombo e.casa)
    ((List.replicate e.k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse)
    (some .separator) none false
  have hC := ponteClausula_copiaCasa_eval (codificaCasaPombo e.casa)
    (((List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator]) ++
      (List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator])).reverse ++
      (List.replicate e.k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse) none
  have hF : (flip Option.bind (step ponteClausulaProgram))^[1]
      (some (ponteClausulaCfg .fim []
        ((codificaCasaPombo e.casa).reverse ++
          (((List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator]) ++
            (List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator])).reverse ++
            (List.replicate e.k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse))
        [] [] [] [] [] none none false)) =
      some (haltCfg ponteClausulaProgram
        ((codificaCasaPombo e.casa).reverse ++
          (((List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator]) ++
            (List.replicate e.q UnaryFrameSym.tick ++ [UnaryFrameSym.separator])).reverse ++
            (List.replicate e.k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse))) := by rfl
  let t₁ := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    hL (ponteClausula_evalOfIterate hB)
  let t₂ := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    t₁ (ponteClausula_evalOfIterate hK)
  let t₃ := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    t₂ (ponteClausula_evalOfIterate hP)
  let t₄ := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    t₃ (ponteClausula_evalOfIterate hQ)
  let t₅ := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    t₄ (ponteClausula_evalOfIterate hC)
  let full := EvalsToInTime.trans (step ponteClausulaProgram) _ _ _ _ _
    t₅ (ponteClausula_evalOfIterate hF)
  convert full using 1 <;> simp [ponteClausulaProgram, ponteClausulaLiftCfg,
    ponteClausulaMapCfg, unaryTripleLoaderCfgFor, initialCfg,
    codificaEntradaClausulaPombo, entradaClausulaLadoQ, codificaCasaPombo,
    encodeUnaryFrame, encodeUnaryFrameBlock, List.reverse_append, List.append_assoc,
    ponteClausulaSteps, ponteClausulaDuplaQSteps, unaryTripleLoaderSteps]

/-- A ponte pública é linear no tamanho serializado. -/
theorem ponteClausulaSteps_le (e : EntradaClausulaPombo) :
    ponteClausulaSteps e ≤ 24 * ((codificaEntradaClausulaPombo e).length + 1) := by
  let N := (codificaEntradaClausulaPombo e).length
  have hfields := entradaClausulaPombo_campos_le e
  have hcasa0 := codificaCasaPombo_length_le e.casa
  have hcasa : (codificaCasaPombo e.casa).length ≤ 2 * N := by
    apply hcasa0.trans
    have hh : e.casa.length ≤ N := by simpa [N] using (show e.casa.length ≤
      (codificaEntradaClausulaPombo e).length by omega)
    exact Nat.mul_le_mul_left 2 hh
  change 1 + ((2 * (codificaCasaPombo e.casa).length + 1) +
    (ponteClausulaDuplaQSteps e.q + (e.p + 1 + (2 * e.k + 2 +
      (1 + unaryTripleLoaderSteps e.k e.p e.q))))) ≤ 24 * (N + 1)
  simp [ponteClausulaDuplaQSteps, unaryTripleLoaderSteps]
  have hk : e.k ≤ N := by simpa [N] using (show e.k ≤
    (codificaEntradaClausulaPombo e).length by omega)
  have hp : e.p ≤ N := by simpa [N] using (show e.p ≤
    (codificaEntradaClausulaPombo e).length by omega)
  have hq : e.q ≤ N := by simpa [N] using (show e.q ≤
    (codificaEntradaClausulaPombo e).length by omega)
  nlinarith

/-- Contrato da ponte com a saída reversa e relógio `24(X+1)`. -/
noncomputable def ponteClausulaReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo =>
        (codificaEntradaClausulaPombo (entradaClausulaLadoQ e)).reverse) := by
  let tempo : Polynomial ℕ := 24 * (Polynomial.X + 1)
  refine
    { tm := compile ponteClausulaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro e
  have h := compile_evalsToInTime ponteClausulaProgram (ponteClausula_run e)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile ponteClausulaProgram)
      (codificaEntradaClausulaPombo e)
      (some (codificaEntradaClausulaPombo (entradaClausulaLadoQ e)).reverse)
      (ponteClausulaSteps e) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_ofNat,
    Polynomial.eval_X] using ponteClausulaSteps_le e

/-- A adaptação `p := q` é idempotente, como exige a codificação da saída. -/
@[simp] theorem entradaClausulaLadoQ_idempotente (e : EntradaClausulaPombo) :
    entradaClausulaLadoQ (entradaClausulaLadoQ e) = entradaClausulaLadoQ e := by
  cases e
  rfl

/-- Adaptadora pública: a mesma entrada original produz a entrada adaptada,
sem provas embutidas nem uma casa decodificada. -/
noncomputable def adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo
      (fun e : EntradaClausulaPombo => codificaEntradaClausulaPombo (entradaClausulaLadoQ e))
      entradaClausulaLadoQ := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    ponteClausulaReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := UnaryFrameSym))
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun e => by
        have h := M.outputsFun e
        simpa [Function.comp_def] using h }

/-- Lado `q` alimentado pela entrada original, pela composição da adaptadora
pública com o contrato que reutiliza o produtor do lado `p`. -/
noncomputable def montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.q e.casa) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial
    montaLadoClausulaPomboQ_computaEmTempoPolinomial
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun e => by
        have h := M.outputsFun e
        simpa [Function.comp_def, entradaClausulaLadoQ] using h }

end PonteSameInputClausula

section ConcatenacaoClausulaPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Código local dos oito símbolos em pares de frames ternários. -/
def simboloClausulaPar : Simbolo → UnaryFrameSym × UnaryFrameSym
  | .tick => (.tick, .tick)
  | .litT => (.tick, .separator)
  | .litF => (.tick, .frameEnd)
  | .fimC => (.separator, .tick)
  | .fimF => (.separator, .separator)
  | .sep => (.separator, .frameEnd)
  | .um => (.frameEnd, .tick)
  | .zero => (.frameEnd, .separator)

/-- Inversa à esquerda do código local. -/
def simboloClausulaDePar : UnaryFrameSym → UnaryFrameSym → Simbolo
  | .tick, .tick => .tick
  | .tick, .separator => .litT
  | .tick, .frameEnd => .litF
  | .separator, .tick => .fimC
  | .separator, .separator => .fimF
  | .separator, .frameEnd => .sep
  | .frameEnd, .tick => .um
  | _, _ => .zero

@[simp] theorem simboloClausulaDePar_par (s : Simbolo) :
    simboloClausulaDePar (simboloClausulaPar s).1 (simboloClausulaPar s).2 = s := by
  cases s <;> rfl

/-- Programa mínimo para acrescentar `fimC` depois de drenar a entrada. -/
def fimCClausulaProgram : Program UnaryFrameSym Simbolo where
  Label := Unit ⊕ Unit ⊕ Unit
  main := .inl ()
  op
    | .inl () => .popInput (.inr (.inl ())) (fun _ => .inl ())
    | .inr (.inl ()) => .pushOutput .fimC (.inr (.inr ()))
    | .inr (.inr ()) => .halt

/-- Configuração do emissor de `fimC`, sem trabalho nem contadores. -/
def fimCClausulaCfg (rotulo : Unit ⊕ Unit ⊕ Unit)
    (entrada : List UnaryFrameSym) (saida : List Simbolo)
    (buffer : Option UnaryFrameSym := none) : BuilderCfg fimCClausulaProgram :=
  { initialCfg fimCClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem fimCClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem fimCClausula_drena_eval (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (buffer : Option UnaryFrameSym) :
    (flip Option.bind (step fimCClausulaProgram))^[entrada.length + 1]
      (some (fimCClausulaCfg (.inl ()) entrada saida buffer)) =
      some (fimCClausulaCfg (.inr (.inl ())) [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, Function.iterate_succ_apply]
      exact ih (some a)

/-- Custo exato do pequeno pós-processador. -/
def fimCClausulaSteps (n : ℕ) : ℕ := 1 + (1 + (n + 1))

/-- Execução do emissor de `fimC`, com entrada e buffer limpos. -/
def fimCClausula_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step fimCClausulaProgram)
      (initialCfg fimCClausulaProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg fimCClausulaProgram [Simbolo.fimC]))
      (fimCClausulaSteps (codificaEntradaClausulaPombo e).length) := by
  have hD := fimCClausula_drena_eval (codificaEntradaClausulaPombo e) [] none
  have hE : (flip Option.bind (step fimCClausulaProgram))^[1]
      (some (fimCClausulaCfg (.inr (.inl ())) [] [] none)) =
      some (fimCClausulaCfg (.inr (.inr ())) [] [Simbolo.fimC] none) := by rfl
  have hF : (flip Option.bind (step fimCClausulaProgram))^[1]
      (some (fimCClausulaCfg (.inr (.inr ())) [] [Simbolo.fimC] none)) =
      some (haltCfg fimCClausulaProgram [Simbolo.fimC]) := by rfl
  have h := fimCClausula_compor (flip Option.bind (step fimCClausulaProgram))
    (fimCClausula_compor (flip Option.bind (step fimCClausulaProgram)) hD hE) hF
  refine ⟨⟨fimCClausulaSteps (codificaEntradaClausulaPombo e).length, ?_⟩, le_rfl⟩
  simpa [fimCClausulaCfg, initialCfg, fimCClausulaProgram, fimCClausulaSteps] using h

/-- O pós-processador de `fimC` tem relógio linear. -/
noncomputable def fimCClausula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun _ : EntradaClausulaPombo => [Simbolo.fimC]) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 5
  refine
    { tm := compile fimCClausulaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro e
  have h := compile_evalsToInTime fimCClausulaProgram (fimCClausula_run e)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile fimCClausulaProgram)
      (codificaEntradaClausulaPombo e) (some [Simbolo.fimC])
      (fimCClausulaSteps (codificaEntradaClausulaPombo e).length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, fimCClausulaSteps, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_ofNat, Polynomial.eval_X]
  omega

/-- Concatenação dos dois lados sobre a entrada original e do marcador final. -/
noncomputable def montaClausulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaClausula (clausulaCrua e.k e.p e.q e.casa)) := by
  let lados := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    montaLadoClausulaPombo_computaEmTempoPolinomial
    montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial
  let completo := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    lados fimCClausula_computaEmTempoPolinomial
  refine
    { tm := completo.tm
      inputAlphabet := completo.inputAlphabet
      outputAlphabet := completo.outputAlphabet
      time := completo.time
      outputsFun := ?_ }
  intro e
  have h := completo.outputsFun e
  rw [codificaLadosClausulaPombo] at h
  exact h

end ConcatenacaoClausulaPombo

section CabecaFormulaFita

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Separação funcional da primeira cláusula e da cauda. -/
def separaCabecaFormula : FormulaCrua → Option (List (ℕ × Bool) × FormulaCrua)
  | [] => none
  | C :: resto => some (C, resto)

/-- Codec finito da resposta; os dois `none` separam e encerram os blocos da cabeça
e da cauda. -/
def codificaSeparacaoCabeca : Option (List (ℕ × Bool) × FormulaCrua) → List (Option Simbolo)
  | none => [none]
  | some (C, resto) =>
      (codificaClausula C).map some ++ [none] ++
        (codificaSoFormula resto).map some ++ [none]

/-- Controle da extração de cabeça e cauda. -/
inductive CabecaFormulaLabel : Type
  | cabeca | guardaCabeca (s : Simbolo) | fechaCabeca
  | vazio | emiteVazio
  | emiteResto | emiteRestoSimbolo (s : Simbolo) | marcaResto
  | restauraCabeca
  | emiteCabeca | emiteCabecaSimbolo (s : Simbolo) | marcaCabeca
  | fim | invalido
  deriving DecidableEq, Fintype

/-- Programa direto; a saída nasce na ordem reversa, e a reversão verificada é composta em
`separaCabecaFormula_computaEmTempoPolinomial`. -/
def cabecaFormulaProgram : Program Simbolo (Option Simbolo) where
  Label := CabecaFormulaLabel
  main := .cabeca
  op
    | .cabeca => .popInput .invalido fun
        | .fimF => .vazio
        | .fimC => .fechaCabeca
        | s => .guardaCabeca s
    | .guardaCabeca s => .pushWork₁ s .cabeca
    | .fechaCabeca => .pushWork₁ .fimC .restauraCabeca
    | .vazio => .popInput .emiteVazio (fun _ => .vazio)
    | .emiteVazio => .pushOutput none .fim
    | .emiteResto => .popInput .marcaResto (fun s => .emiteRestoSimbolo s)
    | .emiteRestoSimbolo s => .pushOutput (some s) .emiteResto
    | .marcaResto => .pushOutput none .fim
    | .restauraCabeca => .moveWork₁Input .emiteCabeca (fun _ => .restauraCabeca)
    | .emiteCabeca => .popInput .invalido (fun s => .emiteCabecaSimbolo s)
    | .emiteCabecaSimbolo s => .pushOutput (some s)
        (match s with
          | .fimC => .marcaCabeca
          | _ => .emiteCabeca)
    | .marcaCabeca => .pushOutput none .emiteResto
    | .fim => .halt
    | .invalido => .halt

/-- Configuração explícita; só `work₁` guarda a cabeça durante a extração. -/
def cabecaFormulaCfg (rotulo : CabecaFormulaLabel) (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (trabalho : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg cabecaFormulaProgram :=
  { initialCfg cabecaFormulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida
    work₁ := trabalho }

private theorem cabecaFormula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Leitura da primeira cláusula até `fimC`, sem perdê-la. -/
private theorem cabecaFormula_cabeca_eval (xs rest : List Simbolo)
    (saida : List (Option Simbolo)) (trabalho : List Simbolo)
    (buffer : Option Simbolo) (hs : Simbolo.fimC ∉ xs)
    (hf : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * xs.length + 2]
      (some (cabecaFormulaCfg .cabeca (xs ++ .fimC :: rest) saida trabalho buffer)) =
      some (cabecaFormulaCfg .restauraCabeca rest saida
        ((xs ++ [Simbolo.fimC]).reverse ++ trabalho) (some Simbolo.fimC)) := by
  induction xs generalizing trabalho buffer with
  | nil => rfl
  | cons a xs ih =>
      have hs' : Simbolo.fimC ∉ xs := by
        intro h
        apply hs
        simp [h]
      have hf' : Simbolo.fimF ∉ xs := by
        intro h
        apply hf
        simp [h]
      rw [List.length_cons, show 2 * (xs.length + 1) + 2 =
        (2 * xs.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step cabecaFormulaProgram))^[2]
          (some (cabecaFormulaCfg .cabeca (a :: (xs ++ .fimC :: rest)) saida trabalho buffer)) =
          some (cabecaFormulaCfg .cabeca (xs ++ .fimC :: rest) saida
            (a :: trabalho) (some a)) := by
        cases a <;> simp_all [Function.iterate_succ_apply, cabecaFormulaCfg,
          cabecaFormulaProgram, initialCfg, step, stepOp, flip]
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h2
        (ih (a :: trabalho) (some a) hs' hf')
      simpa [List.reverse_cons, List.append_assoc] using h

/-- A restauração devolve a cabeça à entrada, na ordem original, e esvazia `work₁`. -/
private theorem cabecaFormula_restaura_eval (trabalho entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[trabalho.length + 1]
      (some (cabecaFormulaCfg .restauraCabeca entrada saida trabalho buffer)) =
      some (cabecaFormulaCfg .emiteCabeca (trabalho.reverse ++ entrada) saida [] none) := by
  induction trabalho generalizing entrada buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show trabalho.length + 1 + 1 = (trabalho.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (cabecaFormulaCfg .restauraCabeca entrada saida (a :: trabalho) buffer)) =
          some (cabecaFormulaCfg .restauraCabeca (a :: entrada) saida trabalho (some a)) := by
        rfl
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h1
        (ih (a :: entrada) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Emissão da cabeça restaurada; o próprio `fimC` devolve a cauda à fase seguinte. -/
private theorem cabecaFormula_emiteCabeca_eval (xs rest : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo)
    (hs : Simbolo.fimC ∉ xs) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * xs.length + 3]
      (some (cabecaFormulaCfg .emiteCabeca (xs ++ .fimC :: rest) saida [] buffer)) =
      some (cabecaFormulaCfg .emiteResto rest
        (none :: ((xs ++ [Simbolo.fimC]).map some).reverse ++ saida) []
        (some Simbolo.fimC)) := by
  induction xs generalizing saida buffer with
  | nil => rfl
  | cons a xs ih =>
      have hs' : Simbolo.fimC ∉ xs := by
        intro h
        apply hs
        simp [h]
      rw [List.length_cons, show 2 * (xs.length + 1) + 3 =
        (2 * xs.length + 3) + 2 by omega]
      have h2 : (flip Option.bind (step cabecaFormulaProgram))^[2]
          (some (cabecaFormulaCfg .emiteCabeca (a :: (xs ++ .fimC :: rest)) saida [] buffer)) =
          some (cabecaFormulaCfg .emiteCabeca (xs ++ .fimC :: rest)
            (some a :: saida) [] (some a)) := by
        cases a <;> simp [Function.iterate_succ_apply, cabecaFormulaCfg,
          cabecaFormulaProgram, initialCfg, step, stepOp, flip] at hs ⊢
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h2
        (ih (some a :: saida) (some a) hs')
      simpa only [List.cons_append, List.map_cons, List.map_append, List.map_nil,
        List.reverse_cons, List.reverse_nil, List.nil_append, List.append_assoc] using h

/-- Emissão da cauda e de seu separador final. -/
private theorem cabecaFormula_resto_eval (rest : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * rest.length + 2]
      (some (cabecaFormulaCfg .emiteResto rest saida [] buffer)) =
      some (cabecaFormulaCfg .fim []
        (none :: (rest.map some).reverse ++ saida) [] none) := by
  induction rest generalizing saida buffer with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 2 =
        (2 * rest.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step cabecaFormulaProgram))^[2]
          (some (cabecaFormulaCfg .emiteResto (a :: rest) saida [] buffer)) =
          some (cabecaFormulaCfg .emiteResto rest (some a :: saida) [] (some a)) := by
        rfl
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h2
        (ih (some a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Drenagem do caso vazio, sem deixar símbolo no buffer. -/
private theorem cabecaFormula_vazio_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[entrada.length + 1]
      (some (cabecaFormulaCfg .vazio entrada saida [] buffer)) =
      some (cabecaFormulaCfg .emiteVazio [] saida [] none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 = (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (cabecaFormulaCfg .vazio (a :: entrada) saida [] buffer)) =
          some (cabecaFormulaCfg .vazio entrada saida [] (some a)) := by
        rfl
      exact cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h1 (ih (some a))

/-- O corpo de uma cláusula canônica não contém terminadores. -/
private theorem corpoClausula_sem_terminadores (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral ∧ Simbolo.fimF ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- Decomposição exata da codificação canônica em primeira cláusula e cauda. -/
private theorem codificaSoFormula_cons (C : List (ℕ × Bool)) (resto : FormulaCrua) :
    codificaSoFormula (C :: resto) = codificaClausula C ++ codificaSoFormula resto := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, List.append_assoc]

/-- Número exato de passos da máquina direta, cuja saída nasce reversa. -/
def separaCabecaFormulaSteps : FormulaCrua → ℕ
  | [] => (codificaSoFormula []).length + 3
  | C :: resto =>
      5 * (codificaClausula C).length + 2 * (codificaSoFormula resto).length + 5

/-- Execução completa, com todos os recursos auxiliares limpos antes de `halt`. -/
def separaCabecaFormula_run (f : FormulaCrua) :
    EvalsToInTime (step cabecaFormulaProgram)
      (initialCfg cabecaFormulaProgram (codificaSoFormula f))
      (some (haltCfg cabecaFormulaProgram
        (codificaSeparacaoCabeca (separaCabecaFormula f)).reverse))
      (separaCabecaFormulaSteps f) := by
  cases f with
  | nil =>
      have h1 : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (initialCfg cabecaFormulaProgram (codificaSoFormula []))) =
          some (cabecaFormulaCfg .vazio [Simbolo.sep] [] [] (some Simbolo.fimF)) := by
        rfl
      have hD := cabecaFormula_vazio_eval [Simbolo.sep] [] (some Simbolo.fimF)
      have hE : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (cabecaFormulaCfg .emiteVazio [] [] [] none)) =
          some (cabecaFormulaCfg .fim [] [none] [] none) := by
        rfl
      have hZ : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (cabecaFormulaCfg .fim [] [none] [] none)) =
          some (haltCfg cabecaFormulaProgram [none]) := by
        rfl
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram))
        (cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram))
          (cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) h1 hD) hE) hZ
      refine ⟨⟨5, ?_⟩, le_rfl⟩
      simpa [separaCabecaFormula, codificaSeparacaoCabeca] using h
  | cons C resto =>
      have hterm := corpoClausula_sem_terminadores C
      have hmain : cabecaFormulaProgram.main = CabecaFormulaLabel.cabeca := rfl
      have hH : (flip Option.bind (step cabecaFormulaProgram))^[2 * (codificaClausula C).length]
          (some (initialCfg cabecaFormulaProgram (codificaSoFormula (C :: resto)))) =
          some (cabecaFormulaCfg .restauraCabeca (codificaSoFormula resto) []
            (codificaClausula C).reverse (some Simbolo.fimC)) := by
        simpa [codificaSoFormula_cons, codificaClausula, cabecaFormulaCfg, initialCfg, hmain,
          Nat.mul_add, List.append_assoc] using
          (cabecaFormula_cabeca_eval (C.flatMap codificaLiteral) (codificaSoFormula resto)
            [] [] none hterm.1 hterm.2)
      have hR : (flip Option.bind (step cabecaFormulaProgram))^[(codificaClausula C).length + 1]
          (some (cabecaFormulaCfg .restauraCabeca (codificaSoFormula resto) []
            (codificaClausula C).reverse (some Simbolo.fimC))) =
          some (cabecaFormulaCfg .emiteCabeca
            (codificaClausula C ++ codificaSoFormula resto) [] [] none) := by
        simpa using (cabecaFormula_restaura_eval (codificaClausula C).reverse
          (codificaSoFormula resto) [] (some Simbolo.fimC))
      have hE : (flip Option.bind (step cabecaFormulaProgram))^[2 * (codificaClausula C).length + 1]
          (some (cabecaFormulaCfg .emiteCabeca
            (codificaClausula C ++ codificaSoFormula resto) [] [] none)) =
          some (cabecaFormulaCfg .emiteResto (codificaSoFormula resto)
            (none :: ((codificaClausula C).map some).reverse) [] (some Simbolo.fimC)) := by
        simpa [codificaClausula, Nat.mul_add, Nat.add_assoc, List.append_assoc] using
          (cabecaFormula_emiteCabeca_eval (C.flatMap codificaLiteral) (codificaSoFormula resto)
            [] none hterm.1)
      have hT := cabecaFormula_resto_eval (codificaSoFormula resto)
        (none :: ((codificaClausula C).map some).reverse) (some Simbolo.fimC)
      have hZ : (flip Option.bind (step cabecaFormulaProgram))^[1]
          (some (cabecaFormulaCfg .fim []
            (none :: ((codificaSoFormula resto).map some).reverse ++
              none :: ((codificaClausula C).map some).reverse) [] none)) =
          some (haltCfg cabecaFormulaProgram
            (none :: ((codificaSoFormula resto).map some).reverse ++
              none :: ((codificaClausula C).map some).reverse)) := by
        rfl
      have h := cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram))
        (cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram))
          (cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram))
            (cabecaFormula_compor (flip Option.bind (step cabecaFormulaProgram)) hH hR) hE) hT) hZ
      have hclock : 1 + (2 * (codificaSoFormula resto).length + 2 +
          (2 * (codificaClausula C).length + 1 +
            ((codificaClausula C).length + 1 + 2 * (codificaClausula C).length))) =
          5 * (codificaClausula C).length + 2 * (codificaSoFormula resto).length + 5 := by
        omega
      rw [hclock] at h
      refine ⟨⟨5 * (codificaClausula C).length + 2 * (codificaSoFormula resto).length + 5,
        ?_⟩, le_rfl⟩
      simpa [separaCabecaFormula, codificaSeparacaoCabeca, List.reverse_append,
        List.append_assoc] using h

/-- Cota linear uniforme para os passos exatos, incluindo o caso vazio. -/
theorem separaCabecaFormulaSteps_le (f : FormulaCrua) :
    separaCabecaFormulaSteps f ≤ 5 * (codificaSoFormula f).length + 5 := by
  cases f with
  | nil =>
      simp only [separaCabecaFormulaSteps]
      omega
  | cons C resto =>
      simp only [separaCabecaFormulaSteps, codificaSoFormula_cons, List.length_append]
      omega

/-- Contrato polinomial da máquina direta, antes da reversão da saída. -/
noncomputable def separaCabecaFormulaReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => (codificaSeparacaoCabeca (separaCabecaFormula f)).reverse) := by
  let tempo : Polynomial ℕ := 5 * Polynomial.X + 5
  refine
    { tm := compile cabecaFormulaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro f
  have h := compile_evalsToInTime cabecaFormulaProgram (separaCabecaFormula_run f)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile cabecaFormulaProgram)
      (codificaSoFormula f)
      (some (codificaSeparacaoCabeca (separaCabecaFormula f)).reverse)
      (separaCabecaFormulaSteps f) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using separaCabecaFormulaSteps_le f

/-- Extração polinomial da primeira cláusula e da cauda, no codec final declarado. -/
noncomputable def separaCabecaFormula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => codificaSeparacaoCabeca (separaCabecaFormula f)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    separaCabecaFormulaReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun f
  simpa [Function.comp_def] using h

end CabecaFormulaFita

section PreparacaoComparacaoPombo

/-- Preparação pura da comparação de uma célula.  A cabeça vem exclusivamente da
fórmula do estado e a casa limitada nunca é substituída por uma casa padrão. -/
def preparaComparacaoPombo (s : EstadoPomboSerial) :
    Option (List Simbolo × List Simbolo) :=
  match s.status with
  | .pronto _ => none
  | .andando =>
      match separaCabecaFormula s.resto with
      | none => none
      | some (C, _) =>
          match casaNumericaLimitada s.k s.global s.i with
          | none => none
          | some casa =>
              some (codificaClausula C,
                codificaClausula (clausulaCrua s.k s.p s.q casa))

/-- Codec finito da opção de duas fitas.  Os dois `none` finais delimitam os dois
blocos; em particular, `none` e `some ([], [])` têm códigos distintos. -/
def codificaPreparacaoComparacao :
    Option (List Simbolo × List Simbolo) → List (Option Simbolo)
  | none => [none]
  | some (atual, esperada) =>
      atual.map some ++ [none] ++ esperada.map some ++ [none]

/-- Palavra de saída da preparação da comparação, para a entrada `codificaPomboSerial`; a TM2
que a produz é `preparaComparacaoPombo_computaEmTempoPolinomial`. -/
def saidaPreparacaoComparacaoPombo (s : EstadoPomboSerial) : List (Option Simbolo) :=
  codificaPreparacaoComparacao (preparaComparacaoPombo s)

/-- Leitura de um bloco terminado pelo primeiro `none`, devolvendo também o sufixo. -/
def decodificaBlocoComparacao :
    List (Option Simbolo) → Option (List Simbolo × List (Option Simbolo))
  | [] => none
  | none :: rest => some ([], rest)
  | some s :: rest =>
      (fun p => (s :: p.1, p.2)) <$> decodificaBlocoComparacao rest

/-- Decodificador total do codec da preparação; a palavra `[none]` representa
somente a ausência de comparação. -/
def decodificaPreparacaoComparacao (w : List (Option Simbolo)) :
    Option (Option (List Simbolo × List Simbolo)) :=
  match decodificaBlocoComparacao w with
  | none => none
  | some (atual, rest) =>
      match rest with
      | [] => if atual = [] then some none else none
      | _ =>
          match decodificaBlocoComparacao rest with
          | none => none
          | some (esperada, resto) =>
              if resto = [] then some (some (atual, esperada)) else none

/-- O leitor de bloco recupera exatamente o prefixo e não consome o sufixo. -/
theorem decodificaBlocoComparacao_prefixo (bloco : List Simbolo)
    (rest : List (Option Simbolo)) :
    decodificaBlocoComparacao (bloco.map some ++ none :: rest) = some (bloco, rest) := by
  induction bloco with
  | nil => rfl
  | cons s bloco ih => simp [decodificaBlocoComparacao, ih]

/-- Round-trip completo, incluindo fitas vazias e a distinção de `none`. -/
@[simp] theorem decodificaPreparacaoComparacao_codifica
    (r : Option (List Simbolo × List Simbolo)) :
    decodificaPreparacaoComparacao (codificaPreparacaoComparacao r) = some r := by
  cases r with
  | none => rfl
  | some p =>
      rcases p with ⟨atual, esperada⟩
      cases esperada <;>
        simp [codificaPreparacaoComparacao, decodificaPreparacaoComparacao,
          decodificaBlocoComparacao, List.append_assoc, decodificaBlocoComparacao_prefixo]

/-- O codec da preparação é injetivo em todas as palavras, não apenas em cláusulas. -/
theorem codificaPreparacaoComparacao_injective :
    Function.Injective codificaPreparacaoComparacao := by
  intro a b h
  have hab : some a = some b := by
    rw [← decodificaPreparacaoComparacao_codifica a,
      ← decodificaPreparacaoComparacao_codifica b, h]
  exact Option.some.inj hab

/-- Com o estado andando, a fórmula restante `C :: rest` e orçamento suficiente
(`2 ^ s.k ≤ s.global`), a preparação devolve a codificação de `C` e a da cláusula da casa ideal
`casaNumerica s.k s.i`, determinada pelos campos da iteração. -/
theorem preparaComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    preparaComparacaoPombo s = some (codificaClausula C,
      codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := by
  simp [preparaComparacaoPombo, hs, hr, separaCabecaFormula,
    casaNumericaLimitada_some hpow]

/-- Forma literal da palavra de saída no caso apto; o contrato
`TM2ComputableInPolyTime codificaPomboSerial id saidaPreparacaoComparacaoPombo` é habitado por
`preparaComparacaoPombo_computaEmTempoPolinomial`. -/
theorem saidaPreparacaoComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    saidaPreparacaoComparacaoPombo s =
      (codificaClausula C).map some ++ [none] ++
        (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))).map some ++
        [none] := by
  rw [saidaPreparacaoComparacaoPombo, preparaComparacaoPombo_andando s C rest hs hr hpow]
  rfl

/-- Saturação da casa bloqueia toda a preparação, mesmo quando a fórmula tem cabeça. -/
theorem preparaComparacaoPombo_none_of_saturada (s : EstadoPomboSerial)
    (hc : casaNumericaLimitada s.k s.global s.i = none) :
    preparaComparacaoPombo s = none := by
  cases hs : s.status <;> cases hr : s.resto <;>
    simp [preparaComparacaoPombo, hs, hr, separaCabecaFormula, hc]

/-- Um estado pronto nunca é reinterpretado como uma nova comparação. -/
theorem preparaComparacaoPombo_none_of_pronto (s : EstadoPomboSerial)
    (r : Option Bool) (hs : s.status = .pronto r) : preparaComparacaoPombo s = none := by
  simp [preparaComparacaoPombo, hs]

/-- Uma fórmula restante vazia não fornece uma fita de cláusula atual. -/
theorem preparaComparacaoPombo_none_of_vazio (s : EstadoPomboSerial)
    (hs : s.status = .andando) (hr : s.resto = []) : preparaComparacaoPombo s = none := by
  simp [preparaComparacaoPombo, hs, hr, separaCabecaFormula]

/-- Correção direcional sem hipótese de orçamento: qualquer par produzido contém
uma cabeça real do estado e a cláusula da casa ideal; saturação não gera fita falsa. -/
theorem preparaComparacaoPombo_sound {s : EstadoPomboSerial}
    {fitas : List Simbolo × List Simbolo}
    (h : preparaComparacaoPombo s = some fitas) :
    ∃ C : List (ℕ × Bool), ∃ rest : FormulaCrua,
      s.status = .andando ∧ s.resto = C :: rest ∧
      fitas = (codificaClausula C,
        codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := by
  cases hs : s.status with
  | pronto r => simp [preparaComparacaoPombo, hs] at h
  | andando =>
      cases hr : s.resto with
      | nil => simp [preparaComparacaoPombo, hs, hr, separaCabecaFormula] at h
      | cons C rest =>
          cases hc : casaNumericaLimitada s.k s.global s.i with
          | none =>
              simp [preparaComparacaoPombo, hs, hr, separaCabecaFormula, hc] at h
          | some casa =>
              have hcasa : casa = casaNumerica s.k s.i := casaNumericaLimitada_valor hc
              subst casa
              refine ⟨C, rest, rfl, rfl, ?_⟩
              have hp : (codificaClausula C,
                  codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) =
                  fitas := by
                simpa [preparaComparacaoPombo, hs, hr, separaCabecaFormula, hc] using h
              exact hp.symm

end PreparacaoComparacaoPombo

section ProjecaoEstadoPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Os cinco campos numéricos na ordem material do estado serializado. -/
def contadoresPomboSerial (s : EstadoPomboSerial) : List ℕ :=
  [s.global, s.k, s.q, s.p, s.i]

/-- Valor de um contador; a restrição `Fin 5` torna o default inalcançável. -/
def contadorPombo (campo : Fin 5) (s : EstadoPomboSerial) : ℕ :=
  (contadoresPomboSerial s)[campo.val]?.getD 0

/-- Projeção funcional de um contador, sem o seu separador. -/
def projetaContadorPombo (campo : Fin 5) (s : EstadoPomboSerial) : List Simbolo :=
  List.replicate (contadorPombo campo s) Simbolo.tick

/-- Posição de controle: os cinco contadores e uma posição adicional para que o
sucessor de `Fin 5` nunca precise dar a volta. -/
inductive ProjetaContadorLabel : Type
  | le (atual : Fin 6)
  | emiteTick
  | drena
  | fim
  | invalido
  deriving DecidableEq, Fintype

/-- O alvo de cinco campos embutido nas seis posições de controle. -/
def projetaContadorAlvo (alvo : Fin 5) : Fin 6 := Fin.castAdd 1 alvo

/-- Programa genérico dos cinco contadores: pula prefixos, copia somente os ticks
do alvo, drena fórmula/status e todo sufixo restante e então para. -/
def projetaContadorProgram (alvo : Fin 5) : Program Simbolo Simbolo where
  Label := ProjetaContadorLabel
  main := .le 0
  op
    | .le atual => .popInput .invalido fun
        | .tick => if atual = projetaContadorAlvo alvo then .emiteTick else .le atual
        | .sep => if atual = projetaContadorAlvo alvo then .drena else .le (atual + 1)
        | _ => .invalido
    | .emiteTick => .pushOutput .tick (.le (projetaContadorAlvo alvo))
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .halt

/-- Configuração sem recursos auxiliares além do buffer de leitura. -/
def projetaContadorCfg (alvo : Fin 5) (rotulo : ProjetaContadorLabel)
    (entrada saida : List Simbolo) (buffer : Option Simbolo := none) :
    BuilderCfg (projetaContadorProgram alvo) :=
  { initialCfg (projetaContadorProgram alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem projetaContador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Um contador anterior ao alvo é consumido por inteiro, inclusive o separador. -/
private theorem projetaContador_pula_eval (alvo : Fin 5) (atual : Fin 6)
    (h : atual ≠ projetaContadorAlvo alvo) (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[n + 1]
      (some (projetaContadorCfg alvo (.le atual)
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaContadorCfg alvo (.le (atual + 1)) rest saida (some Simbolo.sep)) := by
  induction n generalizing buffer with
  | zero =>
      simp [codificaContadorPombo, projetaContadorCfg, projetaContadorProgram,
        initialCfg, step, stepOp, flip, h]
  | succ n ih =>
      have h1 : (flip Option.bind (step (projetaContadorProgram alvo)))^[1]
          (some (projetaContadorCfg alvo (.le atual)
            (codificaContadorPombo (n + 1) ++ rest) saida buffer)) =
          some (projetaContadorCfg alvo (.le atual)
            (codificaContadorPombo n ++ rest) saida (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          projetaContadorCfg, projetaContadorProgram, initialCfg, step, stepOp, flip, h]
      have hcomp := projetaContador_compor
        (flip Option.bind (step (projetaContadorProgram alvo))) h1 (ih (some Simbolo.tick))
      simpa [Nat.add_assoc] using hcomp

/-- O contador alvo é copiado sem o separador; a saída nasce reversa. -/
private theorem projetaContador_copia_eval (alvo : Fin 5) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[2 * n + 1]
      (some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaContadorCfg alvo .drena rest
        ((List.replicate n Simbolo.tick).reverse ++ saida) (some Simbolo.sep)) := by
  induction n generalizing saida buffer with
  | zero =>
      simp [codificaContadorPombo, projetaContadorCfg, projetaContadorProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      rw [show 2 * (n + 1) + 1 = (2 * n + 1) + 2 by omega]
      have h2 : (flip Option.bind (step (projetaContadorProgram alvo)))^[2]
          (some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
            (codificaContadorPombo (n + 1) ++ rest) saida buffer)) =
          some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
            (codificaContadorPombo n ++ rest) (Simbolo.tick :: saida) (some Simbolo.tick)) := by
        simp [Function.iterate_succ_apply, codificaContadorPombo, List.replicate_succ,
          List.append_assoc, projetaContadorCfg, projetaContadorProgram,
          initialCfg, step, stepOp, flip]
      have h := projetaContador_compor
        (flip Option.bind (step (projetaContadorProgram alvo))) h2
        (ih (Simbolo.tick :: saida) (some Simbolo.tick))
      simpa [List.replicate_succ, List.reverse_cons, List.append_assoc] using h

/-- O sufixo é totalmente drenado e o buffer termina limpo. -/
private theorem projetaContador_drena_eval (alvo : Fin 5)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[rest.length + 1]
      (some (projetaContadorCfg alvo .drena rest saida buffer)) =
      some (projetaContadorCfg alvo .fim [] saida none) := by
  induction rest generalizing buffer with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, show rest.length + 1 + 1 = (rest.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step (projetaContadorProgram alvo)))^[1]
          (some (projetaContadorCfg alvo .drena (a :: rest) saida buffer)) =
          some (projetaContadorCfg alvo .drena rest saida (some a)) := by
        rfl
      exact projetaContador_compor
        (flip Option.bind (step (projetaContadorProgram alvo))) h1 (ih (some a))

/-- Da primeira leitura do contador alvo até `halt`, com saída já igual à projeção. -/
private theorem projetaContador_selecionado_eval (alvo : Fin 5) (n : ℕ)
    (rest : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[2 * n + rest.length + 3]
      (some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
        (codificaContadorPombo n ++ rest) [] buffer)) =
      some (haltCfg (projetaContadorProgram alvo) (List.replicate n Simbolo.tick)) := by
  have hC := projetaContador_copia_eval alvo n rest [] buffer
  simp only [List.append_nil] at hC
  have hD := projetaContador_drena_eval alvo rest
    ((List.replicate n Simbolo.tick).reverse) (some Simbolo.sep)
  have hZ : (flip Option.bind (step (projetaContadorProgram alvo)))^[1]
      (some (projetaContadorCfg alvo .fim []
        ((List.replicate n Simbolo.tick).reverse) none)) =
      some (haltCfg (projetaContadorProgram alvo)
        ((List.replicate n Simbolo.tick).reverse)) := by
    rfl
  have h := projetaContador_compor (flip Option.bind (step (projetaContadorProgram alvo)))
    (projetaContador_compor (flip Option.bind (step (projetaContadorProgram alvo))) hC hD) hZ
  have hclock : 1 + (rest.length + 1 + (2 * n + 1)) = 2 * n + rest.length + 3 := by omega
  rw [hclock] at h
  simpa [List.reverse_replicate] using h

/-- Relógio exato: uma leitura por célula da fita, uma emissão adicional por tick
selecionado e dois passos de drenagem final e parada. -/
def projetaContadorPomboSteps (campo : Fin 5) (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + contadorPombo campo s + 2

/-- Existência operacional da família finita; a análise de `Fin 5` ocorre em `Prop`. -/
theorem projetaContadorPombo_run_nonempty (campo : Fin 5) (s : EstadoPomboSerial) :
    Nonempty (EvalsToInTime (step (projetaContadorProgram campo))
      (initialCfg (projetaContadorProgram campo) (codificaPomboSerial s))
      (some (haltCfg (projetaContadorProgram campo) (projetaContadorPombo campo s)))
      (projetaContadorPomboSteps campo s)) := by
  have hstart : initialCfg (projetaContadorProgram campo) (codificaPomboSerial s) =
      projetaContadorCfg campo (.le 0) (codificaPomboSerial s) [] none := rfl
  rw [hstart]
  fin_cases campo
  · let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    have h := projetaContador_selecionado_eval (0 : Fin 5) s.global R0 none
    simp only [show projetaContadorAlvo (0 : Fin 5) = (0 : Fin 6) by decide] at h
    have hclock : 2 * s.global + R0.length + 3 = projetaContadorPomboSteps (0 : Fin 5) s := by
      simp [R0, projetaContadorPomboSteps, contadorPombo, contadoresPomboSerial,
        codificaPomboSerial, codificaContadorPombo, List.length_append]
      omega
    rw [hclock] at h
    refine ⟨?_⟩
    refine ⟨⟨projetaContadorPomboSteps (0 : Fin 5) s, ?_⟩, le_rfl⟩
    simpa [R0, codificaPomboSerial, List.append_assoc, projetaContadorPombo,
      contadorPombo, contadoresPomboSerial] using h
  · let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    have hP0 := projetaContador_pula_eval (1 : Fin 5) (0 : Fin 6) (by decide)
      s.global R0 [] none
    have hS := projetaContador_selecionado_eval (1 : Fin 5) s.k R1 (some Simbolo.sep)
    simp only [show (0 : Fin 6) + 1 = 1 by decide,
      show projetaContadorAlvo (1 : Fin 5) = (1 : Fin 6) by decide] at hP0 hS
    have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by
      simp [R0, R1, List.append_assoc]
    rw [hR0] at hP0
    have h := projetaContador_compor (flip Option.bind (step (projetaContadorProgram 1))) hP0 hS
    have hclock : 2 * s.k + R1.length + 3 + (s.global + 1) =
        projetaContadorPomboSteps (1 : Fin 5) s := by
      simp [R1, projetaContadorPomboSteps, contadorPombo, contadoresPomboSerial,
        codificaPomboSerial, codificaContadorPombo, List.length_append]
      omega
    rw [hclock] at h
    refine ⟨?_⟩
    refine ⟨⟨projetaContadorPomboSteps (1 : Fin 5) s, ?_⟩, le_rfl⟩
    simpa [R0, R1, codificaPomboSerial, List.append_assoc, projetaContadorPombo,
      contadorPombo, contadoresPomboSerial] using h
  · let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R2 := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    have hP0 := projetaContador_pula_eval (2 : Fin 5) (0 : Fin 6) (by decide)
      s.global R0 [] none
    have hP1 := projetaContador_pula_eval (2 : Fin 5) (1 : Fin 6) (by decide)
      s.k R1 [] (some Simbolo.sep)
    have hS := projetaContador_selecionado_eval (2 : Fin 5) s.q R2 (some Simbolo.sep)
    simp only [show (0 : Fin 6) + 1 = 1 by decide, show (1 : Fin 6) + 1 = 2 by decide,
      show projetaContadorAlvo (2 : Fin 5) = (2 : Fin 6) by decide] at hP0 hP1 hS
    have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by
      simp [R0, R1, List.append_assoc]
    have hR1 : R1 = codificaContadorPombo s.q ++ R2 := by
      simp [R1, R2, List.append_assoc]
    simp only [hR0, hR1] at hP0 hP1
    have h := projetaContador_compor (flip Option.bind (step (projetaContadorProgram 2)))
      (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 2))) hP0 hP1) hS
    have hclock : 2 * s.q + R2.length + 3 + (s.k + 1 + (s.global + 1)) =
        projetaContadorPomboSteps (2 : Fin 5) s := by
      simp [R2, projetaContadorPomboSteps, contadorPombo, contadoresPomboSerial,
        codificaPomboSerial, codificaContadorPombo, List.length_append]
      omega
    rw [hclock] at h
    refine ⟨?_⟩
    refine ⟨⟨projetaContadorPomboSteps (2 : Fin 5) s, ?_⟩, le_rfl⟩
    simpa [R0, R1, R2, codificaPomboSerial, List.append_assoc, projetaContadorPombo,
      contadorPombo, contadoresPomboSerial] using h
  · let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R2 := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R3 := codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
      codificaStatusPombo s.status
    have hP0 := projetaContador_pula_eval (3 : Fin 5) (0 : Fin 6) (by decide)
      s.global R0 [] none
    have hP1 := projetaContador_pula_eval (3 : Fin 5) (1 : Fin 6) (by decide)
      s.k R1 [] (some Simbolo.sep)
    have hP2 := projetaContador_pula_eval (3 : Fin 5) (2 : Fin 6) (by decide)
      s.q R2 [] (some Simbolo.sep)
    have hS := projetaContador_selecionado_eval (3 : Fin 5) s.p R3 (some Simbolo.sep)
    simp only [show (0 : Fin 6) + 1 = 1 by decide, show (1 : Fin 6) + 1 = 2 by decide,
      show (2 : Fin 6) + 1 = 3 by decide,
      show projetaContadorAlvo (3 : Fin 5) = (3 : Fin 6) by decide] at hP0 hP1 hP2 hS
    have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by
      simp [R0, R1, List.append_assoc]
    have hR1 : R1 = codificaContadorPombo s.q ++ R2 := by
      simp [R1, R2, List.append_assoc]
    have hR2 : R2 = codificaContadorPombo s.p ++ R3 := by
      simp [R2, R3, List.append_assoc]
    simp only [hR0, hR1, hR2] at hP0 hP1 hP2
    have h := projetaContador_compor (flip Option.bind (step (projetaContadorProgram 3)))
      (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 3)))
        (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 3))) hP0 hP1) hP2) hS
    have hclock : 2 * s.p + R3.length + 3 + (s.q + 1 + (s.k + 1 + (s.global + 1))) =
        projetaContadorPomboSteps (3 : Fin 5) s := by
      simp [R3, projetaContadorPomboSteps, contadorPombo, contadoresPomboSerial,
        codificaPomboSerial, codificaContadorPombo, List.length_append]
      omega
    rw [hclock] at h
    refine ⟨?_⟩
    refine ⟨⟨projetaContadorPomboSteps (3 : Fin 5) s, ?_⟩, le_rfl⟩
    simpa [R0, R1, R2, R3, codificaPomboSerial, List.append_assoc, projetaContadorPombo,
      contadorPombo, contadoresPomboSerial] using h
  · let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R2 := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R3 := codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
      codificaStatusPombo s.status
    let R4 := codificaSoFormula s.resto ++ codificaStatusPombo s.status
    have hP0 := projetaContador_pula_eval (4 : Fin 5) (0 : Fin 6) (by decide)
      s.global R0 [] none
    have hP1 := projetaContador_pula_eval (4 : Fin 5) (1 : Fin 6) (by decide)
      s.k R1 [] (some Simbolo.sep)
    have hP2 := projetaContador_pula_eval (4 : Fin 5) (2 : Fin 6) (by decide)
      s.q R2 [] (some Simbolo.sep)
    have hP3 := projetaContador_pula_eval (4 : Fin 5) (3 : Fin 6) (by decide)
      s.p R3 [] (some Simbolo.sep)
    have hS := projetaContador_selecionado_eval (4 : Fin 5) s.i R4 (some Simbolo.sep)
    simp only [show (0 : Fin 6) + 1 = 1 by decide, show (1 : Fin 6) + 1 = 2 by decide,
      show (2 : Fin 6) + 1 = 3 by decide, show (3 : Fin 6) + 1 = 4 by decide,
      show projetaContadorAlvo (4 : Fin 5) = (4 : Fin 6) by decide] at hP0 hP1 hP2 hP3 hS
    have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by
      simp [R0, R1, List.append_assoc]
    have hR1 : R1 = codificaContadorPombo s.q ++ R2 := by
      simp [R1, R2, List.append_assoc]
    have hR2 : R2 = codificaContadorPombo s.p ++ R3 := by
      simp [R2, R3, List.append_assoc]
    have hR3 : R3 = codificaContadorPombo s.i ++ R4 := by
      simp [R3, R4, List.append_assoc]
    simp only [hR0, hR1, hR2, hR3] at hP0 hP1 hP2 hP3
    have h := projetaContador_compor (flip Option.bind (step (projetaContadorProgram 4)))
      (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 4)))
        (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 4)))
          (projetaContador_compor (flip Option.bind (step (projetaContadorProgram 4))) hP0 hP1)
          hP2) hP3) hS
    have hclock : 2 * s.i + R4.length + 3 +
        (s.p + 1 + (s.q + 1 + (s.k + 1 + (s.global + 1)))) =
        projetaContadorPomboSteps (4 : Fin 5) s := by
      simp [R4, projetaContadorPomboSteps, contadorPombo, contadoresPomboSerial,
        codificaPomboSerial, codificaContadorPombo, List.length_append]
      omega
    rw [hclock] at h
    refine ⟨?_⟩
    refine ⟨⟨projetaContadorPomboSteps (4 : Fin 5) s, ?_⟩, le_rfl⟩
    simpa [R0, R1, R2, R3, R4, codificaPomboSerial, List.append_assoc, projetaContadorPombo,
      contadorPombo, contadoresPomboSerial] using h

/-- Execução operacional concreta extraída da análise finita acima. -/
noncomputable def projetaContadorPombo_run (campo : Fin 5) (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaContadorProgram campo))
      (initialCfg (projetaContadorProgram campo) (codificaPomboSerial s))
      (some (haltCfg (projetaContadorProgram campo) (projetaContadorPombo campo s)))
      (projetaContadorPomboSteps campo s) :=
  Classical.choice (projetaContadorPombo_run_nonempty campo s)

/-- O valor escolhido nunca excede o tamanho do estado que contém seus ticks. -/
theorem contadorPombo_le_codifica (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorPombo campo s ≤ (codificaPomboSerial s).length := by
  fin_cases campo <;>
    simp [contadorPombo, contadoresPomboSerial, codificaPomboSerial,
      codificaContadorPombo, List.length_append] <;> omega

/-- Cota linear uniforme para a execução exata `N+n+2`. -/
theorem projetaContadorPomboSteps_le (campo : Fin 5) (s : EstadoPomboSerial) :
    projetaContadorPomboSteps campo s ≤ 2 * (codificaPomboSerial s).length + 2 := by
  have h := contadorPombo_le_codifica campo s
  unfold projetaContadorPomboSteps
  omega

/-- Família de cinco projeções TM2 reais, com entrada serializada e saída `id`. -/
noncomputable def projetaContadorPombo_computaEmTempoPolinomial (campo : Fin 5) :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (projetaContadorPombo campo) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 2
  refine
    { tm := compile (projetaContadorProgram campo)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime (projetaContadorProgram campo)
    (projetaContadorPombo_run campo s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (projetaContadorProgram campo))
      (codificaPomboSerial s) (some (projetaContadorPombo campo s))
      (projetaContadorPomboSteps campo s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using projetaContadorPomboSteps_le campo s

end ProjecaoEstadoPombo

section ProjecaoFormulaStatusPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Projeções funcionais restantes, sem decodificar a fórmula. -/
def projetaFormulaPombo (s : EstadoPomboSerial) : List Simbolo := codificaSoFormula s.resto

def projetaStatusPombo (s : EstadoPomboSerial) : List Simbolo := codificaStatusPombo s.status

/-- Controle da projeção da cauda: cinco contadores, fórmula ou status. -/
inductive ProjetaCaudaLabel : Type
  | pulaContador (atual : Fin 6)
  | leFormula
  | emiteFormula (s : Simbolo)
  | drena
  | pulaFormula
  | leStatus
  | emiteStatus (s : Simbolo)
  | fim
  | invalido
  deriving DecidableEq, Fintype

/-- Próxima fase após o separador de um contador; o quinto abre a cauda escolhida. -/
def projetaCaudaSep (alvo : Fin 2) (atual : Fin 6) : ProjetaCaudaLabel :=
  if atual = 4 then
    if alvo = 0 then .leFormula else .pulaFormula
  else
    .pulaContador (atual + 1)

/-- Programa direto das duas projeções; ambas as saídas nascem reversas. -/
def projetaCaudaProgram (alvo : Fin 2) : Program Simbolo Simbolo where
  Label := ProjetaCaudaLabel
  main := .pulaContador 0
  op
    | .pulaContador atual => .popInput .invalido fun
        | .tick => .pulaContador atual
        | .sep => projetaCaudaSep alvo atual
        | _ => .invalido
    | .leFormula => .popInput .invalido (fun s => .emiteFormula s)
    | .emiteFormula s => .pushOutput s (if s = .sep then .drena else .leFormula)
    | .drena => .popInput .fim (fun _ => .drena)
    | .pulaFormula => .popInput .invalido fun s => if s = .sep then .leStatus else .pulaFormula
    | .leStatus => .popInput .fim (fun s => .emiteStatus s)
    | .emiteStatus s => .pushOutput s .leStatus
    | .fim => .halt
    | .invalido => .halt

/-- Configuração da projeção da cauda, sem uso das pilhas de trabalho. -/
def projetaCaudaCfg (alvo : Fin 2) (rotulo : ProjetaCaudaLabel)
    (entrada saida : List Simbolo) (buffer : Option Simbolo := none) :
    BuilderCfg (projetaCaudaProgram alvo) :=
  { initialCfg (projetaCaudaProgram alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem projetaCauda_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Um contador qualquer do prefixo é descartado em `n+1` passos. -/
private theorem projetaCauda_pulaContador_eval (alvo : Fin 2) (atual : Fin 6)
    (n : ℕ) (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[n + 1]
      (some (projetaCaudaCfg alvo (.pulaContador atual)
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaCaudaCfg alvo (projetaCaudaSep alvo atual) rest saida
        (some Simbolo.sep)) := by
  induction n generalizing buffer with
  | zero =>
      simp [codificaContadorPombo, projetaCaudaCfg, projetaCaudaProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      have h1 : (flip Option.bind (step (projetaCaudaProgram alvo)))^[1]
          (some (projetaCaudaCfg alvo (.pulaContador atual)
            (codificaContadorPombo (n + 1) ++ rest) saida buffer)) =
          some (projetaCaudaCfg alvo (.pulaContador atual)
            (codificaContadorPombo n ++ rest) saida (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          projetaCaudaCfg, projetaCaudaProgram, initialCfg, step, stepOp, flip]
      have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        h1 (ih (some Simbolo.tick))
      simpa [Nat.add_assoc] using h

/-- O corpo de uma cláusula não contém o separador da fórmula/testemunha. -/
private theorem codificaClausula_sem_sep (C : List (ℕ × Bool)) :
    Simbolo.sep ∉ codificaClausula C := by
  induction C with
  | nil => simp [codificaClausula]
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaClausula, codificaLiteral] at ih ⊢

/-- O corpo `codificaFormula f` não contém `sep`; com `codificaSoFormula_eq_corpo_sep`, o
primeiro `sep` após os contadores é o fim de `codificaSoFormula`. -/
private theorem codificaFormula_sem_sep (f : FormulaCrua) : Simbolo.sep ∉ codificaFormula f := by
  induction f with
  | nil => simp [codificaFormula]
  | cons C f _ => simp [codificaFormula, codificaClausula_sem_sep]

/-- A testemunha vazia deixa apenas o separador depois do corpo da fórmula. -/
private theorem codificaSoFormula_eq_corpo_sep (f : FormulaCrua) :
    codificaSoFormula f = codificaFormula f ++ [Simbolo.sep] := by
  simp [codificaSoFormula, codificaEntrada, codificaBits]

/-- Cópia da fórmula inclusive `sep`, seguida da fase que drena o status. -/
private theorem projetaCauda_formula_eval (alvo : Fin 2) (xs status : List Simbolo)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.sep ∉ xs) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[2 * xs.length + 2]
      (some (projetaCaudaCfg alvo .leFormula (xs ++ .sep :: status) saida buffer)) =
      some (projetaCaudaCfg alvo .drena status ((xs ++ [Simbolo.sep]).reverse ++ saida)
        (some Simbolo.sep)) := by
  induction xs generalizing saida buffer with
  | nil => rfl
  | cons a xs ih =>
      have hs' : Simbolo.sep ∉ xs := by
        intro h
        apply hs
        simp [h]
      rw [List.length_cons, show 2 * (xs.length + 1) + 2 = (2 * xs.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step (projetaCaudaProgram alvo)))^[2]
          (some (projetaCaudaCfg alvo .leFormula (a :: (xs ++ .sep :: status)) saida buffer)) =
          some (projetaCaudaCfg alvo .leFormula (xs ++ .sep :: status)
            (a :: saida) (some a)) := by
        cases a <;> simp [Function.iterate_succ_apply, projetaCaudaCfg,
          projetaCaudaProgram, initialCfg, step, stepOp, flip] at hs ⊢
      have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        h2 (ih (a :: saida) (some a) hs')
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Drenagem genérica do status depois da projeção da fórmula. -/
private theorem projetaCauda_drena_eval (alvo : Fin 2)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[rest.length + 1]
      (some (projetaCaudaCfg alvo .drena rest saida buffer)) =
      some (projetaCaudaCfg alvo .fim [] saida none) := by
  induction rest generalizing buffer with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, show rest.length + 1 + 1 = (rest.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step (projetaCaudaProgram alvo)))^[1]
          (some (projetaCaudaCfg alvo .drena (a :: rest) saida buffer)) =
          some (projetaCaudaCfg alvo .drena rest saida (some a)) := by
        rfl
      exact projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        h1 (ih (some a))

/-- Descarte da fórmula até seu primeiro `sep`, sem copiar nenhum símbolo. -/
private theorem projetaCauda_pulaFormula_eval (alvo : Fin 2) (xs status : List Simbolo)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.sep ∉ xs) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[xs.length + 1]
      (some (projetaCaudaCfg alvo .pulaFormula (xs ++ .sep :: status) saida buffer)) =
      some (projetaCaudaCfg alvo .leStatus status saida (some Simbolo.sep)) := by
  induction xs generalizing buffer with
  | nil => rfl
  | cons a xs ih =>
      have hs' : Simbolo.sep ∉ xs := by
        intro h
        apply hs
        simp [h]
      rw [List.length_cons, show xs.length + 1 + 1 = (xs.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step (projetaCaudaProgram alvo)))^[1]
          (some (projetaCaudaCfg alvo .pulaFormula (a :: (xs ++ .sep :: status)) saida buffer)) =
          some (projetaCaudaCfg alvo .pulaFormula (xs ++ .sep :: status) saida (some a)) := by
        cases a <;> simp [projetaCaudaCfg, projetaCaudaProgram,
          initialCfg, step, stepOp, flip] at hs ⊢
      exact projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        h1 (ih (some a) hs')

/-- Cópia dos dois símbolos de status, em ordem reversa e com buffer final limpo. -/
private theorem projetaCauda_status_eval (alvo : Fin 2)
    (status saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[2 * status.length + 1]
      (some (projetaCaudaCfg alvo .leStatus status saida buffer)) =
      some (projetaCaudaCfg alvo .fim [] (status.reverse ++ saida) none) := by
  induction status generalizing saida buffer with
  | nil => rfl
  | cons a status ih =>
      rw [List.length_cons, show 2 * (status.length + 1) + 1 =
        (2 * status.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step (projetaCaudaProgram alvo)))^[2]
          (some (projetaCaudaCfg alvo .leStatus (a :: status) saida buffer)) =
          some (projetaCaudaCfg alvo .leStatus status (a :: saida) (some a)) := by
        rfl
      have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Número total de células nos cinco contadores, separadores incluídos. -/
def projetaCaudaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  s.global + s.k + s.q + s.p + s.i + 5

/-- Prefixo comum: da configuração inicial ao início de fórmula/status. -/
private theorem projetaCauda_aposContadores_eval (alvo : Fin 2) (s : EstadoPomboSerial) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[projetaCaudaPrefixoSteps s]
      (some (initialCfg (projetaCaudaProgram alvo) (codificaPomboSerial s))) =
      some (projetaCaudaCfg alvo (projetaCaudaSep alvo 4)
        (codificaSoFormula s.resto ++ codificaStatusPombo s.status) [] (some Simbolo.sep)) := by
  let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
    codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
    codificaSoFormula s.resto ++ codificaStatusPombo s.status
  let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
  let R2 := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
    codificaSoFormula s.resto ++ codificaStatusPombo s.status
  let R3 := codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status
  let R4 := codificaSoFormula s.resto ++ codificaStatusPombo s.status
  have hP0 := projetaCauda_pulaContador_eval alvo (0 : Fin 6) s.global R0 [] none
  have hP1 := projetaCauda_pulaContador_eval alvo (1 : Fin 6) s.k R1 [] (some Simbolo.sep)
  have hP2 := projetaCauda_pulaContador_eval alvo (2 : Fin 6) s.q R2 [] (some Simbolo.sep)
  have hP3 := projetaCauda_pulaContador_eval alvo (3 : Fin 6) s.p R3 [] (some Simbolo.sep)
  have hP4 := projetaCauda_pulaContador_eval alvo (4 : Fin 6) s.i R4 [] (some Simbolo.sep)
  simp only [projetaCaudaSep, show (0 : Fin 6) + 1 = 1 by decide,
    show (1 : Fin 6) + 1 = 2 by decide, show (2 : Fin 6) + 1 = 3 by decide,
    show (3 : Fin 6) + 1 = 4 by decide] at hP0 hP1 hP2 hP3 hP4
  have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by simp [R0, R1, List.append_assoc]
  have hR1 : R1 = codificaContadorPombo s.q ++ R2 := by simp [R1, R2, List.append_assoc]
  have hR2 : R2 = codificaContadorPombo s.p ++ R3 := by simp [R2, R3, List.append_assoc]
  have hR3 : R3 = codificaContadorPombo s.i ++ R4 := by simp [R3, R4, List.append_assoc]
  simp only [hR0, hR1, hR2, hR3] at hP0 hP1 hP2 hP3
  have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
    (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
      (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo)))
        (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram alvo))) hP0 hP1)
        hP2) hP3) hP4
  have hclock : s.i + 1 + (s.p + 1 + (s.q + 1 + (s.k + 1 + (s.global + 1)))) =
      projetaCaudaPrefixoSteps s := by
    unfold projetaCaudaPrefixoSteps
    omega
  rw [hclock] at h
  have hstart : initialCfg (projetaCaudaProgram alvo) (codificaPomboSerial s) =
      projetaCaudaCfg alvo (.pulaContador 0) (codificaPomboSerial s) [] none := rfl
  rw [hstart]
  simpa [R0, R4, codificaPomboSerial, projetaCaudaSep, List.append_assoc] using h

/-- Relógio exato da projeção direta da fórmula, com a saída reversa. -/
def projetaFormulaPomboReversaSteps (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + (codificaSoFormula s.resto).length + 2

/-- Execução completa da fórmula, sem decodificação ou reconstrução. -/
def projetaFormulaPomboReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaCaudaProgram 0))
      (initialCfg (projetaCaudaProgram 0) (codificaPomboSerial s))
      (some (haltCfg (projetaCaudaProgram 0) (projetaFormulaPombo s).reverse))
      (projetaFormulaPomboReversaSteps s) := by
  have hP := projetaCauda_aposContadores_eval (0 : Fin 2) s
  simp only [projetaCaudaSep, if_pos, codificaSoFormula_eq_corpo_sep,
    List.append_assoc] at hP
  have hF := projetaCauda_formula_eval (0 : Fin 2) (codificaFormula s.resto)
    (codificaStatusPombo s.status) [] (some Simbolo.sep) (codificaFormula_sem_sep s.resto)
  simp only [List.append_nil, ← codificaSoFormula_eq_corpo_sep] at hF
  have hD := projetaCauda_drena_eval (0 : Fin 2) (codificaStatusPombo s.status)
    (codificaSoFormula s.resto).reverse (some Simbolo.sep)
  have hZ : (flip Option.bind (step (projetaCaudaProgram 0)))^[1]
      (some (projetaCaudaCfg 0 .fim [] (codificaSoFormula s.resto).reverse none)) =
      some (haltCfg (projetaCaudaProgram 0) (codificaSoFormula s.resto).reverse) := by
    rfl
  have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 0)))
    (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 0)))
      (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 0))) hP hF) hD) hZ
  have hclock : 1 + ((codificaStatusPombo s.status).length + 1 +
      (2 * (codificaFormula s.resto).length + 2 + projetaCaudaPrefixoSteps s)) =
      projetaFormulaPomboReversaSteps s := by
    simp [projetaFormulaPomboReversaSteps, projetaCaudaPrefixoSteps,
      codificaPomboSerial, codificaContadorPombo, codificaSoFormula_eq_corpo_sep,
      List.length_append]
    omega
  rw [hclock] at h
  refine ⟨⟨projetaFormulaPomboReversaSteps s, ?_⟩, le_rfl⟩
  simpa [projetaFormulaPombo] using h

/-- Relógio exato da projeção direta do status, também com saída reversa. -/
def projetaStatusPomboReversaSteps (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + (codificaStatusPombo s.status).length + 2

/-- Execução completa do status: fórmula descartada até `sep` e cauda copiada. -/
def projetaStatusPomboReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaCaudaProgram 1))
      (initialCfg (projetaCaudaProgram 1) (codificaPomboSerial s))
      (some (haltCfg (projetaCaudaProgram 1) (projetaStatusPombo s).reverse))
      (projetaStatusPomboReversaSteps s) := by
  have hP := projetaCauda_aposContadores_eval (1 : Fin 2) s
  simp only [projetaCaudaSep, codificaSoFormula_eq_corpo_sep, List.append_assoc] at hP
  have hF := projetaCauda_pulaFormula_eval (1 : Fin 2) (codificaFormula s.resto)
    (codificaStatusPombo s.status) [] (some Simbolo.sep) (codificaFormula_sem_sep s.resto)
  have hS := projetaCauda_status_eval (1 : Fin 2) (codificaStatusPombo s.status) []
    (some Simbolo.sep)
  simp only [List.append_nil] at hS
  have hZ : (flip Option.bind (step (projetaCaudaProgram 1)))^[1]
      (some (projetaCaudaCfg 1 .fim [] (codificaStatusPombo s.status).reverse none)) =
      some (haltCfg (projetaCaudaProgram 1) (codificaStatusPombo s.status).reverse) := by
    rfl
  have h := projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 1)))
    (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 1)))
      (projetaCauda_compor (flip Option.bind (step (projetaCaudaProgram 1))) hP hF) hS) hZ
  have hclock : 1 + (2 * (codificaStatusPombo s.status).length + 1 +
      ((codificaFormula s.resto).length + 1 + projetaCaudaPrefixoSteps s)) =
      projetaStatusPomboReversaSteps s := by
    simp [projetaStatusPomboReversaSteps, projetaCaudaPrefixoSteps,
      codificaPomboSerial, codificaContadorPombo, codificaSoFormula_eq_corpo_sep,
      List.length_append]
    omega
  rw [hclock] at h
  refine ⟨⟨projetaStatusPomboReversaSteps s, ?_⟩, le_rfl⟩
  simpa [projetaStatusPombo] using h

/-- O relógio da projeção da fórmula, de saída reversa, é linear: no máximo
`2·|codificaPomboSerial s| + 2` passos. -/
theorem projetaFormulaPomboReversaSteps_le (s : EstadoPomboSerial) :
    projetaFormulaPomboReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 2 := by
  have hlen : (codificaSoFormula s.resto).length ≤ (codificaPomboSerial s).length := by
    simp [codificaPomboSerial, codificaContadorPombo, List.length_append]
    omega
  unfold projetaFormulaPomboReversaSteps
  omega

/-- O relógio da projeção do status, de saída reversa, é linear: no máximo
`2·|codificaPomboSerial s| + 2` passos. -/
theorem projetaStatusPomboReversaSteps_le (s : EstadoPomboSerial) :
    projetaStatusPomboReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 2 := by
  have hlen : (codificaStatusPombo s.status).length ≤ (codificaPomboSerial s).length := by
    simp [codificaPomboSerial, codificaContadorPombo, List.length_append]
    omega
  unfold projetaStatusPomboReversaSteps
  omega

/-- Contrato da fórmula antes da reversão, com relógio linear explícito. -/
noncomputable def projetaFormulaPomboReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaFormulaPombo s).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 2
  refine
    { tm := compile (projetaCaudaProgram 0)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime (projetaCaudaProgram 0) (projetaFormulaPomboReversa_run s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (projetaCaudaProgram 0))
      (codificaPomboSerial s) (some (projetaFormulaPombo s).reverse)
      (projetaFormulaPomboReversaSteps s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using projetaFormulaPomboReversaSteps_le s

/-- Projeção polinomial da fórmula, na ordem original de `codificaSoFormula`. -/
noncomputable def projetaFormulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id projetaFormulaPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaPomboReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h

/-- Contrato do status antes da reversão, com o mesmo envelope linear. -/
noncomputable def projetaStatusPomboReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaStatusPombo s).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 2
  refine
    { tm := compile (projetaCaudaProgram 1)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime (projetaCaudaProgram 1) (projetaStatusPomboReversa_run s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (projetaCaudaProgram 1))
      (codificaPomboSerial s) (some (projetaStatusPombo s).reverse)
      (projetaStatusPomboReversaSteps s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using projetaStatusPomboReversaSteps_le s

/-- Projeção polinomial dos dois símbolos de status, na ordem original. -/
noncomputable def projetaStatusPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id projetaStatusPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaStatusPomboReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h

end ProjecaoFormulaStatusPombo

section PreparacaoComparacaoTM2

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Converte os ticks projetados do estado em ticks de `UnaryFrameSym`. -/
def ticksParaFrameBody : LoopBody Simbolo UnaryFrameSym where
  emit s := if s = Simbolo.tick then [UnaryFrameSym.tick] else []
  cost _ := 1
  emit_length_le_cost s := by
    split <;> simp

/-- A conversão preserva exatamente a repetição unária. -/
theorem ticksParaFrame_replicate (n : ℕ) :
    (List.replicate n Simbolo.tick).flatMap ticksParaFrameBody.emit =
      List.replicate n UnaryFrameSym.tick := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simpa only [List.replicate_succ, List.flatMap_cons, ticksParaFrameBody, if_pos rfl,
        if_true, List.cons_append, List.nil_append] using congrArg (List.cons UnaryFrameSym.tick) ih

/-- Campo numérico projetado diretamente no alfabeto de frames. -/
def contadorFramePombo (campo : Fin 5) (s : EstadoPomboSerial) : List UnaryFrameSym :=
  List.replicate (contadorPombo campo s) UnaryFrameSym.tick

/-- Composição de uma projeção verificada com a conversão local de ticks. -/
noncomputable def projetaContadorFrame_computaEmTempoPolinomial (campo : Fin 5) :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (contadorFramePombo campo) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial campo)
    (boundedLoop_computableInPolyTime ticksParaFrameBody)
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, contadorFramePombo, projetaContadorPombo,
    ticksParaFrame_replicate] using h

/-- Controle da máquina que drena a entrada e emite um separador. -/
inductive SepConstPomboLabel : Type
  | drena | emite | fim
  deriving DecidableEq, Fintype

/-- Separador constante sem depender de a entrada ser vazia. -/
def sepConstPomboProgram : Program Simbolo UnaryFrameSym where
  Label := SepConstPomboLabel
  main := .drena
  op
    | .drena => .popInput .emite (fun _ => .drena)
    | .emite => .pushOutput .separator .fim
    | .fim => .halt

/-- Configuração da máquina constante. -/
def sepConstPomboCfg (rotulo : SepConstPomboLabel) (entrada : List Simbolo)
    (saida : List UnaryFrameSym) (buffer : Option Simbolo := none) :
    BuilderCfg sepConstPomboProgram :=
  { initialCfg sepConstPomboProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem sepConstPombo_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem sepConstPombo_drena_eval (entrada : List Simbolo)
    (saida : List UnaryFrameSym) (buffer : Option Simbolo) :
    (flip Option.bind (step sepConstPomboProgram))^[entrada.length + 1]
      (some (sepConstPomboCfg .drena entrada saida buffer)) =
      some (sepConstPomboCfg .emite [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 = (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step sepConstPomboProgram))^[1]
          (some (sepConstPomboCfg .drena (a :: entrada) saida buffer)) =
          some (sepConstPomboCfg .drena entrada saida (some a)) := by rfl
      exact sepConstPombo_compor (flip Option.bind (step sepConstPomboProgram)) h1 (ih (some a))

/-- Relógio exato da drenagem seguida da emissão constante. -/
def sepConstPomboSteps (s : EstadoPomboSerial) : ℕ := (codificaPomboSerial s).length + 3

/-- Execução do separador constante com entrada e buffer limpos no final. -/
def sepConstPombo_run (s : EstadoPomboSerial) :
    EvalsToInTime (step sepConstPomboProgram)
      (initialCfg sepConstPomboProgram (codificaPomboSerial s))
      (some (haltCfg sepConstPomboProgram [UnaryFrameSym.separator]))
      (sepConstPomboSteps s) := by
  have hD := sepConstPombo_drena_eval (codificaPomboSerial s) [] none
  have hE : (flip Option.bind (step sepConstPomboProgram))^[1]
      (some (sepConstPomboCfg .emite [] [] none)) =
      some (sepConstPomboCfg .fim [] [UnaryFrameSym.separator] none) := by rfl
  have hZ : (flip Option.bind (step sepConstPomboProgram))^[1]
      (some (sepConstPomboCfg .fim [] [UnaryFrameSym.separator] none)) =
      some (haltCfg sepConstPomboProgram [UnaryFrameSym.separator]) := by rfl
  have h := sepConstPombo_compor (flip Option.bind (step sepConstPomboProgram))
    (sepConstPombo_compor (flip Option.bind (step sepConstPomboProgram)) hD hE) hZ
  have hclock : 1 + (1 + ((codificaPomboSerial s).length + 1)) = sepConstPomboSteps s := by
    unfold sepConstPomboSteps
    omega
  rw [hclock] at h
  have hstart : initialCfg sepConstPomboProgram (codificaPomboSerial s) =
      sepConstPomboCfg .drena (codificaPomboSerial s) [] none := rfl
  rw [hstart]
  exact ⟨⟨sepConstPomboSteps s, h⟩, le_rfl⟩

/-- O separador constante tem relógio `X+3`. -/
noncomputable def sepConstPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun _ : EstadoPomboSerial => [UnaryFrameSym.separator]) := by
  let tempo : Polynomial ℕ := Polynomial.X + 3
  refine
    { tm := compile sepConstPomboProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime sepConstPomboProgram (sepConstPombo_run s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile sepConstPomboProgram)
      (codificaPomboSerial s) (some [UnaryFrameSym.separator]) (sepConstPomboSteps s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, sepConstPomboSteps, Polynomial.eval_add, Polynomial.eval_ofNat,
    Polynomial.eval_X]

/-- Campos `(k,i,global)` exigidos pela casa sem testemunha. -/
def camposCasaPombo (s : EstadoPomboSerial) : List Unit × (List Unit × List Unit) :=
  (List.replicate s.k (), List.replicate s.i (), List.replicate s.global ())

/-- Concatenação real de `k`, `i` e `global`, cada um com seu separador. -/
noncomputable def entradaCasaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      camposCasaPombo := by
  let K := projetaContadorFrame_computaEmTempoPolinomial 1
  let I := projetaContadorFrame_computaEmTempoPolinomial 4
  let B := projetaContadorFrame_computaEmTempoPolinomial 0
  let S := sepConstPombo_computaEmTempoPolinomial
  let K0 := unaryFrameSameInputConcat_computableInPolyTime K S
  let I0 := unaryFrameSameInputConcat_computableInPolyTime I S
  let B0 := unaryFrameSameInputConcat_computableInPolyTime B S
  let KI := unaryFrameSameInputConcat_computableInPolyTime K0 I0
  let KIB := unaryFrameSameInputConcat_computableInPolyTime KI B0
  refine
    { tm := KIB.tm
      inputAlphabet := KIB.inputAlphabet
      outputAlphabet := KIB.outputAlphabet
      time := KIB.time
      outputsFun := ?_ }
  intro s
  have h := KIB.outputsFun s
  simpa [camposCasaPombo, contadorFramePombo, contadorPombo, contadoresPomboSerial,
    entradaCasaFrame_eq, encodeUnaryFrame, encodeUnaryFrameBlock, List.append_assoc] using h

/-- Casa limitada diretamente sobre o estado serializado, com saturação preservada
como `none` no codec `codificaOpcaoBits`. -/
noncomputable def casaNumericaLimitadaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaOpcaoBits
      (fun s : EstadoPomboSerial => casaNumericaLimitada s.k s.global s.i) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaCasaPombo_computaEmTempoPolinomial
    casaNumericaLimitada_semTestemunha_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, camposCasaPombo] using h

/-- Converte o codec da opção de bits em campos de uma cláusula; o `none` final
é apenas delimitador e não acrescenta nenhum campo. -/
def opcaoBitsParaClausulaBody : LoopBody (Option Bool) UnaryFrameSym where
  emit
    | some false => [.separator]
    | some true => [.tick, .separator]
    | none => []
  cost
    | some _ => 2
    | none => 0
  emit_length_le_cost r := by
    cases r with
    | none => simp
    | some b => cases b <;> simp

/-- A conversão dá exatamente `encodeUnaryFrame ((r.getD []).map valorBitClausula)`; de `none` sai
o frame vazio. -/
theorem opcaoBitsParaClausula_flatMap (r : Option (List Bool)) :
    (codificaOpcaoBits r).flatMap opcaoBitsParaClausulaBody.emit =
      encodeUnaryFrame ((r.getD []).map valorBitClausula) := by
  cases r with
  | none => rfl
  | some bits =>
      induction bits with
      | nil => rfl
      | cons b bits ih =>
          cases b <;>
            simp [codificaOpcaoBits, opcaoBitsParaClausulaBody, encodeUnaryFrame,
              encodeUnaryFrameBlock, valorBitClausula] at ih ⊢ <;> exact ih

/-- Conversão tipada da saída da casa para os campos de montagem. -/
noncomputable def opcaoBitsParaClausula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaOpcaoBits id
      (fun r : Option (List Bool) => encodeUnaryFrame ((r.getD []).map valorBitClausula)) := by
  let B := boundedLoop_computableInPolyTime opcaoBitsParaClausulaBody
  refine
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := ?_ }
  intro r
  have h := B.outputsFun (codificaOpcaoBits r)
  simpa [opcaoBitsParaClausula_flatMap] using h

/-- Entrada de montagem associada aos campos do estado; o `getD` dá a lista vazia quando a casa
limitada satura, e o contrato da cláusula esperada, abaixo, só lê estados de casa disponível. -/
def entradaClausulaDeEstado (s : EstadoPomboSerial) : EntradaClausulaPombo :=
  ⟨s.k, s.p, s.q, (casaNumericaLimitada s.k s.global s.i).getD []⟩

/-- TM2 de tempo polinomial que leva `codificaPomboSerial s` a
`codificaEntradaClausulaPombo (entradaClausulaDeEstado s)`. -/
noncomputable def entradaClausulaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaEntradaClausulaPombo
      entradaClausulaDeEstado := by
  let K := projetaContadorFrame_computaEmTempoPolinomial 1
  let P := projetaContadorFrame_computaEmTempoPolinomial 3
  let Q := projetaContadorFrame_computaEmTempoPolinomial 2
  let S := sepConstPombo_computaEmTempoPolinomial
  let K0 := unaryFrameSameInputConcat_computableInPolyTime K S
  let P0 := unaryFrameSameInputConcat_computableInPolyTime P S
  let Q0 := unaryFrameSameInputConcat_computableInPolyTime Q S
  let KP := unaryFrameSameInputConcat_computableInPolyTime K0 P0
  let KPQ := unaryFrameSameInputConcat_computableInPolyTime KP Q0
  let H0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    casaNumericaLimitadaDeEstado_computaEmTempoPolinomial
    opcaoBitsParaClausula_computaEmTempoPolinomial
  let H := Classical.choice H0
  let KPQH := unaryFrameSameInputConcat_computableInPolyTime KPQ H
  refine
    { tm := KPQH.tm
      inputAlphabet := KPQH.inputAlphabet
      outputAlphabet := KPQH.outputAlphabet
      time := KPQH.time
      outputsFun := ?_ }
  intro s
  have h := KPQH.outputsFun s
  simpa [entradaClausulaDeEstado, codificaEntradaClausulaPombo, contadorFramePombo,
    contadorPombo, contadoresPomboSerial, encodeUnaryFrame, encodeUnaryFrameBlock,
    List.flatMap_append, List.append_assoc] using h

/-- Estados para os quais a casa limitada não saturou. -/
def EstadoCasaDisponivel : Type :=
  {s : EstadoPomboSerial // casaNumericaLimitada s.k s.global s.i ≠ none}

/-- No domínio disponível, o valor transportado é exatamente a casa ideal. -/
theorem casaDisponivel_getD (s : EstadoCasaDisponivel) :
    (casaNumericaLimitada s.1.k s.1.global s.1.i).getD [] = casaNumerica s.1.k s.1.i := by
  cases hc : casaNumericaLimitada s.1.k s.1.global s.1.i with
  | none => exact False.elim (s.2 hc)
  | some casa =>
      have hcasa := casaNumericaLimitada_valor hc
      simp [hcasa]

/-- Produção polinomial da cláusula esperada sobre estados com casa disponível.
A cabeça não é incluída neste contrato parcial e nenhum caso saturado é admitido. -/
noncomputable def clausulaEsperadaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun s : EstadoCasaDisponivel => codificaPomboSerial s.1) id
      (fun s : EstadoCasaDisponivel =>
        codificaClausula (clausulaCrua s.1.k s.1.p s.1.q (casaNumerica s.1.k s.1.i))) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaClausulaDeEstado_computaEmTempoPolinomial
    montaClausulaPombo_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s.1
  simpa [Function.comp_def, entradaClausulaDeEstado, casaDisponivel_getD] using h

end PreparacaoComparacaoTM2

section ParComparacaoPombo

open CLRS.Chapter34.Turing.PolyBuilder

/-- Palavra da separação de cabeça e cauda aplicada a `s.resto`: `codificaSeparacaoCabeca (separaCabecaFormula s.resto)`. -/
def cabecaCaudaFormulaDeEstado (s : EstadoPomboSerial) : List (Option Simbolo) :=
  codificaSeparacaoCabeca (separaCabecaFormula s.resto)

/-- TM2 polinomial, para todo estado `s`, que escreve `codificaSoFormula s.resto` a partir de `codificaPomboSerial s`
(a projeção da fórmula restante, com a saída lida pelo codec `codificaSoFormula`). -/
noncomputable def projetaFormulaTipadaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSoFormula
      (fun s : EstadoPomboSerial => s.resto) := by
  let P := projetaFormulaPombo_computaEmTempoPolinomial
  refine
    { tm := P.tm
      inputAlphabet := P.inputAlphabet
      outputAlphabet := P.outputAlphabet
      time := P.time
      outputsFun := ?_ }
  intro s
  have h := P.outputsFun s
  simpa [projetaFormulaPombo] using h

/-- TM2 polinomial, para todo estado `s`, que escreve `cabecaCaudaFormulaDeEstado s` a partir de `codificaPomboSerial s`
(a projeção de `s.resto` seguida da separação de cabeça e cauda). -/
noncomputable def separaCabecaFormulaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id cabecaCaudaFormulaDeEstado := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaTipadaPombo_computaEmTempoPolinomial
    separaCabecaFormula_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, cabecaCaudaFormulaDeEstado] using h

/-- Se `s.resto = C :: rest`, a palavra é `codificaClausula C`, um `none`, `codificaSoFormula rest` e um `none` final
(cada símbolo dentro de `some`, exceto os `none`). -/
theorem cabecaCaudaFormulaDeEstado_cons (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua) (hr : s.resto = C :: rest) :
    cabecaCaudaFormulaDeEstado s =
      (codificaClausula C).map some ++ [none] ++
        (codificaSoFormula rest).map some ++ [none] := by
  simp [cabecaCaudaFormulaDeEstado, hr, separaCabecaFormula, codificaSeparacaoCabeca]

end ParComparacaoPombo

section ClausulaTotalPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Cópia de `s` com `global := 1` e `k := 0`; os demais campos, inclusive `i`, ficam como em `s`. -/
def estadoPomboNaoSaturadoDe (s : EstadoPomboSerial) : EstadoPomboSerial :=
  {s with global := 1, k := 0}

/-- Para todo estado `s`, `casaNumericaLimitada` do estado com `global := 1` e `k := 0` não é `none`, qualquer que seja `i`. -/
theorem estadoPomboNaoSaturadoDe_disponivel (s : EstadoPomboSerial) :
    casaNumericaLimitada (estadoPomboNaoSaturadoDe s).k
      (estadoPomboNaoSaturadoDe s).global (estadoPomboNaoSaturadoDe s).i ≠ none := by
  simp [estadoPomboNaoSaturadoDe, casaNumericaLimitada, potenciaLimitada]

/-- `s` se `2 ^ s.k ≤ s.global` (a casa limitada não é `none`); senão `estadoPomboNaoSaturadoDe s`. -/
def estadoOuPadrao (s : EstadoPomboSerial) : EstadoPomboSerial :=
  if 2 ^ s.k ≤ s.global then s else estadoPomboNaoSaturadoDe s

/-- O par de `estadoOuPadrao s` com a prova de que a casa limitada dele não é `none`. -/
def estadoOuPadraoDisponivel (s : EstadoPomboSerial) : EstadoCasaDisponivel :=
  ⟨estadoOuPadrao s, by
    by_cases h : 2 ^ s.k ≤ s.global
    · simp [estadoOuPadrao, h, casaNumericaLimitada_some h]
    · simpa [estadoOuPadrao, h] using estadoPomboNaoSaturadoDe_disponivel s⟩

/-- Palavra de um símbolo: `vazio` se a entrada é vazia; senão `Simbolo.um` se `p` vale no primeiro elemento e
`Simbolo.zero` se não. -/
def primeiroSinal {Γ : Type} (p : Γ → Bool) (vazio : Simbolo) : List Γ → List Simbolo
  | [] => [vazio]
  | a :: _ => [if p a then Simbolo.um else Simbolo.zero]

/-- Controle finito do detector e da drenagem do sufixo. -/
inductive PrimeiroSinalLabel : Type
  | inicio | emite (s : Simbolo) | drena | fim
  deriving DecidableEq, Fintype

/-- Programa genérico do detector. -/
def primeiroSinalProgram {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo) :
    Program Γ Simbolo where
  Label := PrimeiroSinalLabel
  main := .inicio
  op
    | .inicio => .popInput (.emite vazio) (fun a => .emite (if p a then .um else .zero))
    | .emite s => .pushOutput s .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt

/-- Configuração do detector. -/
def primeiroSinalCfg {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo)
    (rotulo : PrimeiroSinalLabel) (entrada : List Γ) (saida : List Simbolo)
    (buffer : Option Γ := none) : BuilderCfg (primeiroSinalProgram p vazio) :=
  { initialCfg (primeiroSinalProgram p vazio) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem primeiroSinal_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem primeiroSinal_drena_eval {Γ : Type} [Fintype Γ]
    (p : Γ → Bool) (vazio : Simbolo) (entrada : List Γ) (saida : List Simbolo)
    (buffer : Option Γ) :
    (flip Option.bind (step (primeiroSinalProgram p vazio)))^[entrada.length + 1]
      (some (primeiroSinalCfg p vazio .drena entrada saida buffer)) =
      some (primeiroSinalCfg p vazio .fim [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 = (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step (primeiroSinalProgram p vazio)))^[1]
          (some (primeiroSinalCfg p vazio .drena (a :: entrada) saida buffer)) =
          some (primeiroSinalCfg p vazio .drena entrada saida (some a)) := by rfl
      exact primeiroSinal_compor (flip Option.bind (step (primeiroSinalProgram p vazio)))
        h1 (ih (some a))

/-- A cota de passos do detector: 4 na entrada vazia; `rest.length + 4` em `a :: rest`. -/
def primeiroSinalSteps {Γ : Type} : List Γ → ℕ
  | [] => 4
  | _ :: rest => rest.length + 4

/-- Para toda entrada, o programa do detector chega à configuração de parada com saída
`primeiroSinal p vazio entrada` em no máximo `primeiroSinalSteps entrada` passos. -/
def primeiroSinal_run {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo)
    (entrada : List Γ) :
    EvalsToInTime (step (primeiroSinalProgram p vazio))
      (initialCfg (primeiroSinalProgram p vazio) entrada)
      (some (haltCfg (primeiroSinalProgram p vazio) (primeiroSinal p vazio entrada)))
      (primeiroSinalSteps entrada) := by
  cases entrada with
  | nil =>
      exact ⟨⟨4, by rfl⟩, le_rfl⟩
  | cons a rest =>
      have h1 : (flip Option.bind (step (primeiroSinalProgram p vazio)))^[1]
          (some (initialCfg (primeiroSinalProgram p vazio) (a :: rest))) =
          some (primeiroSinalCfg p vazio (.emite (if p a then .um else .zero))
            rest [] (some a)) := by rfl
      have hE : (flip Option.bind (step (primeiroSinalProgram p vazio)))^[1]
          (some (primeiroSinalCfg p vazio (.emite (if p a then .um else .zero))
            rest [] (some a))) =
          some (primeiroSinalCfg p vazio .drena rest
            [if p a then Simbolo.um else Simbolo.zero] (some a)) := by rfl
      have hD := primeiroSinal_drena_eval p vazio rest
        [if p a then Simbolo.um else Simbolo.zero] (some a)
      have hZ : (flip Option.bind (step (primeiroSinalProgram p vazio)))^[1]
          (some (primeiroSinalCfg p vazio .fim []
            [if p a then Simbolo.um else Simbolo.zero] none)) =
          some (haltCfg (primeiroSinalProgram p vazio)
            [if p a then Simbolo.um else Simbolo.zero]) := by rfl
      have h := primeiroSinal_compor (flip Option.bind (step (primeiroSinalProgram p vazio)))
        (primeiroSinal_compor (flip Option.bind (step (primeiroSinalProgram p vazio)))
          (primeiroSinal_compor (flip Option.bind (step (primeiroSinalProgram p vazio)))
            h1 hE) hD) hZ
      have hclock : 1 + (rest.length + 1 + (1 + 1)) = primeiroSinalSteps (a :: rest) := by
        simp [primeiroSinalSteps]
        omega
      rw [hclock] at h
      exact ⟨⟨primeiroSinalSteps (a :: rest), h⟩, le_rfl⟩

/-- TM2 com cota de tempo `|entrada| + 4` que escreve `primeiroSinal p vazio entrada` para toda `entrada : List Γ`. -/
noncomputable def primeiroSinal_computaEmTempoPolinomial {Γ : Type} [Fintype Γ]
    (p : Γ → Bool) (vazio : Simbolo) :
    Turing.TM2ComputableInPolyTime id id (primeiroSinal p vazio) := by
  let tempo : Polynomial ℕ := Polynomial.X + 4
  refine
    { tm := compile (primeiroSinalProgram p vazio)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime (primeiroSinalProgram p vazio)
    (primeiroSinal_run p vazio entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (primeiroSinalProgram p vazio))
      entrada (some (primeiroSinal p vazio entrada)) (primeiroSinalSteps entrada) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  cases entrada <;> simp [primeiroSinalSteps, tempo, Polynomial.eval_add,
    Polynomial.eval_ofNat, Polynomial.eval_X]

/-- `casaPositivaSinal r` é `[Simbolo.um]` se `codificaOpcaoBits r` começa por um bit
(`r = some (b :: _)`) e `[Simbolo.zero]` se começa por `none` (`r = none` ou `r = some []`, que têm
a mesma codificação). `contadorZeroSinal w` é `[Simbolo.um]` se `w` é vazia e `[Simbolo.zero]`
senão. `contadorPositivoSinal w` é `[Simbolo.um]` se `w` não é vazia e `[Simbolo.zero]` se é vazia. -/
def casaPositivaSinal (r : Option (List Bool)) : List Simbolo :=
  primeiroSinal (fun a : Option Bool => a.isSome) Simbolo.zero (codificaOpcaoBits r)

def contadorZeroSinal (w : List Simbolo) : List Simbolo :=
  primeiroSinal (fun _ : Simbolo => false) Simbolo.um w

def contadorPositivoSinal (w : List Simbolo) : List Simbolo :=
  primeiroSinal (fun _ : Simbolo => true) Simbolo.zero w

/-- TM2 polinomial que escreve `casaPositivaSinal r` a partir de `codificaOpcaoBits r`, para toda `r : Option (List Bool)`. -/
noncomputable def casaPositivaSinal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaOpcaoBits id casaPositivaSinal := by
  let P := primeiroSinal_computaEmTempoPolinomial
    (fun a : Option Bool => a.isSome) Simbolo.zero
  refine
    { tm := P.tm
      inputAlphabet := P.inputAlphabet
      outputAlphabet := P.outputAlphabet
      time := P.time
      outputsFun := ?_ }
  intro r
  exact P.outputsFun (codificaOpcaoBits r)

/-- TM2 polinomial, para todo estado `s`, que escreve `casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)`. -/
noncomputable def casaPositivaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    casaNumericaLimitadaDeEstado_computaEmTempoPolinomial
    casaPositivaSinal_computaEmTempoPolinomial
  exact Classical.choice composed

/-- TM2 de tempo polinomial que, em todo estado `s`, escreve
`contadorZeroSinal (projetaContadorPombo 1 s)`: `[Simbolo.um]` se `s.k = 0` e `[Simbolo.zero]`
senão. -/
noncomputable def kZeroDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => contadorZeroSinal (projetaContadorPombo 1 s)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 1)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => false) Simbolo.um)
  exact Classical.choice composed

/-- TM2 polinomial, para todo estado `s`, que escreve `[Simbolo.um]` se `s.global > 0` e `[Simbolo.zero]` se `s.global = 0`
(`contadorPositivoSinal (projetaContadorPombo 0 s)`). -/
noncomputable def globalPositivoDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => contadorPositivoSinal (projetaContadorPombo 0 s)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 0)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  exact Classical.choice composed

/-- A concatenação de `casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)`,
`contadorZeroSinal (projetaContadorPombo 1 s)` e `contadorPositivoSinal (projetaContadorPombo 0 s)`:
três símbolos. -/
def tresSinaisPombo (s : EstadoPomboSerial) : List Simbolo :=
  casaPositivaSinal (casaNumericaLimitada s.k s.global s.i) ++
    contadorZeroSinal (projetaContadorPombo 1 s) ++
    contadorPositivoSinal (projetaContadorPombo 0 s)

/-- TM2 polinomial, para todo estado `s`, que escreve `tresSinaisPombo s` a partir de `codificaPomboSerial s`, cada sinal
calculado sobre a mesma entrada. -/
noncomputable def tresSinaisPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id tresSinaisPombo := by
  let PZ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    casaPositivaDeEstado_computaEmTempoPolinomial kZeroDeEstado_computaEmTempoPolinomial
  let PZG := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    PZ globalPositivoDeEstado_computaEmTempoPolinomial
  refine
    { tm := PZG.tm
      inputAlphabet := PZG.inputAlphabet
      outputAlphabet := PZG.outputAlphabet
      time := PZG.time
      outputsFun := ?_ }
  intro s
  exact PZG.outputsFun s

/-- `true` em `Simbolo.um`; `false` em qualquer outro símbolo. -/
def sinalPositivo : Simbolo → Bool
  | .um => true
  | _ => false

/-- Em `p :: z :: g :: _`: `[Simbolo.um]` se `p` é `um`, ou se `z` e `g` são `um`; senão
`[Simbolo.zero]`. Em entrada com menos de três símbolos: `[Simbolo.zero]`. -/
def disponibilidadeTres : List Simbolo → List Simbolo
  | p :: z :: g :: _ =>
      [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
        else Simbolo.zero]
  | _ => [Simbolo.zero]

/-- Controle do combinador de três sinais. -/
inductive DisponibilidadeLabel : Type
  | l0 | l1 (p : Simbolo) | l2 (p z : Simbolo) | emite (b : Bool) | drena | fim | invalido
  deriving DecidableEq, Fintype

/-- Programa do teste de três sinais. -/
def disponibilidadeProgram : Program Simbolo Simbolo where
  Label := DisponibilidadeLabel
  main := .l0
  op
    | .l0 => .popInput .invalido (fun p => .l1 p)
    | .l1 p => .popInput .invalido (fun z => .l2 p z)
    | .l2 p z => .popInput .invalido (fun g =>
        .emite (sinalPositivo p || (sinalPositivo z && sinalPositivo g)))
    | .emite b => .pushOutput (if b then .um else .zero) .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .pushOutput .zero .fim

/-- Para a entrada `[p, z, g]`, o programa chega à configuração de parada com saída `disponibilidadeTres [p, z, g]` em
no máximo 6 passos. -/
def disponibilidadeTres_run (p z g : Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram [p, z, g])
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres [p, z, g]))) 6 := by
  exact ⟨⟨6, by rfl⟩, le_rfl⟩

/-- Configuração para a drenagem de sufixos do combinador. -/
def disponibilidadeCfg (rotulo : DisponibilidadeLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg disponibilidadeProgram :=
  { initialCfg disponibilidadeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem disponibilidade_drena_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step disponibilidadeProgram))^[entrada.length + 1]
      (some (disponibilidadeCfg .drena entrada saida buffer)) =
      some (disponibilidadeCfg .fim [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 = (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step disponibilidadeProgram))^[1]
          (some (disponibilidadeCfg .drena (a :: entrada) saida buffer)) =
          some (disponibilidadeCfg .drena entrada saida (some a)) := by rfl
      exact primeiroSinal_compor (flip Option.bind (step disponibilidadeProgram)) h1 (ih (some a))

/-- Para a entrada `p :: z :: g :: rest`, o programa chega à configuração de parada com saída
`disponibilidadeTres (p :: z :: g :: rest)` em no máximo `rest.length + 6` passos. -/
def disponibilidadeTres_run_suffix (p z g : Simbolo) (rest : List Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram (p :: z :: g :: rest))
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres (p :: z :: g :: rest))))
      (rest.length + 6) := by
  have h4 : (flip Option.bind (step disponibilidadeProgram))^[4]
      (some (initialCfg disponibilidadeProgram (p :: z :: g :: rest))) =
      some (disponibilidadeCfg .drena rest
        [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
          else Simbolo.zero] (some g)) := by rfl
  have hD := disponibilidade_drena_eval rest
    [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
      else Simbolo.zero] (some g)
  have hZ : (flip Option.bind (step disponibilidadeProgram))^[1]
      (some (disponibilidadeCfg .fim []
        [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
          else Simbolo.zero] none)) =
      some (haltCfg disponibilidadeProgram
        [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
          else Simbolo.zero]) := by rfl
  have h := primeiroSinal_compor (flip Option.bind (step disponibilidadeProgram))
    (primeiroSinal_compor (flip Option.bind (step disponibilidadeProgram)) h4 hD) hZ
  have hclock : 1 + (rest.length + 1 + 4) = rest.length + 6 := by omega
  rw [hclock] at h
  exact ⟨⟨rest.length + 6, h⟩, le_rfl⟩

/-- A cota de passos do teste: 3, 4 e 5 nas entradas de comprimento 0, 1 e 2; `rest.length + 6` em
`_ :: _ :: _ :: rest`. -/
def disponibilidadeTresSteps : List Simbolo → ℕ
  | [] => 3
  | [_] => 4
  | [_, _] => 5
  | _ :: _ :: _ :: rest => rest.length + 6

/-- Para toda entrada `entrada : List Simbolo`, de qualquer comprimento, o programa chega à configuração de parada
com saída `disponibilidadeTres entrada` em no máximo `disponibilidadeTresSteps entrada` passos. -/
def disponibilidadeTres_run_all (entrada : List Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram entrada)
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres entrada)))
      (disponibilidadeTresSteps entrada) := by
  cases entrada with
  | nil => exact ⟨⟨3, by rfl⟩, le_rfl⟩
  | cons p rest =>
      cases rest with
      | nil => exact ⟨⟨4, by rfl⟩, le_rfl⟩
      | cons z rest =>
          cases rest with
          | nil => exact ⟨⟨5, by rfl⟩, le_rfl⟩
          | cons g rest => exact disponibilidadeTres_run_suffix p z g rest

/-- `disponibilidadeTresSteps entrada ≤ entrada.length + 6`. -/
theorem disponibilidadeTresSteps_le (entrada : List Simbolo) :
    disponibilidadeTresSteps entrada ≤ entrada.length + 6 := by
  cases entrada with
  | nil => simp [disponibilidadeTresSteps]
  | cons p rest =>
      cases rest with
      | nil => simp [disponibilidadeTresSteps]
      | cons z rest =>
          cases rest with
          | nil => simp [disponibilidadeTresSteps]
          | cons g rest => simp [disponibilidadeTresSteps]

/-- TM2 com cota de tempo `|entrada| + 6` que escreve `disponibilidadeTres entrada` para toda `entrada : List Simbolo`. -/
noncomputable def disponibilidadeTres_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id disponibilidadeTres := by
  let tempo : Polynomial ℕ := Polynomial.X + 6
  refine
    { tm := compile disponibilidadeProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime disponibilidadeProgram (disponibilidadeTres_run_all entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile disponibilidadeProgram)
      entrada (some (disponibilidadeTres entrada)) (disponibilidadeTresSteps entrada) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_ofNat, Polynomial.eval_X] using
    disponibilidadeTresSteps_le entrada

/-- Toda casa devolvida sem saturação tem exatamente `k` bits. -/
theorem casaNumericaLimitada_length_some {k B i : ℕ} {casa : List Bool}
    (hc : casaNumericaLimitada k B i = some casa) : casa.length = k := by
  rw [casaNumericaLimitada_valor hc, casaNumerica_length]

/-- Positividade da palavra de bits: `true` só em `some (_ :: _)`; `none` e `some []` dão `false`. -/
def casaPositivaBool : Option (List Bool) → Bool
  | some (_ :: _) => true
  | _ => false

/-- O sinal da casa: `[Simbolo.um]` se `casaPositivaBool r` e `[Simbolo.zero]` senão. -/
theorem casaPositivaSinal_eq (r : Option (List Bool)) :
    casaPositivaSinal r = [if casaPositivaBool r then Simbolo.um else Simbolo.zero] := by
  cases r with
  | none => rfl
  | some bits => cases bits <;> rfl

/-- No contador projetado do campo `campo`: `[Simbolo.um]` se ele é zero e `[Simbolo.zero]` senão. -/
theorem contadorZeroSinal_projeta (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorZeroSinal (projetaContadorPombo campo s) =
      [if contadorPombo campo s = 0 then Simbolo.um else Simbolo.zero] := by
  cases h : contadorPombo campo s <;>
    simp [contadorZeroSinal, projetaContadorPombo, h, List.replicate_succ, primeiroSinal]

/-- No contador projetado do campo `campo`: `[Simbolo.zero]` se ele é zero e `[Simbolo.um]` senão. -/
theorem contadorPositivoSinal_projeta (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorPositivoSinal (projetaContadorPombo campo s) =
      [if contadorPombo campo s = 0 then Simbolo.zero else Simbolo.um] := by
  cases h : contadorPombo campo s <;>
    simp [contadorPositivoSinal, projetaContadorPombo, h, List.replicate_succ, primeiroSinal]

/-- O sinal de `s.k = 0`. -/
theorem contadorZeroSinal_k (s : EstadoPomboSerial) :
    contadorZeroSinal (projetaContadorPombo 1 s) =
      [if s.k = 0 then Simbolo.um else Simbolo.zero] := by
  simpa [contadorPombo, contadoresPomboSerial] using contadorZeroSinal_projeta 1 s

/-- O sinal de `s.global > 0`. -/
theorem contadorPositivoSinal_global (s : EstadoPomboSerial) :
    contadorPositivoSinal (projetaContadorPombo 0 s) =
      [if s.global = 0 then Simbolo.zero else Simbolo.um] := by
  simpa [contadorPombo, contadoresPomboSerial] using contadorPositivoSinal_projeta 0 s

/-- A disponibilidade da casa no estado `s`: `[Simbolo.um]` se `2 ^ s.k ≤ s.global` (a casa numérica
limitada não satura) e `[Simbolo.zero]` senão. -/
def disponibilidadePombo (s : EstadoPomboSerial) : List Simbolo :=
  if 2 ^ s.k ≤ s.global then [Simbolo.um] else [Simbolo.zero]

/-- Em todo estado `s`, o teste dos três sinais devolve a disponibilidade da casa, também quando
`s.k = 0` e a casa é `some []`. -/
theorem disponibilidadeTres_tresSinais (s : EstadoPomboSerial) :
    disponibilidadeTres (tresSinaisPombo s) = disponibilidadePombo s := by
  simp only [tresSinaisPombo, casaPositivaSinal_eq, contadorZeroSinal_k,
    contadorPositivoSinal_global, List.cons_append, List.nil_append, disponibilidadeTres]
  by_cases hpow : 2 ^ s.k ≤ s.global
  · have hc := casaNumericaLimitada_some (i := s.i) hpow
    have hDisp : disponibilidadePombo s = [Simbolo.um] := by
      simp [disponibilidadePombo, hpow]
    rw [hc, hDisp]
    by_cases hk0 : s.k = 0
    · have hgpos : 0 < s.global := by
        have h1 : 1 ≤ s.global := by simpa [hk0] using hpow
        omega
      have hg0 : s.global ≠ 0 := by omega
      simp [hk0, hg0, sinalPositivo]
    · obtain ⟨k, hk⟩ : ∃ k, s.k = k + 1 := by
        cases hk' : s.k with
        | zero => contradiction
        | succ k => exact ⟨k, rfl⟩
      have hcpos : casaPositivaBool (some (casaNumerica s.k s.i)) = true := by
        cases hca : casaNumerica s.k s.i with
        | nil =>
            have hlen := congrArg List.length hca
            simp [casaNumerica_length, hk] at hlen
        | cons b casa => rfl
      simp [hcpos, sinalPositivo, hk0]
  · have hc : casaNumericaLimitada s.k s.global s.i = none := by
      unfold casaNumericaLimitada
      rw [potenciaLimitada_eq_min]
      have hmin : min (2 ^ s.k) (s.global + 1) = s.global + 1 := by
        apply min_eq_right
        omega
      simp [hmin]
    rw [hc]
    simp [disponibilidadePombo, hpow, casaPositivaBool]
    by_cases hk0 : s.k = 0
    · by_cases hg0 : s.global = 0
      · simp [hk0, hg0, sinalPositivo]
      · have hgpos : 0 < s.global := by omega
        rw [hk0] at hpow
        simp at hpow
        omega
    · simp [hk0, sinalPositivo]

/-- TM2 de tempo polinomial que, com entrada `codificaPomboSerial s`, escreve `disponibilidadePombo s`:
os três sinais compostos com o teste. -/
noncomputable def disponibilidadePombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id disponibilidadePombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    tresSinaisPombo_computaEmTempoPolinomial disponibilidadeTres_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, disponibilidadeTres_tresSinais] using h

/-- Cópia da fita original do estado, com o mesmo alfabeto intermediário `id`. -/
noncomputable def idFitaEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => codificaPomboSerial s) := by
  let I := scanCopy_computableInPolyTime (Γ := Simbolo)
  refine
    { tm := I.tm
      inputAlphabet := I.inputAlphabet
      outputAlphabet := I.outputAlphabet
      time := I.time
      outputsFun := ?_ }
  intro s
  simpa using I.outputsFun (codificaPomboSerial s)

/-- Controle da seleção entre estado real e estado seguro derivado. -/
inductive SelecaoEstadoLabel : Type
  | inicio | copia | emite (s : Simbolo)
  | padrao0 | padrao1 | padrao2 | pula (j : Fin 2)
  | fim | invalido
  deriving DecidableEq, Fintype

/-- No ramo saturado, `tick,sep,sep` codifica `global=1,k=0`; depois dois
contadores originais são descartados antes de copiar o sufixo comum. -/
def selecaoEstadoProgram : Program Simbolo Simbolo where
  Label := SelecaoEstadoLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | .um => .copia
        | .zero => .padrao0
        | _ => .invalido
    | .copia => .popInput .fim (fun s => .emite s)
    | .emite s => .pushOutput s .copia
    | .padrao0 => .pushOutput .tick .padrao1
    | .padrao1 => .pushOutput .sep .padrao2
    | .padrao2 => .pushOutput .sep (.pula 0)
    | .pula j => .popInput .invalido fun s =>
        if s = .sep then if j = 0 then .pula 1 else .copia else .pula j
    | .fim => .halt
    | .invalido => .halt

/-- Configuração da seleção. -/
def selecaoEstadoCfg (rotulo : SelecaoEstadoLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg selecaoEstadoProgram :=
  { initialCfg selecaoEstadoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem selecaoEstado_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Cópia de uma palavra para a saída reversa. -/
private theorem selecaoEstado_copia_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step selecaoEstadoProgram))^[2 * entrada.length + 1]
      (some (selecaoEstadoCfg .copia entrada saida buffer)) =
      some (selecaoEstadoCfg .fim [] (entrada.reverse ++ saida) none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step selecaoEstadoProgram))^[2]
          (some (selecaoEstadoCfg .copia (a :: entrada) saida buffer)) =
          some (selecaoEstadoCfg .copia entrada (a :: saida) (some a)) := by rfl
      have h := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Descarte de um dos dois primeiros contadores no ramo seguro. -/
private theorem selecaoEstado_pula_eval (atual : Fin 2) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step selecaoEstadoProgram))^[n + 1]
      (some (selecaoEstadoCfg (.pula atual) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (selecaoEstadoCfg (if atual = 0 then .pula 1 else .copia) rest saida
        (some Simbolo.sep)) := by
  induction n generalizing buffer with
  | zero =>
      simp [codificaContadorPombo, selecaoEstadoCfg, selecaoEstadoProgram,
        initialCfg, step, stepOp, flip]
  | succ n ih =>
      have h1 : (flip Option.bind (step selecaoEstadoProgram))^[1]
          (some (selecaoEstadoCfg (.pula atual) (codificaContadorPombo (n + 1) ++ rest)
            saida buffer)) =
          some (selecaoEstadoCfg (.pula atual) (codificaContadorPombo n ++ rest)
            saida (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          selecaoEstadoCfg, selecaoEstadoProgram, initialCfg, step, stepOp, flip]
      have h := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram))
        h1 (ih (some Simbolo.tick))
      simpa [Nat.add_assoc] using h

/-- Passos exatos da seleção, antes da reversão. -/
def selecaoEstadoReversaSteps (s : EstadoPomboSerial) : ℕ :=
  if 2 ^ s.k ≤ s.global then
    2 * (codificaPomboSerial s).length + 3
  else
    let resto := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    2 * resto.length + s.global + s.k + 8

/-- Execução da seleção do estado real ou seguro, com saída reversa. -/
def selecaoEstadoReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step selecaoEstadoProgram)
      (initialCfg selecaoEstadoProgram (disponibilidadePombo s ++ codificaPomboSerial s))
      (some (haltCfg selecaoEstadoProgram (codificaPomboSerial (estadoOuPadrao s)).reverse))
      (selecaoEstadoReversaSteps s) := by
  by_cases hpow : 2 ^ s.k ≤ s.global
  · have hD : disponibilidadePombo s = [Simbolo.um] := by simp [disponibilidadePombo, hpow]
    have hI : (flip Option.bind (step selecaoEstadoProgram))^[1]
        (some (initialCfg selecaoEstadoProgram
          (disponibilidadePombo s ++ codificaPomboSerial s))) =
        some (selecaoEstadoCfg .copia (codificaPomboSerial s) [] (some Simbolo.um)) := by
      simp [hD, selecaoEstadoCfg, selecaoEstadoProgram, initialCfg, step, stepOp, flip]
    have hC := selecaoEstado_copia_eval (codificaPomboSerial s) [] (some Simbolo.um)
    simp only [List.append_nil] at hC
    have hZ : (flip Option.bind (step selecaoEstadoProgram))^[1]
        (some (selecaoEstadoCfg .fim [] (codificaPomboSerial s).reverse none)) =
        some (haltCfg selecaoEstadoProgram (codificaPomboSerial s).reverse) := by rfl
    have h := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram))
      (selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hI hC) hZ
    have hclock : 1 + (2 * (codificaPomboSerial s).length + 1 + 1) =
        selecaoEstadoReversaSteps s := by simp [selecaoEstadoReversaSteps, hpow]; omega
    rw [hclock] at h
    refine ⟨⟨selecaoEstadoReversaSteps s, ?_⟩, le_rfl⟩
    simpa [estadoOuPadrao, hpow] using h
  · have hD : disponibilidadePombo s = [Simbolo.zero] := by simp [disponibilidadePombo, hpow]
    let R0 := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
      codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
      codificaSoFormula s.resto ++ codificaStatusPombo s.status
    let R1 := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    have hCodec : codificaPomboSerial s = codificaContadorPombo s.global ++ R0 := by
      simp [R0, codificaPomboSerial, List.append_assoc]
    have hI : (flip Option.bind (step selecaoEstadoProgram))^[1]
        (some (initialCfg selecaoEstadoProgram
          (disponibilidadePombo s ++ (codificaContadorPombo s.global ++ R0)))) =
        some (selecaoEstadoCfg .padrao0 (codificaContadorPombo s.global ++ R0) []
          (some Simbolo.zero)) := by
      simp [hD, selecaoEstadoCfg, selecaoEstadoProgram, initialCfg, step, stepOp, flip]
    have hP : (flip Option.bind (step selecaoEstadoProgram))^[3]
        (some (selecaoEstadoCfg .padrao0 (codificaContadorPombo s.global ++ R0) []
          (some Simbolo.zero))) =
        some (selecaoEstadoCfg (.pula 0) (codificaContadorPombo s.global ++ R0)
          [Simbolo.sep, Simbolo.sep, Simbolo.tick] (some Simbolo.zero)) := by rfl
    have hS0 := selecaoEstado_pula_eval (0 : Fin 2) s.global R0
      [Simbolo.sep, Simbolo.sep, Simbolo.tick] (some Simbolo.zero)
    have hS1 := selecaoEstado_pula_eval (1 : Fin 2) s.k R1
      [Simbolo.sep, Simbolo.sep, Simbolo.tick] (some Simbolo.sep)
    have hR0 : R0 = codificaContadorPombo s.k ++ R1 := by simp [R0, R1, List.append_assoc]
    simp only [if_neg (by decide : (1 : Fin 2) ≠ 0)] at hS1
    rw [← hR0] at hS1
    have hC := selecaoEstado_copia_eval R1 [Simbolo.sep, Simbolo.sep, Simbolo.tick]
      (some Simbolo.sep)
    have hZ : (flip Option.bind (step selecaoEstadoProgram))^[1]
        (some (selecaoEstadoCfg .fim []
          (R1.reverse ++ [Simbolo.sep, Simbolo.sep, Simbolo.tick]) none)) =
        some (haltCfg selecaoEstadoProgram
          (R1.reverse ++ [Simbolo.sep, Simbolo.sep, Simbolo.tick])) := by rfl
    have hIP := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hI hP
    have hIP0 := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hIP hS0
    have hIP01 := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hIP0 hS1
    have hIPC := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hIP01 hC
    have h := selecaoEstado_compor (flip Option.bind (step selecaoEstadoProgram)) hIPC hZ
    have hclock : 1 + (2 * R1.length + 1 + (s.k + 1 +
        (s.global + 1 + (3 + 1)))) = selecaoEstadoReversaSteps s := by
      simp [selecaoEstadoReversaSteps, hpow, R1]
      omega
    rw [hclock] at h
    have hout : R1.reverse ++ [Simbolo.sep, Simbolo.sep, Simbolo.tick] =
        (codificaPomboSerial (estadoOuPadrao s)).reverse := by
      simp [R1, estadoOuPadrao, estadoPomboNaoSaturadoDe, hpow,
        codificaPomboSerial, codificaContadorPombo, List.reverse_append, List.append_assoc]
    rw [← hout]
    rw [hCodec]
    exact ⟨⟨selecaoEstadoReversaSteps s, h⟩, le_rfl⟩

/-- Cota linear da seleção direta, incluindo o estado seguro. -/
theorem selecaoEstadoReversaSteps_le (s : EstadoPomboSerial) :
    selecaoEstadoReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 4 := by
  by_cases hpow : 2 ^ s.k ≤ s.global
  · simp [selecaoEstadoReversaSteps, hpow]
  · simp [selecaoEstadoReversaSteps, hpow, codificaPomboSerial,
      codificaContadorPombo, List.length_append]
    omega

/-- Seleção direta com saída reversa e relógio `2X+4`. -/
noncomputable def selecaoEstadoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun s : EstadoPomboSerial => disponibilidadePombo s ++ codificaPomboSerial s) id
      (fun s => (codificaPomboSerial (estadoOuPadrao s)).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 4
  refine
    { tm := compile selecaoEstadoProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime selecaoEstadoProgram (selecaoEstadoReversa_run s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile selecaoEstadoProgram)
      (disponibilidadePombo s ++ codificaPomboSerial s)
      (some (codificaPomboSerial (estadoOuPadrao s)).reverse)
      (selecaoEstadoReversaSteps s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hb := selecaoEstadoReversaSteps_le s
  have hd : (disponibilidadePombo s).length = 1 := by
    by_cases hpow : 2 ^ s.k ≤ s.global <;> simp [disponibilidadePombo, hpow]
  simp [tempo, List.length_append, hd, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_ofNat, Polynomial.eval_X]
  omega

/-- Seleção total do estado, já na ordem canônica. -/
noncomputable def selecaoEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaPomboSerial (estadoOuPadrao s)) := by
  let D := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    disponibilidadePombo_computaEmTempoPolinomial idFitaEstado_computaEmTempoPolinomial
  let DT : Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun s : EstadoPomboSerial => disponibilidadePombo s ++ codificaPomboSerial s) id := by
    refine
      { tm := D.tm
        inputAlphabet := D.inputAlphabet
        outputAlphabet := D.outputAlphabet
        time := D.time
        outputsFun := ?_ }
    intro s
    exact D.outputsFun s
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch DT
    selecaoEstadoReversa_computaEmTempoPolinomial
  let C := Classical.choice C0
  let R0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C
    (reverse_computableInPolyTime (Γ := Simbolo))
  let R := Classical.choice R0
  refine
    { tm := R.tm
      inputAlphabet := R.inputAlphabet
      outputAlphabet := R.outputAlphabet
      time := R.time
      outputsFun := ?_ }
  intro s
  have h := R.outputsFun s
  simpa [Function.comp_def] using h

/-- A mesma seleção, tipada pela prova interna de disponibilidade. -/
noncomputable def selecaoEstadoTipada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun e : EstadoCasaDisponivel => codificaPomboSerial e.1) estadoOuPadraoDisponivel := by
  let M := selecaoEstado_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  simpa [estadoOuPadraoDisponivel] using M.outputsFun s

/-- Cláusula produzida pelo estado real ou pelo estado seguro selecionado. -/
def clausulaEsperadaEscolhida (s : EstadoPomboSerial) : List Simbolo :=
  codificaClausula (clausulaCrua (estadoOuPadrao s).k (estadoOuPadrao s).p
    (estadoOuPadrao s).q (casaNumerica (estadoOuPadrao s).k (estadoOuPadrao s).i))

/-- Execução da cláusula esperada sobre o estado escolhido, sem prova externa. -/
noncomputable def clausulaEsperadaEscolhida_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id clausulaEsperadaEscolhida := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    selecaoEstadoTipada_computaEmTempoPolinomial
    clausulaEsperadaDeEstado_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, clausulaEsperadaEscolhida, estadoOuPadraoDisponivel] using h

/-- Codec não ambíguo da cláusula opcional: `none=[none]`, enquanto
`some []=[none,none]`. -/
def codificaOpcaoClausula : Option (List Simbolo) → List (Option Simbolo)
  | none => [none]
  | some w => w.map some ++ [none, none]

/-- Resultado total: a cláusula ideal no ramo disponível e `none` no saturado. -/
def clausulaEsperadaTotal (s : EstadoPomboSerial) : Option (List Simbolo) :=
  if 2 ^ s.k ≤ s.global then
    some (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)))
  else none

/-- Controle do pós-processador que descarta a saída do estado seguro. -/
inductive PosClausulaLabel : Type
  | inicio | copia | emite (s : Simbolo) | drena | marca | marcaFinal | fim | invalido
  deriving DecidableEq, Fintype

/-- O ramo `zero` drena toda a cláusula segura; o ramo `um` copia a real.
Ambos emitem um delimitador final antes de `halt`. -/
def posClausulaProgram : Program Simbolo (Option Simbolo) where
  Label := PosClausulaLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | .um => .copia
        | .zero => .drena
        | _ => .invalido
    | .copia => .popInput .marca (fun s => .emite s)
    | .emite s => .pushOutput (some s) .copia
    | .drena => .popInput .marcaFinal (fun _ => .drena)
    | .marca => .pushOutput none .marcaFinal
    | .marcaFinal => .pushOutput none .fim
    | .fim => .halt
    | .invalido => .halt

/-- Configuração do pós-processador. -/
def posClausulaCfg (rotulo : PosClausulaLabel) (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo := none) :
    BuilderCfg posClausulaProgram :=
  { initialCfg posClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem posClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Cópia da cláusula real para `Option Simbolo`, em ordem reversa. -/
private theorem posClausula_copia_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step posClausulaProgram))^[2 * entrada.length + 1]
      (some (posClausulaCfg .copia entrada saida buffer)) =
      some (posClausulaCfg .marca [] ((entrada.map some).reverse ++ saida) none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step posClausulaProgram))^[2]
          (some (posClausulaCfg .copia (a :: entrada) saida buffer)) =
          some (posClausulaCfg .copia entrada (some a :: saida) (some a)) := by rfl
      have h := posClausula_compor (flip Option.bind (step posClausulaProgram))
        h2 (ih (some a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Drenagem completa da cláusula do estado seguro. -/
private theorem posClausula_drena_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step posClausulaProgram))^[entrada.length + 1]
      (some (posClausulaCfg .drena entrada saida buffer)) =
      some (posClausulaCfg .marcaFinal [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 = (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step posClausulaProgram))^[1]
          (some (posClausulaCfg .drena (a :: entrada) saida buffer)) =
          some (posClausulaCfg .drena entrada saida (some a)) := by rfl
      exact posClausula_compor (flip Option.bind (step posClausulaProgram)) h1 (ih (some a))

/-- Passos exatos do pós-processador antes da reversão. -/
def posClausulaSteps (b : Bool) (w : List Simbolo) : ℕ :=
  if b then 2 * w.length + 5 else w.length + 4

/-- Execução total: preserva a cláusula real ou descarta a segura. -/
def posClausula_run (b : Bool) (w : List Simbolo) :
    EvalsToInTime (step posClausulaProgram)
      (initialCfg posClausulaProgram ([if b then Simbolo.um else Simbolo.zero] ++ w))
      (some (haltCfg posClausulaProgram
        (if b then (codificaOpcaoClausula (some w)).reverse else codificaOpcaoClausula none)))
      (posClausulaSteps b w) := by
  cases b with
  | true =>
      have hI : (flip Option.bind (step posClausulaProgram))^[1]
          (some (initialCfg posClausulaProgram (Simbolo.um :: w))) =
          some (posClausulaCfg .copia w [] (some Simbolo.um)) := by rfl
      have hC := posClausula_copia_eval w [] (some Simbolo.um)
      simp only [List.append_nil] at hC
      have hM : (flip Option.bind (step posClausulaProgram))^[2]
          (some (posClausulaCfg .marca [] (w.map some).reverse none)) =
          some (posClausulaCfg .fim [] ([none, none] ++ (w.map some).reverse) none) := by rfl
      have hZ : (flip Option.bind (step posClausulaProgram))^[1]
          (some (posClausulaCfg .fim [] ([none, none] ++ (w.map some).reverse) none)) =
          some (haltCfg posClausulaProgram ([none, none] ++ (w.map some).reverse)) := by rfl
      have h := posClausula_compor (flip Option.bind (step posClausulaProgram))
        (posClausula_compor (flip Option.bind (step posClausulaProgram))
          (posClausula_compor (flip Option.bind (step posClausulaProgram)) hI hC) hM) hZ
      have hclock : 1 + (2 + (2 * w.length + 1 + 1)) = posClausulaSteps true w := by
        simp [posClausulaSteps]
        omega
      rw [hclock] at h
      refine ⟨⟨posClausulaSteps true w, ?_⟩, le_rfl⟩
      simpa [codificaOpcaoClausula, List.reverse_append, List.append_assoc] using h
  | false =>
      have hI : (flip Option.bind (step posClausulaProgram))^[1]
          (some (initialCfg posClausulaProgram (Simbolo.zero :: w))) =
          some (posClausulaCfg .drena w [] (some Simbolo.zero)) := by rfl
      have hD := posClausula_drena_eval w [] (some Simbolo.zero)
      have hM : (flip Option.bind (step posClausulaProgram))^[1]
          (some (posClausulaCfg .marcaFinal [] [] none)) =
          some (posClausulaCfg .fim [] [none] none) := by rfl
      have hZ : (flip Option.bind (step posClausulaProgram))^[1]
          (some (posClausulaCfg .fim [] [none] none)) =
          some (haltCfg posClausulaProgram [none]) := by rfl
      have h := posClausula_compor (flip Option.bind (step posClausulaProgram))
        (posClausula_compor (flip Option.bind (step posClausulaProgram))
          (posClausula_compor (flip Option.bind (step posClausulaProgram)) hI hD) hM) hZ
      have hclock : 1 + (1 + (w.length + 1 + 1)) = posClausulaSteps false w := by
        simp [posClausulaSteps]
        omega
      rw [hclock] at h
      exact ⟨⟨posClausulaSteps false w, h⟩, le_rfl⟩

/-- Pós-processador direto com relógio `2X+4`. -/
noncomputable def posClausulaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : Bool × List Simbolo => [if p.1 then Simbolo.um else Simbolo.zero] ++ p.2) id
      (fun p => if p.1 then (codificaOpcaoClausula (some p.2)).reverse
        else codificaOpcaoClausula none) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 4
  refine
    { tm := compile posClausulaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨b, w⟩
  have h := compile_evalsToInTime posClausulaProgram (posClausula_run b w)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile posClausulaProgram)
      ([if b then Simbolo.um else Simbolo.zero] ++ w)
      (some (if b then (codificaOpcaoClausula (some w)).reverse
        else codificaOpcaoClausula none)) (posClausulaSteps b w) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  cases b with
  | false =>
      simp [tempo, posClausulaSteps, Polynomial.eval_add, Polynomial.eval_mul,
        Polynomial.eval_ofNat, Polynomial.eval_X]
      omega
  | true =>
      simp [tempo, posClausulaSteps, Polynomial.eval_add, Polynomial.eval_mul,
        Polynomial.eval_ofNat, Polynomial.eval_X]

/-- No ramo disponível, a seleção não altera o estado nem a cláusula. -/
theorem clausulaEsperadaEscolhida_real {s : EstadoPomboSerial}
    (hpow : 2 ^ s.k ≤ s.global) :
    clausulaEsperadaEscolhida s =
      codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) := by
  simp [clausulaEsperadaEscolhida, estadoOuPadrao, hpow]

/-- A condição usada pela máquina é equivalente à saturação da casa original. -/
theorem clausulaEsperadaTotal_of_none {s : EstadoPomboSerial}
    (hc : casaNumericaLimitada s.k s.global s.i = none) : clausulaEsperadaTotal s = none := by
  unfold clausulaEsperadaTotal
  rw [if_neg]
  intro hpow
  rw [casaNumericaLimitada_some (i := s.i) hpow] at hc
  contradiction

/-- No caso disponível, a resposta total é exatamente a cláusula ideal. -/
theorem clausulaEsperadaTotal_of_some {s : EstadoPomboSerial} {casa : List Bool}
    (hc : casaNumericaLimitada s.k s.global s.i = some casa) :
    clausulaEsperadaTotal s =
      some (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := by
  have hpow : 2 ^ s.k ≤ s.global := by
    by_contra hn
    have hmin : min (2 ^ s.k) (s.global + 1) = s.global + 1 := by
      apply min_eq_right
      omega
    simp [casaNumericaLimitada, potenciaLimitada_eq_min, hmin] at hc
  simp [clausulaEsperadaTotal, hpow]

/-- O codec distingue explicitamente saturação de uma cláusula vazia presente. -/
theorem codificaOpcaoClausula_none_ne_some_nil :
    codificaOpcaoClausula none ≠ codificaOpcaoClausula (some []) := by decide

/-- Totalização polinomial da cláusula esperada sobre todo estado serializado. -/
noncomputable def clausulaEsperadaTotal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaOpcaoClausula (clausulaEsperadaTotal s)) := by
  let D := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    disponibilidadePombo_computaEmTempoPolinomial clausulaEsperadaEscolhida_computaEmTempoPolinomial
  let DT : Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun p : Bool × List Simbolo => [if p.1 then Simbolo.um else Simbolo.zero] ++ p.2)
      (fun s : EstadoPomboSerial => (2 ^ s.k ≤ s.global, clausulaEsperadaEscolhida s)) := by
    refine
      { tm := D.tm
        inputAlphabet := D.inputAlphabet
        outputAlphabet := D.outputAlphabet
        time := D.time
        outputsFun := ?_ }
    intro s
    have h := D.outputsFun s
    by_cases hpow : 2 ^ s.k ≤ s.global <;> simp [disponibilidadePombo, hpow] at h ⊢ <;> exact h
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch DT
    posClausulaReversa_computaEmTempoPolinomial
  let C := Classical.choice C0
  let R0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let R := Classical.choice R0
  refine
    { tm := R.tm
      inputAlphabet := R.inputAlphabet
      outputAlphabet := R.outputAlphabet
      time := R.time
      outputsFun := ?_ }
  intro s
  have h := R.outputsFun s
  by_cases hpow : 2 ^ s.k ≤ s.global
  · have hr := clausulaEsperadaEscolhida_real hpow
    simpa [Function.comp_def, hpow, hr, clausulaEsperadaTotal] using h
  · simpa [Function.comp_def, hpow, clausulaEsperadaTotal, codificaOpcaoClausula] using h

end ClausulaTotalPombo

section ParComparacaoCompleto

open CLRS.Chapter34.Turing.PolyBuilder

/-- Entrada delimitada das duas fitas no caso apto; é literalmente o codec público
da presença do par, portanto `none` nunca é usado como dado interno. -/
def codificaParFitasComparacao (fitas : List Simbolo × List Simbolo) :
    List (Option Simbolo) :=
  codificaPreparacaoComparacao (some fitas)

/-- União operacional apta: preserva exatamente as duas fitas e seus delimitadores.
A cópia já verificada fornece execução, limpeza de recursos e relógio polinomial. -/
noncomputable def uneFitasComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaParFitasComparacao id
      (fun fitas : List Simbolo × List Simbolo =>
        codificaPreparacaoComparacao (some fitas)) := by
  let I := scanCopy_computableInPolyTime (Γ := Option Simbolo)
  refine
    { tm := I.tm
      inputAlphabet := I.inputAlphabet
      outputAlphabet := I.outputAlphabet
      time := I.time
      outputsFun := ?_ }
  intro fitas
  simpa [codificaParFitasComparacao] using
    I.outputsFun (codificaParFitasComparacao fitas)

end ParComparacaoCompleto

section FusaoPreparacaoPombo

open CLRS.Chapter34.Turing.PolyBuilder

/-- O nono par de frames representa o delimitador `none`; os outros oito são os
símbolos concretos.  Assim as três saídas podem compartilhar o mesmo alfabeto. -/
def opcaoSimboloClausulaPar : Option Simbolo → UnaryFrameSym × UnaryFrameSym
  | some s => simboloClausulaPar s
  | none => (.frameEnd, .frameEnd)

def opcaoSimboloClausulaDePar : UnaryFrameSym → UnaryFrameSym → Option Simbolo
  | .frameEnd, .frameEnd => none
  | a, b => some (simboloClausulaDePar a b)

@[simp] theorem opcaoSimboloClausulaDePar_par (x : Option Simbolo) :
    opcaoSimboloClausulaDePar
      (opcaoSimboloClausulaPar x).1 (opcaoSimboloClausulaPar x).2 = x := by
  cases x with
  | none => rfl
  | some s => cases s <;> rfl

/-- Os três dados necessários para a decisão local, sem decodificar a fita original. -/
abbrev EntradaFusaoPreparacao :=
  (StatusPomboSerial × Option (List (ℕ × Bool) × FormulaCrua)) × Option (List Simbolo)

def entradaFusaoPreparacao (s : EstadoPomboSerial) : EntradaFusaoPreparacao :=
  ((s.status, separaCabecaFormula s.resto), clausulaEsperadaTotal s)

def codificaEntradaFusaoPreparacao (x : EntradaFusaoPreparacao) : List (Option Simbolo) :=
  (codificaStatusPombo x.1.1).map some ++
    codificaSeparacaoCabeca x.1.2 ++ codificaOpcaoClausula x.2

/-- A fusão só produz um par no estado andando, com cabeça e casa disponíveis. -/
def fundePreparacao (x : EntradaFusaoPreparacao) :
    Option (List Simbolo × List Simbolo) :=
  match x.1.1, x.1.2, x.2 with
  | .andando, some (C, _), some esperada => some (codificaClausula C, esperada)
  | _, _, _ => none

/-- A tripla calculada pelas máquinas existentes tem exatamente a semântica da
preparação pura, inclusive nos três casos de ausência. -/
theorem fundePreparacao_entrada (s : EstadoPomboSerial) :
    fundePreparacao (entradaFusaoPreparacao s) = preparaComparacaoPombo s := by
  cases hs : s.status with
  | pronto r => simp [entradaFusaoPreparacao, fundePreparacao, preparaComparacaoPombo, hs]
  | andando =>
      cases hr : s.resto with
      | nil =>
          simp [entradaFusaoPreparacao, fundePreparacao, preparaComparacaoPombo,
            hs, hr, separaCabecaFormula]
      | cons C rest =>
          by_cases hpow : 2 ^ s.k ≤ s.global
          · simp [entradaFusaoPreparacao, fundePreparacao, preparaComparacaoPombo,
              hs, hr, separaCabecaFormula, casaNumericaLimitada_some hpow,
              clausulaEsperadaTotal, hpow]
          · have hc : casaNumericaLimitada s.k s.global s.i = none :=
              casaNumericaLimitada_none (by omega)
            simp [entradaFusaoPreparacao, fundePreparacao, preparaComparacaoPombo,
              hs, hr, separaCabecaFormula, hc, clausulaEsperadaTotal, hpow]

/-- Levantamento símbolo a símbolo do status para o alfabeto opcional. -/
def elevaStatusPomboBody : LoopBody Simbolo (Option Simbolo) where
  emit s := [some s]
  cost _ := 1
  emit_length_le_cost _ := by simp

noncomputable def projetaStatusPomboOpcional_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaStatusPombo s).map some) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaStatusPombo_computaEmTempoPolinomial
    (boundedLoop_computableInPolyTime elevaStatusPomboBody)
  let C := Classical.choice C0
  refine
    { tm := C.tm
      inputAlphabet := C.inputAlphabet
      outputAlphabet := C.outputAlphabet
      time := C.time
      outputsFun := ?_ }
  intro s
  have h := C.outputsFun s
  have hmap : (projetaStatusPombo s).flatMap elevaStatusPomboBody.emit =
      (projetaStatusPombo s).map some := by
    induction projetaStatusPombo s with
    | nil => rfl
    | cons a w ih =>
        change some a :: w.flatMap elevaStatusPomboBody.emit = some a :: w.map some
        rw [ih]
  simp only [Function.comp_apply, id_eq] at h
  rw [hmap] at h
  exact h

/-- Concatenação de status, cabeça/cauda e cláusula esperada total sobre a mesma entrada
serializada, com saída no codec `codificaEntradaFusaoPreparacao`. -/
noncomputable def entradaFusaoPreparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaEntradaFusaoPreparacao
      entradaFusaoPreparacao := by
  let SH := fixedPairSameInputConcat_computableInPolyTime
    opcaoSimboloClausulaPar opcaoSimboloClausulaDePar opcaoSimboloClausulaDePar_par
    projetaStatusPomboOpcional_computaEmTempoPolinomial
    separaCabecaFormulaDeEstado_computaEmTempoPolinomial
  let SHE := fixedPairSameInputConcat_computableInPolyTime
    opcaoSimboloClausulaPar opcaoSimboloClausulaDePar opcaoSimboloClausulaDePar_par
    SH clausulaEsperadaTotal_computaEmTempoPolinomial
  refine
    { tm := SHE.tm
      inputAlphabet := SHE.inputAlphabet
      outputAlphabet := SHE.outputAlphabet
      time := SHE.time
      outputsFun := ?_ }
  intro s
  have h := SHE.outputsFun s
  simpa [entradaFusaoPreparacao, codificaEntradaFusaoPreparacao,
    cabecaCaudaFormulaDeEstado, projetaStatusPombo, List.append_assoc] using h

open StateTransition

/-- Controle da fusão das três fitas já preparadas.  A cabeça e a cláusula
esperada ficam em recursos auxiliares até que a presença das duas esteja
confirmada; assim nenhum prefixo precisa ser apagado da saída. -/
inductive FusaoPreparacaoLabel : Type
  | statusZero | statusUm
  | inicioCabeca | leCabeca | guardaCabeca (s : Simbolo)
  | drenaCauda
  | inicioEsperada | posPrimeiroNoneEsperada
  | leEsperada | guardaEsperada (s : Simbolo) | fechaEsperada
  | restauraCabeca | emiteCabeca | emiteCabecaSimbolo (s : Option Simbolo)
  | marcaCabeca
  | restauraEsperada | emiteEsperada | emiteEsperadaSimbolo (s : Option Simbolo)
  | marcaEsperada
  | drenaRejeicao | limpaCabecaAusencia | emiteAusencia
  | fim | invalido
  deriving DecidableEq, Fintype

/-- A saída nasce reversa.  No ramo apto, a ordem das emissões é cabeça,
separador, cláusula esperada e separador final. -/
def fusaoPreparacaoProgram : Program (Option Simbolo) (Option Simbolo) where
  Label := FusaoPreparacaoLabel
  main := .statusZero
  op
    | .statusZero => .popInput .invalido fun
        | some .um => .statusUm
        | _ => .drenaRejeicao
    | .statusUm => .popInput .invalido fun
        | some .um => .inicioCabeca
        | _ => .drenaRejeicao
    | .inicioCabeca => .popInput .invalido fun
        | some s => .guardaCabeca s
        | none => .drenaRejeicao
    | .leCabeca => .popInput .invalido fun
        | some s => .guardaCabeca s
        | none => .drenaCauda
    | .guardaCabeca s => .pushWork₁ (some s) .leCabeca
    | .drenaCauda => .popInput .invalido fun
        | some _ => .drenaCauda
        | none => .inicioEsperada
    | .inicioEsperada => .popInput .invalido fun
        | some s => .guardaEsperada s
        | none => .posPrimeiroNoneEsperada
    | .posPrimeiroNoneEsperada => .popInput .limpaCabecaAusencia fun
        | none => .restauraCabeca
        | some _ => .invalido
    | .leEsperada => .popInput .invalido fun
        | some s => .guardaEsperada s
        | none => .fechaEsperada
    | .guardaEsperada s => .pushWork₂ (some s) .leEsperada
    | .fechaEsperada => .popInput .invalido fun
        | none => .restauraCabeca
        | some _ => .invalido
    | .restauraCabeca => .moveWork₁Input .emiteCabeca (fun _ => .restauraCabeca)
    | .emiteCabeca => .popInput .marcaCabeca (fun s => .emiteCabecaSimbolo s)
    | .emiteCabecaSimbolo s => .pushOutput s .emiteCabeca
    | .marcaCabeca => .pushOutput none .restauraEsperada
    | .restauraEsperada => .moveWork₂Input .emiteEsperada (fun _ => .restauraEsperada)
    | .emiteEsperada => .popInput .marcaEsperada (fun s => .emiteEsperadaSimbolo s)
    | .emiteEsperadaSimbolo s => .pushOutput s .emiteEsperada
    | .marcaEsperada => .pushOutput none .fim
    | .drenaRejeicao => .popInput .emiteAusencia (fun _ => .drenaRejeicao)
    | .limpaCabecaAusencia => .popWork₁ .emiteAusencia (fun _ => .limpaCabecaAusencia)
    | .emiteAusencia => .pushOutput none .fim
    | .fim => .halt
    | .invalido => .halt

/-- Configuração explícita da fusão; as duas fitas de trabalho guardam as duas
palavras até a decisão de presença. -/
def fusaoPreparacaoCfg (rotulo : FusaoPreparacaoLabel)
    (entrada saida trabalho₁ trabalho₂ : List (Option Simbolo))
    (buffer₁ buffer₂ : Option (Option Simbolo) := none) :
    BuilderCfg fusaoPreparacaoProgram :=
  { initialCfg fusaoPreparacaoProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }

private theorem fusaoPreparacao_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Drenagem de uma rejeição antes de qualquer alocação auxiliar. -/
private theorem fusaoPreparacao_drenaRejeicao_eval
    (entrada : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[entrada.length + 1]
      (some (fusaoPreparacaoCfg .drenaRejeicao entrada [] [] [] buffer)) =
      some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
          (some (fusaoPreparacaoCfg .drenaRejeicao (a :: entrada) [] [] [] buffer)) =
          some (fusaoPreparacaoCfg .drenaRejeicao entrada [] [] [] (some a)) := by rfl
      exact fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h1 (ih (some a))

/-- Rejeição completa, inclusive emissão de `[none]` e parada limpa. -/
private theorem fusaoPreparacao_rejeicao_halt_eval
    (entrada : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[entrada.length + 3]
      (some (fusaoPreparacaoCfg .drenaRejeicao entrada [] [] [] buffer)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := by
  have hD := fusaoPreparacao_drenaRejeicao_eval entrada buffer
  have hE : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
      (some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none)) =
      some (fusaoPreparacaoCfg .fim [] [none] [] [] none) := by rfl
  have hZ : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
      (some (fusaoPreparacaoCfg .fim [] [none] [] [] none)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := by rfl
  have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
    (fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram)) hD hE) hZ
  have hclock : 1 + (1 + (entrada.length + 1)) = entrada.length + 3 := by omega
  rw [hclock] at h
  exact h

/-- Limpeza da cabeça guardada quando a cláusula esperada está ausente. -/
private theorem fusaoPreparacao_limpaCabeca_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none) := by
  induction trabalho generalizing buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show trabalho.length + 1 + 1 =
        (trabalho.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
          (some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] (a :: trabalho) [] buffer)) =
          some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] (some a)) := by rfl
      exact fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h1 (ih (some a))

/-- Saturação: a cabeça é descartada e nunca reaparece como fita padrão. -/
private theorem fusaoPreparacao_ausenciaComCabeca_halt_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 3]
      (some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] buffer)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := by
  have hD := fusaoPreparacao_limpaCabeca_eval trabalho buffer
  have hE : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
      (some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none)) =
      some (fusaoPreparacaoCfg .fim [] [none] [] [] none) := by rfl
  have hZ : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
      (some (fusaoPreparacaoCfg .fim [] [none] [] [] none)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := by rfl
  have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
    (fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram)) hD hE) hZ
  have hclock : 1 + (1 + (trabalho.length + 1)) = trabalho.length + 3 := by omega
  rw [hclock] at h
  exact h

/-- Guarda a cabeça até o primeiro delimitador, sem emitir qualquer prefixo. -/
private theorem fusaoPreparacao_cabeca_eval (atual : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * atual.length + 1]
      (some (fusaoPreparacaoCfg .leCabeca
        (atual.map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        ((atual.map some).reverse ++ trabalho) [] (some none)) := by
  induction atual generalizing trabalho buffer with
  | nil =>
      simp [fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp, flip]
  | cons a atual ih =>
      rw [List.length_cons, show 2 * (atual.length + 1) + 1 =
        (2 * atual.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
          (some (fusaoPreparacaoCfg .leCabeca
            ((a :: atual).map some ++ none :: rest) [] trabalho [] buffer)) =
          some (fusaoPreparacaoCfg .leCabeca
            (atual.map some ++ none :: rest) [] (some a :: trabalho) []
            (some (some a))) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h2 (ih (some a :: trabalho) (some (some a)))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Início de uma cabeça concretamente não vazia; depois do primeiro símbolo o
estado de continuação interpreta o `none` seguinte como delimitador. -/
private theorem fusaoPreparacao_cabecaInicial_eval (a : Simbolo)
    (atual : List Simbolo) (rest trabalho : List (Option Simbolo))
    (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * (atual.length + 1) + 1]
      (some (fusaoPreparacaoCfg .inicioCabeca
        ((some a :: atual.map some) ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        ((some a :: atual.map some).reverse ++ trabalho) [] (some none)) := by
  rw [show 2 * (atual.length + 1) + 1 = (2 * atual.length + 1) + 2 by omega]
  have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
      (some (fusaoPreparacaoCfg .inicioCabeca
        ((some a :: atual.map some) ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .leCabeca (atual.map some ++ none :: rest)
        [] (some a :: trabalho) [] (some (some a))) := by rfl
  have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
    h2 (fusaoPreparacao_cabeca_eval atual rest (some a :: trabalho) (some (some a)))
  simpa [List.reverse_cons, List.append_assoc] using h

/-- Versão usada pela fusão: toda cláusula codificada termina em `fimC`, mesmo
quando seu corpo de literais é vazio. -/
private theorem fusaoPreparacao_cabecaCodificada_eval (corpo : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * (corpo.length + 1) + 1]
      (some (fusaoPreparacaoCfg .inicioCabeca
        ((corpo ++ [Simbolo.fimC]).map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        (((corpo ++ [Simbolo.fimC]).map some).reverse ++ trabalho) [] (some none)) := by
  cases corpo with
  | nil =>
      simp [fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp, flip,
        Function.iterate_succ_apply]
  | cons a corpo =>
      simpa [List.map_append, List.reverse_append, List.append_assoc] using
        (fusaoPreparacao_cabecaInicial_eval a (corpo ++ [Simbolo.fimC]) rest trabalho buffer)

/-- Drena toda a cauda da fórmula e para exatamente no início da opção. -/
private theorem fusaoPreparacao_cauda_eval (cauda : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[cauda.length + 1]
      (some (fusaoPreparacaoCfg .drenaCauda
        (cauda.map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .inicioEsperada rest [] trabalho [] (some none)) := by
  induction cauda generalizing buffer with
  | nil => rfl
  | cons a cauda ih =>
      rw [List.length_cons, show cauda.length + 1 + 1 =
        (cauda.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
          (some (fusaoPreparacaoCfg .drenaCauda
            ((a :: cauda).map some ++ none :: rest) [] trabalho [] buffer)) =
          some (fusaoPreparacaoCfg .drenaCauda
            (cauda.map some ++ none :: rest) [] trabalho [] (some (some a))) := by rfl
      exact fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h1 (ih (some (some a)))

/-- Lê o sufixo de uma cláusula presente depois do primeiro símbolo. -/
private theorem fusaoPreparacao_esperadaCauda_eval (esperada : List Simbolo)
    (trabalho₁ trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * esperada.length + 2]
      (some (fusaoPreparacaoCfg .leEsperada
        (esperada.map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .restauraCabeca [] [] trabalho₁
        ((esperada.map some).reverse ++ trabalho₂) (some none)) := by
  induction esperada generalizing trabalho₂ buffer with
  | nil => rfl
  | cons a esperada ih =>
      rw [List.length_cons, show 2 * (esperada.length + 1) + 2 =
        (2 * esperada.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
          (some (fusaoPreparacaoCfg .leEsperada
            ((a :: esperada).map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
          some (fusaoPreparacaoCfg .leEsperada
            (esperada.map some ++ [none, none]) [] trabalho₁ (some a :: trabalho₂)
            (some (some a))) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h2 (ih (some a :: trabalho₂) (some (some a)))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Lê qualquer cláusula presente, inclusive a palavra vazia `[none,none]`. -/
private theorem fusaoPreparacao_esperadaSome_eval (esperada : List Simbolo)
    (trabalho₁ trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * esperada.length + 2]
      (some (fusaoPreparacaoCfg .inicioEsperada
        (esperada.map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .restauraCabeca [] [] trabalho₁
        ((esperada.map some).reverse ++ trabalho₂) (some none)) := by
  cases esperada with
  | nil => rfl
  | cons a esperada =>
      rw [List.length_cons, show 2 * (esperada.length + 1) + 2 =
        (2 * esperada.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
          (some (fusaoPreparacaoCfg .inicioEsperada
            ((a :: esperada).map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
          some (fusaoPreparacaoCfg .leEsperada
            (esperada.map some ++ [none, none]) [] trabalho₁ (some a :: trabalho₂)
            (some (some a))) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h2 (fusaoPreparacao_esperadaCauda_eval esperada trabalho₁
          (some a :: trabalho₂) (some (some a)))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Um único `none`, seguido do fim da entrada, significa saturação. -/
private theorem fusaoPreparacao_esperadaNone_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2]
      (some (fusaoPreparacaoCfg .inicioEsperada [none] [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] none) := by
  rfl

/-- Restaura a cabeça na ordem original e esvazia `work₁`. -/
private theorem fusaoPreparacao_restauraCabeca_eval
    (trabalho entrada trabalho₂ : List (Option Simbolo))
    (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .restauraCabeca entrada [] trabalho trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .emiteCabeca (trabalho.reverse ++ entrada) [] []
        trabalho₂ none) := by
  induction trabalho generalizing entrada buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show trabalho.length + 1 + 1 =
        (trabalho.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
          (some (fusaoPreparacaoCfg .restauraCabeca entrada [] (a :: trabalho)
            trabalho₂ buffer)) =
          some (fusaoPreparacaoCfg .restauraCabeca (a :: entrada) [] trabalho
            trabalho₂ (some a)) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h1 (ih (a :: entrada) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Emite a cabeça na ordem de leitura, portanto reversa na pilha de saída. -/
private theorem fusaoPreparacao_emiteCabeca_eval
    (entrada saida trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * entrada.length + 1]
      (some (fusaoPreparacaoCfg .emiteCabeca entrada saida [] trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .marcaCabeca [] (entrada.reverse ++ saida) []
        trabalho₂ none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
          (some (fusaoPreparacaoCfg .emiteCabeca (a :: entrada) saida [] trabalho₂ buffer)) =
          some (fusaoPreparacaoCfg .emiteCabeca entrada (a :: saida) [] trabalho₂
            (some a)) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Restaura a cláusula esperada e esvazia `work₂`. -/
private theorem fusaoPreparacao_restauraEsperada_eval
    (trabalho entrada saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .restauraEsperada entrada saida [] trabalho none buffer)) =
      some (fusaoPreparacaoCfg .emiteEsperada (trabalho.reverse ++ entrada) saida [] []
        none none) := by
  induction trabalho generalizing entrada buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show trabalho.length + 1 + 1 =
        (trabalho.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
          (some (fusaoPreparacaoCfg .restauraEsperada entrada saida [] (a :: trabalho)
            none buffer)) =
          some (fusaoPreparacaoCfg .restauraEsperada (a :: entrada) saida [] trabalho
            none (some a)) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h1 (ih (a :: entrada) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Emite a cláusula esperada depois do separador já colocado na saída. -/
private theorem fusaoPreparacao_emiteEsperada_eval
    (entrada saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * entrada.length + 1]
      (some (fusaoPreparacaoCfg .emiteEsperada entrada saida [] [] buffer none)) =
      some (fusaoPreparacaoCfg .marcaEsperada [] (entrada.reverse ++ saida) [] []
        none none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
          (some (fusaoPreparacaoCfg .emiteEsperada (a :: entrada) saida [] [] buffer none)) =
          some (fusaoPreparacaoCfg .emiteEsperada entrada (a :: saida) [] []
            (some a) none) := by rfl
      have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Relógio exato da máquina reversa sobre cada uma das quatro formas semânticas. -/
def fundePreparacaoReversaSteps (x : EntradaFusaoPreparacao) : ℕ :=
  match x.1.1, x.1.2, x.2 with
  | .andando, some (C, resto), some esperada =>
      5 * (codificaClausula C).length + (codificaSoFormula resto).length +
        5 * esperada.length + 13
  | .andando, some (C, resto), none =>
      3 * (codificaClausula C).length + (codificaSoFormula resto).length + 9
  | _, _, _ => (codificaEntradaFusaoPreparacao x).length + 3

/-- Execução completa da fusão, com distinção explícita entre ausência e cláusula
vazia presente e com todos os recursos auxiliares limpos no `halt`. -/
def fundePreparacaoReversa_run (x : EntradaFusaoPreparacao) :
    EvalsToInTime (step fusaoPreparacaoProgram)
      (initialCfg fusaoPreparacaoProgram (codificaEntradaFusaoPreparacao x))
      (some (haltCfg fusaoPreparacaoProgram
        (codificaPreparacaoComparacao (fundePreparacao x)).reverse))
      (fundePreparacaoReversaSteps x) := by
  rcases x with ⟨⟨status, cabeca⟩, esperada⟩
  cases status with
  | pronto r =>
      cases r with
      | none =>
          let R := codificaSeparacaoCabeca cabeca ++ codificaOpcaoClausula esperada
          have hI : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
              (some (initialCfg fusaoPreparacaoProgram
                (codificaEntradaFusaoPreparacao
                  (((StatusPomboSerial.pronto none, cabeca), esperada))))) =
              some (fusaoPreparacaoCfg .drenaRejeicao R [] [] []
                (some (some Simbolo.zero))) := by
            simp [R, codificaEntradaFusaoPreparacao, codificaStatusPombo,
              fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp,
              flip, Function.iterate_succ_apply]
          have hD := fusaoPreparacao_rejeicao_halt_eval R (some (some Simbolo.zero))
          have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram)) hI hD
          refine ⟨⟨fundePreparacaoReversaSteps
            (((StatusPomboSerial.pronto none, cabeca), esperada)), ?_⟩, le_rfl⟩
          convert h using 1 <;>
            simp [fundePreparacaoReversaSteps, fundePreparacao,
              codificaPreparacaoComparacao, codificaEntradaFusaoPreparacao,
              codificaStatusPombo, R, List.length_append]
      | some b =>
          let R := codificaSeparacaoCabeca cabeca ++ codificaOpcaoClausula esperada
          let segundo : Simbolo := if b then .litT else .litF
          have hI : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
              (some (initialCfg fusaoPreparacaoProgram
                (codificaEntradaFusaoPreparacao
                  (((StatusPomboSerial.pronto (some b), cabeca), esperada))))) =
              some (fusaoPreparacaoCfg .drenaRejeicao (some segundo :: R)
                [] [] [] (some (some Simbolo.zero))) := by
            cases b <;>
              simp [R, segundo, codificaEntradaFusaoPreparacao, codificaStatusPombo,
                fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp, flip]
          have hD := fusaoPreparacao_rejeicao_halt_eval (some segundo :: R)
            (some (some Simbolo.zero))
          have h := fusaoPreparacao_compor
            (flip Option.bind (step fusaoPreparacaoProgram)) hI hD
          refine ⟨⟨fundePreparacaoReversaSteps
            (((StatusPomboSerial.pronto (some b), cabeca), esperada)), ?_⟩, le_rfl⟩
          cases b <;>
            convert h using 1 <;>
            simp [fundePreparacaoReversaSteps, fundePreparacao,
              codificaPreparacaoComparacao, codificaEntradaFusaoPreparacao,
              codificaStatusPombo, R, segundo, List.length_append]
  | andando =>
      cases cabeca with
      | none =>
          let R := codificaOpcaoClausula esperada
          have hI : (flip Option.bind (step fusaoPreparacaoProgram))^[3]
              (some (initialCfg fusaoPreparacaoProgram
                (codificaEntradaFusaoPreparacao
                  (((StatusPomboSerial.andando, none), esperada))))) =
              some (fusaoPreparacaoCfg .drenaRejeicao R [] [] [] (some none)) := by
            simp [R, codificaEntradaFusaoPreparacao, codificaStatusPombo,
              codificaSeparacaoCabeca, fusaoPreparacaoCfg, fusaoPreparacaoProgram,
              initialCfg, step, stepOp, flip, Function.iterate_succ_apply]
          have hD := fusaoPreparacao_rejeicao_halt_eval R (some none)
          have h := fusaoPreparacao_compor (flip Option.bind (step fusaoPreparacaoProgram)) hI hD
          refine ⟨⟨fundePreparacaoReversaSteps
            (((StatusPomboSerial.andando, none), esperada)), ?_⟩, le_rfl⟩
          convert h using 1 <;>
            simp [fundePreparacaoReversaSteps, fundePreparacao,
              codificaPreparacaoComparacao, codificaEntradaFusaoPreparacao,
              codificaStatusPombo, codificaSeparacaoCabeca, R]
      | some par =>
          rcases par with ⟨C, resto⟩
          cases esperada with
          | none =>
              have hI : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
                  (some (initialCfg fusaoPreparacaoProgram
                    (codificaEntradaFusaoPreparacao
                      (((StatusPomboSerial.andando, some (C, resto)), none))))) =
                  some (fusaoPreparacaoCfg .inicioCabeca
                    ((codificaClausula C).map some ++ none ::
                      ((codificaSoFormula resto).map some ++ none :: [none]))
                    [] [] [] (some (some Simbolo.um))) := by
                simp [codificaEntradaFusaoPreparacao, codificaStatusPombo,
                  codificaSeparacaoCabeca, codificaOpcaoClausula,
                  fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp,
                  flip, Function.iterate_succ_apply, List.append_assoc]
              have hH : (flip Option.bind (step fusaoPreparacaoProgram))^[
                  2 * (codificaClausula C).length + 1]
                  (some (fusaoPreparacaoCfg .inicioCabeca
                    ((codificaClausula C).map some ++ none ::
                      ((codificaSoFormula resto).map some ++ none :: [none]))
                    [] [] [] (some (some Simbolo.um)))) =
                  some (fusaoPreparacaoCfg .drenaCauda
                    ((codificaSoFormula resto).map some ++ none :: [none]) []
                    ((codificaClausula C).map some).reverse [] (some none)) := by
                simpa [codificaClausula, List.length_append, List.map_append] using
                  (fusaoPreparacao_cabecaCodificada_eval (C.flatMap codificaLiteral)
                    ((codificaSoFormula resto).map some ++ none :: [none]) []
                    (some (some Simbolo.um)))
              have hT := fusaoPreparacao_cauda_eval (codificaSoFormula resto)
                [none] ((codificaClausula C).map some).reverse (some none)
              have hN := fusaoPreparacao_esperadaNone_eval
                ((codificaClausula C).map some).reverse (some none)
              have hD := fusaoPreparacao_ausenciaComCabeca_halt_eval
                ((codificaClausula C).map some).reverse none
              have h01 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) hI hH
              have h02 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h01 hT
              have h03 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h02 hN
              have h := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h03 hD
              have hclock :
                  ((codificaClausula C).map some).reverse.length + 3 +
                    (2 + ((codificaSoFormula resto).length + 1 +
                      (2 * (codificaClausula C).length + 1 + 2))) =
                  fundePreparacaoReversaSteps
                    (((StatusPomboSerial.andando, some (C, resto)), none)) := by
                simp only [fundePreparacaoReversaSteps, List.length_reverse,
                  List.length_map]
                omega
              rw [hclock] at h
              refine ⟨⟨fundePreparacaoReversaSteps
                (((StatusPomboSerial.andando, some (C, resto)), none)), ?_⟩, le_rfl⟩
              simpa [fundePreparacao, codificaPreparacaoComparacao] using h
          | some esperada =>
              have hI : (flip Option.bind (step fusaoPreparacaoProgram))^[2]
                  (some (initialCfg fusaoPreparacaoProgram
                    (codificaEntradaFusaoPreparacao
                      (((StatusPomboSerial.andando, some (C, resto)), some esperada))))) =
                  some (fusaoPreparacaoCfg .inicioCabeca
                    ((codificaClausula C).map some ++ none ::
                      ((codificaSoFormula resto).map some ++ none ::
                        (esperada.map some ++ [none, none]))) [] [] []
                    (some (some Simbolo.um))) := by
                simp [codificaEntradaFusaoPreparacao, codificaStatusPombo,
                  codificaSeparacaoCabeca, codificaOpcaoClausula,
                  fusaoPreparacaoCfg, fusaoPreparacaoProgram, initialCfg, step, stepOp,
                  flip, Function.iterate_succ_apply, List.append_assoc]
              have hH : (flip Option.bind (step fusaoPreparacaoProgram))^[
                  2 * (codificaClausula C).length + 1]
                  (some (fusaoPreparacaoCfg .inicioCabeca
                    ((codificaClausula C).map some ++ none ::
                      ((codificaSoFormula resto).map some ++ none ::
                        (esperada.map some ++ [none, none])))
                    [] [] [] (some (some Simbolo.um)))) =
                  some (fusaoPreparacaoCfg .drenaCauda
                    ((codificaSoFormula resto).map some ++ none ::
                      (esperada.map some ++ [none, none])) []
                    ((codificaClausula C).map some).reverse [] (some none)) := by
                simpa [codificaClausula, List.length_append, List.map_append] using
                  (fusaoPreparacao_cabecaCodificada_eval (C.flatMap codificaLiteral)
                    ((codificaSoFormula resto).map some ++ none ::
                      (esperada.map some ++ [none, none])) [] (some (some Simbolo.um)))
              have hT := fusaoPreparacao_cauda_eval (codificaSoFormula resto)
                (esperada.map some ++ [none, none])
                ((codificaClausula C).map some).reverse (some none)
              have hE := fusaoPreparacao_esperadaSome_eval esperada
                ((codificaClausula C).map some).reverse [] (some none)
              simp only [List.append_nil] at hE
              have hR := fusaoPreparacao_restauraCabeca_eval
                ((codificaClausula C).map some).reverse []
                (esperada.map some).reverse (some none)
              simp only [List.reverse_reverse, List.append_nil] at hR
              have hC := fusaoPreparacao_emiteCabeca_eval
                ((codificaClausula C).map some) [] (esperada.map some).reverse none
              simp only [List.append_nil] at hC
              have hM : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
                  (some (fusaoPreparacaoCfg .marcaCabeca []
                    ((codificaClausula C).map some).reverse []
                    (esperada.map some).reverse none)) =
                  some (fusaoPreparacaoCfg .restauraEsperada []
                    (none :: ((codificaClausula C).map some).reverse) []
                    (esperada.map some).reverse none none) := by rfl
              have hRE := fusaoPreparacao_restauraEsperada_eval
                (esperada.map some).reverse []
                (none :: ((codificaClausula C).map some).reverse) none
              simp only [List.reverse_reverse, List.append_nil] at hRE
              have hCE := fusaoPreparacao_emiteEsperada_eval (esperada.map some)
                (none :: ((codificaClausula C).map some).reverse) none
              have hME : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
                  (some (fusaoPreparacaoCfg .marcaEsperada []
                    ((esperada.map some).reverse ++
                      none :: ((codificaClausula C).map some).reverse) [] [] none none)) =
                  some (fusaoPreparacaoCfg .fim []
                    (none :: ((esperada.map some).reverse ++
                      none :: ((codificaClausula C).map some).reverse)) [] [] none none) := by rfl
              have hZ : (flip Option.bind (step fusaoPreparacaoProgram))^[1]
                  (some (fusaoPreparacaoCfg .fim []
                    (none :: ((esperada.map some).reverse ++
                      none :: ((codificaClausula C).map some).reverse)) [] [] none none)) =
                  some (haltCfg fusaoPreparacaoProgram
                    (none :: ((esperada.map some).reverse ++
                      none :: ((codificaClausula C).map some).reverse))) := by rfl
              have h01 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) hI hH
              have h02 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h01 hT
              have h03 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h02 hE
              have h04 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h03 hR
              have h05 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h04 hC
              have h06 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h05 hM
              have h07 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h06 hRE
              have h08 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h07 hCE
              have h09 := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h08 hME
              have h := fusaoPreparacao_compor
                (flip Option.bind (step fusaoPreparacaoProgram)) h09 hZ
              have hclock :
                  1 + (1 + (2 * (esperada.map some).length + 1 +
                    ((esperada.map some).reverse.length + 1 +
                      (1 + (2 * ((codificaClausula C).map some).length + 1 +
                        (((codificaClausula C).map some).reverse.length + 1 +
                          (2 * esperada.length + 2 +
                            ((codificaSoFormula resto).length + 1 +
                              (2 * (codificaClausula C).length + 1 + 2))))))))) =
                  fundePreparacaoReversaSteps
                    (((StatusPomboSerial.andando, some (C, resto)), some esperada)) := by
                simp only [fundePreparacaoReversaSteps, List.length_reverse,
                  List.length_map]
                omega
              rw [hclock] at h
              refine ⟨⟨fundePreparacaoReversaSteps
                (((StatusPomboSerial.andando, some (C, resto)), some esperada)), ?_⟩, le_rfl⟩
              simpa [fundePreparacao, codificaPreparacaoComparacao,
                List.reverse_append, List.append_assoc] using h

/-- Cota linear uniforme; em particular, a saturação não esconde custo não
contabilizado na limpeza da cabeça. -/
theorem fundePreparacaoReversaSteps_le (x : EntradaFusaoPreparacao) :
    fundePreparacaoReversaSteps x ≤
      5 * (codificaEntradaFusaoPreparacao x).length + 13 := by
  rcases x with ⟨⟨status, cabeca⟩, esperada⟩
  cases status with
  | pronto r =>
      cases r with
      | none =>
          simp [fundePreparacaoReversaSteps, codificaEntradaFusaoPreparacao,
            codificaStatusPombo, List.length_append]
          omega
      | some b =>
          cases b <;>
            simp [fundePreparacaoReversaSteps, codificaEntradaFusaoPreparacao,
              codificaStatusPombo, List.length_append] <;> omega
  | andando =>
      cases cabeca with
      | none =>
          simp [fundePreparacaoReversaSteps, codificaEntradaFusaoPreparacao,
            codificaStatusPombo, codificaSeparacaoCabeca]
          omega
      | some par =>
          rcases par with ⟨C, resto⟩
          cases esperada <;>
            simp [fundePreparacaoReversaSteps, codificaEntradaFusaoPreparacao,
              codificaStatusPombo, codificaSeparacaoCabeca, codificaOpcaoClausula,
              List.length_append] <;> omega

/-- Controlador TM2 polinomial da fusão, antes da reversão da palavra de saída. -/
noncomputable def fundePreparacaoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaFusaoPreparacao id
      (fun x => (codificaPreparacaoComparacao (fundePreparacao x)).reverse) := by
  let tempo : Polynomial ℕ := 5 * Polynomial.X + 13
  refine
    { tm := compile fusaoPreparacaoProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro x
  have h := compile_evalsToInTime fusaoPreparacaoProgram (fundePreparacaoReversa_run x)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile fusaoPreparacaoProgram)
      (codificaEntradaFusaoPreparacao x)
      (some (codificaPreparacaoComparacao (fundePreparacao x)).reverse)
      (fundePreparacaoReversaSteps x) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using fundePreparacaoReversaSteps_le x

/-- Fusão tipada no codec canônico, já na ordem pública. -/
noncomputable def fundePreparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaFusaoPreparacao id
      (fun x => codificaPreparacaoComparacao (fundePreparacao x)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    fundePreparacaoReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro x
  have h := M.outputsFun x
  simpa [Function.comp_def] using h

/-- TM2 de tempo polinomial de `codificaPomboSerial s` a
`codificaPreparacaoComparacao (preparaComparacaoPombo s)`: a composição da entrada da fusão com a
fusão. -/
noncomputable def preparaComparacaoPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      saidaPreparacaoComparacaoPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaFusaoPreparacao_computaEmTempoPolinomial
    fundePreparacao_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, saidaPreparacaoComparacaoPombo,
    fundePreparacao_entrada] using h

end FusaoPreparacaoPombo

section BitComparacaoPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- A ausência de preparação é um bit falso, nunca a igualdade vazia. -/
def decidePreparacaoComparacao : Option (List Simbolo × List Simbolo) → Bool
  | none => false
  | some p => decide (p.1 = p.2)

/-- O bit da comparação no estado `s`: a igualdade das duas palavras de `preparaComparacaoPombo s`, e
`false` na ausência. -/
def bitComparacaoPombo (s : EstadoPomboSerial) : Bool :=
  decidePreparacaoComparacao (preparaComparacaoPombo s)

/-- Entrada tipada do comparador; o par distinguível `[zero],[]` é usado só na
ausência e tem comparação falsa. -/
def parComparacaoPreparacao : Option (List Simbolo × List Simbolo) →
    List Simbolo × List Simbolo
  | none => ([Simbolo.zero], [])
  | some p => p

/-- Controle da adaptadora entre o codec da opção e o codec do comparador. -/
inductive AdaptaComparacaoLabel : Type
  | inicio | aposPrimeiroNone
  | emiteXs (s : Simbolo) | xs | separador
  | separadorXsVazio (s : Simbolo) | emitePrimeiroYs (s : Simbolo)
  | ys | emiteYs (s : Simbolo)
  | ausenciaZero | ausenciaNone | vazioVazio
  | limpaFinal | fim | invalido
  deriving DecidableEq, Fintype

/-- No caso presente, copia os dois blocos e o separador, mas não o delimitador
final.  Os três primeiros estados distinguem ausência, `some([],[])` e
`some([],y::ys)` sem confundir o primeiro `none` com uma fita vazia presente. -/
def adaptaComparacaoProgram : Program (Option Simbolo) (Option Simbolo) where
  Label := AdaptaComparacaoLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | some s => .emiteXs s
        | none => .aposPrimeiroNone
    | .aposPrimeiroNone => .popInput .ausenciaZero fun
        | some s => .separadorXsVazio s
        | none => .vazioVazio
    | .emiteXs s => .pushOutput (some s) .xs
    | .xs => .popInput .invalido fun
        | some s => .emiteXs s
        | none => .separador
    | .separador => .pushOutput none .ys
    | .separadorXsVazio s => .pushOutput none (.emitePrimeiroYs s)
    | .emitePrimeiroYs s => .pushOutput (some s) .ys
    | .ys => .popInput .invalido fun
        | some s => .emiteYs s
        | none => .limpaFinal
    | .emiteYs s => .pushOutput (some s) .ys
    | .ausenciaZero => .pushOutput (some Simbolo.zero) .ausenciaNone
    | .ausenciaNone => .pushOutput none .fim
    | .vazioVazio => .pushOutput none .limpaFinal
    | .limpaFinal => .popInput .fim (fun _ => .invalido)
    | .fim => .halt
    | .invalido => .halt

/-- Configuração sem recursos auxiliares; apenas a pilha de saída é relevante. -/
def adaptaComparacaoCfg (rotulo : AdaptaComparacaoLabel)
    (entrada saida : List (Option Simbolo))
    (buffer : Option (Option Simbolo) := none) : BuilderCfg adaptaComparacaoProgram :=
  { initialCfg adaptaComparacaoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem adaptaComparacao_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Continuação da primeira fita, incluindo a emissão do separador. -/
private theorem adaptaComparacao_xs_eval (xs : List Simbolo)
    (rest saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2 * xs.length + 2]
      (some (adaptaComparacaoCfg .xs (xs.map some ++ none :: rest) saida buffer)) =
      some (adaptaComparacaoCfg .ys rest
        (none :: (xs.map some).reverse ++ saida) (some none)) := by
  induction xs generalizing saida buffer with
  | nil => rfl
  | cons a xs ih =>
      rw [List.length_cons, show 2 * (xs.length + 1) + 2 =
        (2 * xs.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step adaptaComparacaoProgram))^[2]
          (some (adaptaComparacaoCfg .xs
            ((a :: xs).map some ++ none :: rest) saida buffer)) =
          some (adaptaComparacaoCfg .xs (xs.map some ++ none :: rest)
            (some a :: saida) (some (some a))) := by rfl
      have h := adaptaComparacao_compor (flip Option.bind (step adaptaComparacaoProgram))
        h2 (ih (some a :: saida) (some (some a)))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Segunda fita: o `none` final é consumido, mas não copiado. -/
private theorem adaptaComparacao_ys_eval (ys : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2 * ys.length + 1]
      (some (adaptaComparacaoCfg .ys (ys.map some ++ [none]) saida buffer)) =
      some (adaptaComparacaoCfg .limpaFinal []
        ((ys.map some).reverse ++ saida) (some none)) := by
  induction ys generalizing saida buffer with
  | nil => rfl
  | cons a ys ih =>
      rw [List.length_cons, show 2 * (ys.length + 1) + 1 =
        (2 * ys.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step adaptaComparacaoProgram))^[2]
          (some (adaptaComparacaoCfg .ys ((a :: ys).map some ++ [none]) saida buffer)) =
          some (adaptaComparacaoCfg .ys (ys.map some ++ [none])
            (some a :: saida) (some (some a))) := by rfl
      have h := adaptaComparacao_compor (flip Option.bind (step adaptaComparacaoProgram))
        h2 (ih (some a :: saida) (some (some a)))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- A leitura do fim da entrada limpa o buffer antes da parada. -/
private theorem adaptaComparacao_limpaFinal_eval (saida : List (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2]
      (some (adaptaComparacaoCfg .limpaFinal [] saida (some none))) =
      some (haltCfg adaptaComparacaoProgram saida) := by
  rfl

/-- Relógio exato da adaptadora antes da reversão da saída. -/
def adaptaComparacaoReversaSteps : Option (List Simbolo × List Simbolo) → ℕ
  | none => 5
  | some (xs, ys) => 2 * xs.length + 2 * ys.length + 5

/-- Execução total da adaptadora, incluindo todos os casos de fita vazia. -/
def adaptaComparacaoReversa_run (r : Option (List Simbolo × List Simbolo)) :
    EvalsToInTime (step adaptaComparacaoProgram)
      (initialCfg adaptaComparacaoProgram (codificaPreparacaoComparacao r))
      (some (haltCfg adaptaComparacaoProgram
        (Fronteira418.parListas Simbolo (parComparacaoPreparacao r).1
          (parComparacaoPreparacao r).2).reverse))
      (adaptaComparacaoReversaSteps r) := by
  cases r with
  | none =>
      refine ⟨⟨5, ?_⟩, le_rfl⟩
      rfl
  | some p =>
      rcases p with ⟨xs, ys⟩
      cases xs with
      | nil =>
          cases ys with
          | nil =>
              refine ⟨⟨5, ?_⟩, le_rfl⟩
              rfl
          | cons a ys =>
              have hI : (flip Option.bind (step adaptaComparacaoProgram))^[4]
                  (some (initialCfg adaptaComparacaoProgram
                    (codificaPreparacaoComparacao (some ([], a :: ys))))) =
                  some (adaptaComparacaoCfg .ys (ys.map some ++ [none])
                    [some a, none] (some (some a))) := by rfl
              have hY := adaptaComparacao_ys_eval ys [some a, none] (some (some a))
              have hZ := adaptaComparacao_limpaFinal_eval
                ((ys.map some).reverse ++ [some a, none])
              have h01 := adaptaComparacao_compor
                (flip Option.bind (step adaptaComparacaoProgram)) hI hY
              have h := adaptaComparacao_compor
                (flip Option.bind (step adaptaComparacaoProgram)) h01 hZ
              have hclock : 2 + (2 * ys.length + 1 + 4) =
                  adaptaComparacaoReversaSteps (some ([], a :: ys)) := by
                simp only [adaptaComparacaoReversaSteps, List.length_cons,
                  List.length_nil]
                omega
              rw [hclock] at h
              refine ⟨⟨adaptaComparacaoReversaSteps (some ([], a :: ys)), ?_⟩, le_rfl⟩
              simpa [parComparacaoPreparacao, Fronteira418.parListas,
                List.reverse_append, List.append_assoc] using h
      | cons a xs =>
          have hI : (flip Option.bind (step adaptaComparacaoProgram))^[2]
              (some (initialCfg adaptaComparacaoProgram
                (codificaPreparacaoComparacao (some (a :: xs, ys))))) =
              some (adaptaComparacaoCfg .xs
                (xs.map some ++ none :: (ys.map some ++ [none]))
                [some a] (some (some a))) := by
            simp only [codificaPreparacaoComparacao, List.map_cons,
              List.cons_append, List.append_assoc]
            rfl
          have hX := adaptaComparacao_xs_eval xs (ys.map some ++ [none])
            [some a] (some (some a))
          have hY := adaptaComparacao_ys_eval ys
            (none :: (xs.map some).reverse ++ [some a]) (some none)
          have hZ := adaptaComparacao_limpaFinal_eval
            ((ys.map some).reverse ++ (none :: (xs.map some).reverse ++ [some a]))
          have h01 := adaptaComparacao_compor
            (flip Option.bind (step adaptaComparacaoProgram)) hI hX
          have h02 := adaptaComparacao_compor
            (flip Option.bind (step adaptaComparacaoProgram)) h01 hY
          have h := adaptaComparacao_compor
            (flip Option.bind (step adaptaComparacaoProgram)) h02 hZ
          have hclock : 2 + (2 * ys.length + 1 + (2 * xs.length + 2 + 2)) =
              adaptaComparacaoReversaSteps (some (a :: xs, ys)) := by
            simp only [adaptaComparacaoReversaSteps, List.length_cons]
            omega
          rw [hclock] at h
          refine ⟨⟨adaptaComparacaoReversaSteps (some (a :: xs, ys)), ?_⟩, le_rfl⟩
          simpa [parComparacaoPreparacao, Fronteira418.parListas,
            List.reverse_append, List.reverse_cons, List.append_assoc] using h

/-- Cota linear uniforme da adaptadora, inclusive no ramo de ausência. -/
theorem adaptaComparacaoReversaSteps_le (r : Option (List Simbolo × List Simbolo)) :
    adaptaComparacaoReversaSteps r ≤
      2 * (codificaPreparacaoComparacao r).length + 3 := by
  cases r with
  | none =>
      simp [adaptaComparacaoReversaSteps, codificaPreparacaoComparacao]
  | some p =>
      rcases p with ⟨xs, ys⟩
      simp only [adaptaComparacaoReversaSteps, codificaPreparacaoComparacao,
        List.length_append, List.length_map, List.length_cons, List.length_nil]
      omega

/-- Adaptadora reversa polinomial, com relógio `2N+3`. -/
noncomputable def adaptaComparacaoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao id
      (fun r => (Fronteira418.parListas Simbolo (parComparacaoPreparacao r).1
        (parComparacaoPreparacao r).2).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 3
  refine
    { tm := compile adaptaComparacaoProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro r
  have h := compile_evalsToInTime adaptaComparacaoProgram (adaptaComparacaoReversa_run r)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile adaptaComparacaoProgram)
      (codificaPreparacaoComparacao r)
      (some (Fronteira418.parListas Simbolo (parComparacaoPreparacao r).1
        (parComparacaoPreparacao r).2).reverse)
      (adaptaComparacaoReversaSteps r) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using adaptaComparacaoReversaSteps_le r

/-- Adaptadora tipada, já na ordem exigida por `comparadorFita_TM2`. -/
noncomputable def adaptaComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao
      (fun p : List Simbolo × List Simbolo => Fronteira418.parListas Simbolo p.1 p.2)
      parComparacaoPreparacao := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaComparacaoReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro r
  have h := M.outputsFun r
  simpa [Function.comp_def] using h

/-- A entrada substituta da ausência é efetivamente desigual. -/
theorem decide_parComparacaoPreparacao (r : Option (List Simbolo × List Simbolo)) :
    decide ((parComparacaoPreparacao r).1 = (parComparacaoPreparacao r).2) =
      decidePreparacaoComparacao r := by
  cases r with
  | none => rfl
  | some p => rfl

/-- Comparação polinomial diretamente sobre a preparação opcional. -/
noncomputable def decidePreparacaoComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao
      (fun b : Bool => [b]) decidePreparacaoComparacao := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaComparacao_computaEmTempoPolinomial Fronteira418.comparadorFita_TM2
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro r
  have h := M.outputsFun r
  simpa [Function.comp_def, decide_parComparacaoPreparacao] using h

/-- A preparação pública retipada pela sua opção, sem construir outra máquina. -/
noncomputable def preparaComparacaoPomboTipada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPreparacaoComparacao
      preparaComparacaoPombo := by
  let M := preparaComparacaoPombo_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  simpa [saidaPreparacaoComparacaoPombo] using M.outputsFun s

/-- Composição total: estado serializado, preparação, adaptação e comparador. -/
noncomputable def bitComparacaoPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial (fun b : Bool => [b])
      bitComparacaoPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    preparaComparacaoPomboTipada_computaEmTempoPolinomial
    decidePreparacaoComparacao_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, bitComparacaoPombo] using h

/-- No caso apto, o bit compara exatamente a cabeça crua com a cláusula ideal. -/
theorem bitComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    bitComparacaoPombo s =
      decide (C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) := by
  rw [bitComparacaoPombo, preparaComparacaoPombo_andando s C rest hs hr hpow]
  simpa [decidePreparacaoComparacao] using
    (decide_codificaClausula C (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)))

end BitComparacaoPombo

section RodadaPomboComBit

/-- Transição parametrizada apenas pelo bit da igualdade.  Todas as demais guardas
permanecem literais: término em `q`, fórmula vazia, orçamento e saturação. -/
def passoPomboSerialComBit (s : EstadoPomboSerial) (b : Bool) : EstadoPomboSerial :=
  match s.status with
  | .pronto _ => s
  | .andando =>
      if 2 ^ s.k + 1 ≤ s.q then
        { s with status := .pronto (some (decide (s.resto = []))) }
      else
        match s.resto with
        | [] => { s with status := .pronto (some false) }
        | _ :: rest =>
            if s.global < custoCelulaPomboGlobal s.k then
              { s with status := .pronto none }
            else
              match casaNumericaLimitada s.k s.global s.i with
              | none => { s with status := .pronto none }
              | some _ =>
                  if b then
                    let e := proximoEstadoPomboNumerico s.k s.q s.p s.i
                    { global := s.global - custoCelulaPomboGlobal s.k
                      k := s.k, q := e.1, p := e.2.1, i := e.2.2
                      resto := rest, status := .andando }
                  else
                    { s with status := .pronto (some false) }

/-- A casa disponível força o orçamento de potência exigido pelo comparador. -/
theorem potencia_le_de_casaNumericaLimitada_some {k global i : ℕ} {casa : List Bool}
    (hc : casaNumericaLimitada k global i = some casa) : 2 ^ k ≤ global := by
  by_contra hn
  rw [casaNumericaLimitada_none (by omega)] at hc
  contradiction

/-- Com o bit da comparação `bitComparacaoPombo s`, a transição com bit é `passoPomboSerial s`, em
todo estado. -/
theorem passoPomboSerialComBit_bit (s : EstadoPomboSerial) :
    passoPomboSerialComBit s (bitComparacaoPombo s) = passoPomboSerial s := by
  cases hs : s.status with
  | pronto r => simp [passoPomboSerialComBit, passoPomboSerial, hs]
  | andando =>
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · simp [passoPomboSerialComBit, passoPomboSerial, hs, hq]
      · cases hr : s.resto with
        | nil => simp [passoPomboSerialComBit, passoPomboSerial, hs, hq, hr]
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · simp [passoPomboSerialComBit, passoPomboSerial, hs, hq, hr, hg]
            · cases hc : casaNumericaLimitada s.k s.global s.i with
              | none => simp [passoPomboSerialComBit, passoPomboSerial, hs, hq, hr, hg, hc]
              | some casa =>
                  have hpow := potencia_le_de_casaNumericaLimitada_some hc
                  have hcasa := casaNumericaLimitada_valor hc
                  subst casa
                  have hb := bitComparacaoPombo_andando s C rest hs hr hpow
                  by_cases hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)
                  · have hbit : bitComparacaoPombo s = true := by simp [hb, hC]
                    simp [passoPomboSerialComBit, passoPomboSerial, hs, hq, hr, hg, hc,
                      hC, hbit]
                  · have hbit : bitComparacaoPombo s = false := by simp [hb, hC]
                    simp [passoPomboSerialComBit, passoPomboSerial, hs, hq, hr, hg, hc,
                      hC, hbit]

end RodadaPomboComBit

section DescontoGlobalRodadaPombo

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- O desconto do custo da célula no orçamento: `s` com `global := s.global - (1 + 2 * s.k)`,
subtração truncada; `k`, `q`, `p`, `i`, a fórmula e o status ficam iguais. -/
def descontaGlobalPombo (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { s with global := s.global - custoCelulaPomboGlobal s.k }

/-- Controle da reescrita do contador global.  Os dois contadores iniciais ficam
temporariamente nas fitas de trabalho e o sufixo do estado é copiado intacto. -/
inductive DescontaGlobalLabel : Type
  | leGlobal | guardaGlobal
  | leK | guardaK | descontaUm | descontaDois | descontaFinal
  | emiteGlobal | emiteGlobalSimbolo (s : Simbolo) | marcaGlobal
  | emiteK | emiteKSimbolo (s : Simbolo) | marcaK
  | copiaResto | copiaRestoSimbolo (s : Simbolo)
  | fim | invalido
  deriving DecidableEq, Fintype

/-- Cada tick de `k` remove até dois ticks de `global`; o separador de `k`
remove mais um.  A saturação em zero implementa exatamente a subtração natural. -/
def descontaGlobalProgram : Program Simbolo Simbolo where
  Label := DescontaGlobalLabel
  main := .leGlobal
  op
    | .leGlobal => .popInput .invalido fun
        | .tick => .guardaGlobal
        | .sep => .leK
        | _ => .invalido
    | .guardaGlobal => .pushWork₁ .tick .leGlobal
    | .leK => .popInput .invalido fun
        | .tick => .guardaK
        | .sep => .descontaFinal
        | _ => .invalido
    | .guardaK => .pushWork₂ .tick .descontaUm
    | .descontaUm => .popWork₁ .descontaDois (fun _ => .descontaDois)
    | .descontaDois => .popWork₁ .leK (fun _ => .leK)
    | .descontaFinal => .popWork₁ .emiteGlobal (fun _ => .emiteGlobal)
    | .emiteGlobal => .popWork₁ .marcaGlobal (fun s => .emiteGlobalSimbolo s)
    | .emiteGlobalSimbolo s => .pushOutput s .emiteGlobal
    | .marcaGlobal => .pushOutput .sep .emiteK
    | .emiteK => .popWork₂ .marcaK (fun s => .emiteKSimbolo s)
    | .emiteKSimbolo s => .pushOutput s .emiteK
    | .marcaK => .pushOutput .sep .copiaResto
    | .copiaResto => .popInput .fim (fun s => .copiaRestoSimbolo s)
    | .copiaRestoSimbolo s => .pushOutput s .copiaResto
    | .fim => .halt
    | .invalido => .halt

/-- Configuração explícita da etapa de desconto. -/
def descontaGlobalCfg (rotulo : DescontaGlobalLabel) (entrada saida : List Simbolo)
    (trabalho₁ trabalho₂ : List Simbolo) (buffer₁ buffer₂ : Option Simbolo := none) :
    BuilderCfg descontaGlobalProgram :=
  { initialCfg descontaGlobalProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }

private theorem descontaGlobal_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Guarda o contador global até o primeiro separador. -/
private theorem descontaGlobal_leGlobal_eval (g : ℕ) (rest saida trabalho : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * g + 1]
      (some (descontaGlobalCfg .leGlobal (codificaContadorPombo g ++ rest)
        saida trabalho [] buffer)) =
      some (descontaGlobalCfg .leK rest saida
        ((List.replicate g Simbolo.tick).reverse ++ trabalho) [] (some Simbolo.sep)) := by
  induction g generalizing trabalho buffer with
  | zero => rfl
  | succ g ih =>
      rw [show 2 * (g + 1) + 1 = (2 * g + 1) + 2 by omega]
      have h2 : (flip Option.bind (step descontaGlobalProgram))^[2]
          (some (descontaGlobalCfg .leGlobal (codificaContadorPombo (g + 1) ++ rest)
            saida trabalho [] buffer)) =
          some (descontaGlobalCfg .leGlobal (codificaContadorPombo g ++ rest)
            saida (Simbolo.tick :: trabalho) [] (some Simbolo.tick)) := by
        simp only [codificaContadorPombo, List.replicate_succ, List.cons_append,
          List.append_assoc]
        rfl
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram))
        h2 (ih (Simbolo.tick :: trabalho) (some Simbolo.tick))
      simpa [List.replicate_succ, List.reverse_cons, List.append_assoc] using h

/-- Emite o global restante e seu separador, esvaziando `work₁`. -/
private theorem descontaGlobal_emiteGlobal_eval (trabalho entrada saida trabalho₂ : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * trabalho.length + 2]
      (some (descontaGlobalCfg .emiteGlobal entrada saida trabalho trabalho₂ buffer)) =
      some (descontaGlobalCfg .emiteK entrada
        (Simbolo.sep :: trabalho.reverse ++ saida) [] trabalho₂) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show 2 * (trabalho.length + 1) + 2 =
        (2 * trabalho.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step descontaGlobalProgram))^[2]
          (some (descontaGlobalCfg .emiteGlobal entrada saida (a :: trabalho)
            trabalho₂ buffer)) =
          some (descontaGlobalCfg .emiteGlobal entrada (a :: saida) trabalho
            trabalho₂ (some a)) := by rfl
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Desconta `1+2*k` e já emite o novo global.  A composição com a emissão evita
expulsar um buffer intermediário dependente da saturação. -/
private theorem descontaGlobal_descontaEmite_eval (k g : ℕ)
    (rest saida trabalho₂ : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[
      4 * k + 2 + (2 * (g - (1 + 2 * k)) + 2)]
      (some (descontaGlobalCfg .leK (codificaContadorPombo k ++ rest)
        saida (List.replicate g Simbolo.tick) trabalho₂ buffer)) =
      some (descontaGlobalCfg .emiteK rest
        (Simbolo.sep :: (List.replicate (g - (1 + 2 * k)) Simbolo.tick).reverse ++ saida)
        [] ((List.replicate k Simbolo.tick).reverse ++ trabalho₂)) := by
  induction k generalizing g trabalho₂ buffer with
  | zero =>
      have hD : (flip Option.bind (step descontaGlobalProgram))^[2]
          (some (descontaGlobalCfg .leK (codificaContadorPombo 0 ++ rest)
            saida (List.replicate g Simbolo.tick) trabalho₂ buffer)) =
          some (descontaGlobalCfg .emiteGlobal rest saida
            (List.replicate (g - 1) Simbolo.tick) trabalho₂
            (List.replicate g Simbolo.tick).head?) := by
        cases g <;> rfl
      have hE := descontaGlobal_emiteGlobal_eval (List.replicate (g - 1) Simbolo.tick)
        rest saida trabalho₂ (List.replicate g Simbolo.tick).head?
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram)) hD hE
      simp only [List.length_replicate] at h
      have hclock : 2 * (g - 1) + 2 + 2 =
          4 * 0 + 2 + (2 * (g - (1 + 2 * 0)) + 2) := by omega
      rw [hclock] at h
      simpa using h
  | succ k ih =>
      have h4 : (flip Option.bind (step descontaGlobalProgram))^[4]
          (some (descontaGlobalCfg .leK (codificaContadorPombo (k + 1) ++ rest)
            saida (List.replicate g Simbolo.tick) trabalho₂ buffer)) =
          some (descontaGlobalCfg .leK (codificaContadorPombo k ++ rest)
            saida (List.replicate (g - 2) Simbolo.tick) (Simbolo.tick :: trabalho₂)
            (List.replicate (g - 1) Simbolo.tick).head?) := by
        simp only [codificaContadorPombo, List.replicate_succ, List.cons_append,
          List.append_assoc]
        cases g with
        | zero => rfl
        | succ g => cases g <;> rfl
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram))
        h4 (ih (g - 2) (Simbolo.tick :: trabalho₂)
          (List.replicate (g - 1) Simbolo.tick).head?)
      have hsub : g - 2 - (1 + 2 * k) = g - (1 + 2 * (k + 1)) := by omega
      rw [hsub] at h
      have hclock : 4 * k + 2 + (2 * (g - (1 + 2 * (k + 1))) + 2) + 4 =
          4 * (k + 1) + 2 + (2 * (g - (1 + 2 * (k + 1))) + 2) := by omega
      rw [hclock] at h
      simpa [List.replicate_succ, List.reverse_cons, List.reverse_append,
        List.append_assoc] using h

/-- Emite `k` e seu separador, esvaziando `work₂`. -/
private theorem descontaGlobal_emiteK_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * trabalho.length + 2]
      (some (descontaGlobalCfg .emiteK entrada saida [] trabalho none buffer)) =
      some (descontaGlobalCfg .copiaResto entrada
        (Simbolo.sep :: trabalho.reverse ++ saida) [] []) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show 2 * (trabalho.length + 1) + 2 =
        (2 * trabalho.length + 2) + 2 by omega]
      have h2 : (flip Option.bind (step descontaGlobalProgram))^[2]
          (some (descontaGlobalCfg .emiteK entrada saida [] (a :: trabalho) none buffer)) =
          some (descontaGlobalCfg .emiteK entrada (a :: saida) [] trabalho
            none (some a)) := by rfl
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Copia `q,p,i`, a fórmula e o status sem qualquer alteração. -/
private theorem descontaGlobal_copiaResto_eval (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * rest.length + 1]
      (some (descontaGlobalCfg .copiaResto rest saida [] [] buffer)) =
      some (descontaGlobalCfg .fim [] (rest.reverse ++ saida) [] []) := by
  induction rest generalizing saida buffer with
  | nil => rfl
  | cons a rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 1 =
        (2 * rest.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step descontaGlobalProgram))^[2]
          (some (descontaGlobalCfg .copiaResto (a :: rest) saida [] [] buffer)) =
          some (descontaGlobalCfg .copiaResto rest (a :: saida) [] [] (some a)) := by rfl
      have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Relógio exato da reescrita reversa, com `R` igual ao sufixo após `global,k`. -/
def descontaGlobalReversaSteps (s : EstadoPomboSerial) : ℕ :=
  let R := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
  2 * s.global + 6 * s.k + 2 * (s.global - custoCelulaPomboGlobal s.k) +
    2 * R.length + 9

/-- Execução completa do desconto, ainda com a palavra de saída reversa. -/
def descontaGlobalReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step descontaGlobalProgram)
      (initialCfg descontaGlobalProgram (codificaPomboSerial s))
      (some (haltCfg descontaGlobalProgram
        (codificaPomboSerial (descontaGlobalPombo s)).reverse))
      (descontaGlobalReversaSteps s) := by
  let R := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
  have hG : (flip Option.bind (step descontaGlobalProgram))^[2 * s.global + 1]
      (some (initialCfg descontaGlobalProgram (codificaPomboSerial s))) =
      some (descontaGlobalCfg .leK (codificaContadorPombo s.k ++ R) []
        (List.replicate s.global Simbolo.tick) [] (some Simbolo.sep)) := by
    simpa [descontaGlobalCfg, initialCfg, descontaGlobalProgram, codificaPomboSerial, R,
      List.append_assoc, List.reverse_replicate] using
      (descontaGlobal_leGlobal_eval s.global (codificaContadorPombo s.k ++ R)
        [] [] none)
  have hD := descontaGlobal_descontaEmite_eval s.k s.global R [] [] (some Simbolo.sep)
  simp only [List.append_nil] at hD
  have hK := descontaGlobal_emiteK_eval (List.replicate s.k Simbolo.tick).reverse R
    (Simbolo.sep :: (List.replicate (s.global - (1 + 2 * s.k)) Simbolo.tick).reverse) none
  simp only [List.length_reverse, List.length_replicate, List.reverse_reverse] at hK
  have hR := descontaGlobal_copiaResto_eval R
    (Simbolo.sep :: List.replicate s.k Simbolo.tick ++
      Simbolo.sep :: (List.replicate (s.global - (1 + 2 * s.k)) Simbolo.tick).reverse) none
  have hZ : (flip Option.bind (step descontaGlobalProgram))^[1]
      (some (descontaGlobalCfg .fim []
        (R.reverse ++ (Simbolo.sep :: List.replicate s.k Simbolo.tick ++
          Simbolo.sep :: (List.replicate (s.global - (1 + 2 * s.k)) Simbolo.tick).reverse))
        [] [])) =
      some (haltCfg descontaGlobalProgram
        (R.reverse ++ (Simbolo.sep :: List.replicate s.k Simbolo.tick ++
          Simbolo.sep :: (List.replicate (s.global - (1 + 2 * s.k)) Simbolo.tick).reverse))) := by
    rfl
  have h01 := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram)) hG hD
  have h02 := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram)) h01 hK
  have h03 := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram)) h02 hR
  have h := descontaGlobal_compor (flip Option.bind (step descontaGlobalProgram)) h03 hZ
  have hclock : 1 + (2 * R.length + 1 + (2 * s.k + 2 +
      (4 * s.k + 2 + (2 * (s.global - (1 + 2 * s.k)) + 2) + (2 * s.global + 1)))) =
      descontaGlobalReversaSteps s := by
    simp only [descontaGlobalReversaSteps, custoCelulaPomboGlobal, R]
    omega
  rw [hclock] at h
  refine ⟨⟨descontaGlobalReversaSteps s, ?_⟩, le_rfl⟩
  simpa [descontaGlobalPombo, codificaPomboSerial, codificaContadorPombo, R,
    custoCelulaPomboGlobal, List.reverse_append, List.reverse_replicate,
    List.append_assoc] using h

/-- Cota linear no tamanho do estado serializado. -/
theorem descontaGlobalReversaSteps_le (s : EstadoPomboSerial) :
    descontaGlobalReversaSteps s ≤ 6 * (codificaPomboSerial s).length + 9 := by
  have hd : s.global - custoCelulaPomboGlobal s.k ≤ s.global := Nat.sub_le _ _
  simp only [descontaGlobalReversaSteps, codificaPomboSerial, codificaContadorPombo,
    List.length_append, List.length_replicate, List.length_cons, List.length_nil]
  omega

/-- TM2 de tempo polinomial que, com entrada `codificaPomboSerial s`, escreve a fita de
`descontaGlobalPombo s` reversa, em no máximo `6·|codificaPomboSerial s| + 9` passos. -/
noncomputable def descontaGlobalReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => (codificaPomboSerial (descontaGlobalPombo s)).reverse) := by
  let tempo : Polynomial ℕ := 6 * Polynomial.X + 9
  refine
    { tm := compile descontaGlobalProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  have h := compile_evalsToInTime descontaGlobalProgram (descontaGlobalReversa_run s)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile descontaGlobalProgram)
      (codificaPomboSerial s)
      (some (codificaPomboSerial (descontaGlobalPombo s)).reverse)
      (descontaGlobalReversaSteps s) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using descontaGlobalReversaSteps_le s

/-- TM2 de tempo polinomial de `codificaPomboSerial s` a
`codificaPomboSerial (descontaGlobalPombo s)`: a máquina direta, que devolve a fita reversa,
composta com a inversão. -/
noncomputable def descontaGlobalPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      descontaGlobalPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    descontaGlobalReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h

end DescontoGlobalRodadaPombo

end TGLExt.PomboBinarioNaFita
