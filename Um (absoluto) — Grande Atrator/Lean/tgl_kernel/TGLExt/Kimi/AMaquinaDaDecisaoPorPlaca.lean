import TGLExt.Kimi.ADecisaoPorPlacaUniforme
import TGLExt.Kimi.AMapaComEstadoGenerico
import TGLExt.Kimi.AConstanteGenerica
import TGLExt.Kimi.AMaquinaDaFracaoDiadica

set_option autoImplicit false

/-!
# A máquina da decisão por placa uniforme

A varredura consome as consultas na ordem altura–tabela–letra. Uma janela unária de comprimento fixo
guarda o número de respostas ainda necessárias para fechar a tabela; assim o estado não cresce quando
uma consulta é consumida. A inicialização, a iteração e a recolha são montadas a partir do escritor e
da realimentação genérica. A única operação deixada como lacuna explícita é a máquina de uma transição,
que deve chamar o reconhecedor da raiz e, na última letra de cada tabela, a verificadora polinomial.
-/

noncomputable section

namespace TGLExt.Kimi.AMaquinaDaDecisaoPorPlaca

open Turing StateTransition
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.Kimi.AAlvoTipadoDoNomeUnico
open TGLExt.Kimi.APlacaUniformeNaFita
open TGLExt.Kimi.AReconhecedorDaRaizTipada
open TGLExt.Kimi.ADecisaoPorPlacaUniforme
open TGLExt.Kimi.AMapaComEstadoGenerico
open TGLExt.Kimi.AConstanteGenerica
open TGLExt.Kimi.AMaquinaDaFracaoDiadica
open CLRS.Chapter34.Turing.PolyBuilder

abbrev SimboloDaVarredura := Sum Simbolo Unit

def embVarredura (x : Simbolo) : SimboloDaVarredura := Sum.inl x
def marcaVarredura : SimboloDaVarredura := Sum.inr ()
def bitDaVarredura (b : Bool) : SimboloDaVarredura :=
  embVarredura (if b then Simbolo.um else Simbolo.zero)

/-- Codec completo dos nove símbolos em pares de frames. -/
def encodeVarredura : SimboloDaVarredura → UnaryFrameSym × UnaryFrameSym
  | Sum.inl s => Fronteira418.encodeSimbolo s
  | Sum.inr () => (.frameEnd, .frameEnd)

def decodeVarredura : UnaryFrameSym → UnaryFrameSym → SimboloDaVarredura
  | .frameEnd, .frameEnd => Sum.inr ()
  | a, b => Sum.inl (Fronteira418.decodeSimbolo a b)

theorem decode_encodeVarredura (x : SimboloDaVarredura) :
    decodeVarredura (encodeVarredura x).1 (encodeVarredura x).2 = x := by
  cases x with
  | inl s => cases s <;> rfl
  | inr u => cases u; rfl

/-- Concatenação de duas saídas polinomiais sobre a mesma fórmula. -/
noncomputable def juntaVarredura {α Γ : Type} [Fintype Γ] {e : α → List Γ}
    {X Y : α → List SimboloDaVarredura}
    (MX : TM2ComputableInPolyTime e id X) (MY : TM2ComputableInPolyTime e id Y) :
    TM2ComputableInPolyTime e id (fun a => X a ++ Y a) :=
  fixedPairSameInputConcat_computableInPolyTime
    encodeVarredura decodeVarredura decode_encodeVarredura MX MY

/-- Estado operacional da varredura serial. -/
structure EstadoDaVarredura where
  f : FormulaCrua
  n : ℕ
  faltam : ℕ
  respostas : List Bool
  acc : Bool
  restantes : List FormulaTipada

/-- Janela de comprimento `n + 1`; a posição do separador representa o contador. -/
def janelaDaVarredura (n faltam : ℕ) : List Simbolo :=
  List.replicate (min faltam n) Simbolo.tick ++ [Simbolo.sep] ++
    List.replicate (n - min faltam n) Simbolo.tick

/-- Codificação dos cinco campos, com as consultas ainda não consumidas no último campo. -/
def codificaEstadoDaVarredura (s : EstadoDaVarredura) : List SimboloDaVarredura :=
  (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula s.f).map embVarredura ++ [marcaVarredura] ++
  (janelaDaVarredura s.n s.faltam).map embVarredura ++ [marcaVarredura] ++
  (codificaBits s.respostas).map embVarredura ++ [marcaVarredura] ++
  [bitDaVarredura s.acc, marcaVarredura] ++ codificaConsultas s.restantes

/-- Estado inicial: uma janela cheia, nenhuma resposta parcial e resposta acumulada falsa. -/
def estadoInicialDaVarredura (U : PlacaUniformeNaFita) (f : FormulaCrua) : EstadoDaVarredura :=
  ⟨f, nomesDaFita f, nomesDaFita f, [], false, consultasDaPlaca f (U.P f)⟩

/-- Uma transição consome uma consulta; na última letra, verifica a palavra e fecha a tabela. -/
def passoDaVarredura (R : FormulaTipada → Bool) (s : EstadoDaVarredura) : EstadoDaVarredura :=
  match s.restantes with
  | [] => s
  | φ :: qs =>
      if s.faltam = 1 then
        ⟨s.f, s.n, s.n, [], s.acc || verificaNaFita s.f (s.respostas ++ [R φ]), qs⟩
      else
        ⟨s.f, s.n, s.faltam - 1, s.respostas ++ [R φ], s.acc, qs⟩

/-- As consultas agrupadas em blocos, um bloco por tabela e na mesma ordem da placa. -/
def blocosDaPlaca (U : PlacaUniformeNaFita) (f : FormulaCrua) : List (List FormulaTipada) :=
  (List.range (nomesDaFita f + 3)).flatMap fun k =>
    (List.finRange 4).map fun i =>
      (List.finRange (nomesDaFita f)).map fun l =>
        (⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] ::
            TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩ : FormulaTipada)

def verificaBloco (R : FormulaTipada → Bool) (f : FormulaCrua) (q : List FormulaTipada) : Bool :=
  verificaNaFita f (q.map R)

private theorem flatten_map_varredura {α β : Type} (g : α → List β) (xs : List α) :
    (xs.map g).flatten = xs.flatMap g := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem any_flatMap_varredura {α β : Type} (p : β → Bool) (g : α → List β)
    (xs : List α) : (xs.flatMap g).any p = xs.any (fun x => (g x).any p) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem any_map_varredura {α β : Type} (p : β → Bool) (g : α → β) (xs : List α) :
    (xs.map g).any p = xs.any (fun x => p (g x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem flatten_blocosDaPlaca (U : PlacaUniformeNaFita) (f : FormulaCrua) :
    (blocosDaPlaca U f).flatten = consultasDaPlaca f (U.P f) := by
  unfold blocosDaPlaca consultasDaPlaca
  induction List.range (nomesDaFita f + 3) with
  | nil => rfl
  | cons k ks ih =>
      simp only [List.flatMap_cons]
      rw [List.flatten_append, flatten_map_varredura, ih]

theorem length_mem_blocosDaPlaca (U : PlacaUniformeNaFita) (f : FormulaCrua)
    {q : List FormulaTipada} (hq : q ∈ blocosDaPlaca U f) : q.length = nomesDaFita f := by
  obtain ⟨k, hk, hq⟩ := List.mem_flatMap.mp hq
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hq
  simp

/-- O agrupamento calcula a mesma disjunção que `decidePorPlaca`. -/
theorem any_blocosDaPlaca (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada) (f : FormulaCrua) :
    (blocosDaPlaca U f).any (verificaBloco (reconhecedorDaRaiz H) f) = decidePorPlaca U H f := by
  simp only [blocosDaPlaca, decidePorPlaca, any_flatMap_varredura, any_map_varredura,
    verificaBloco, TGLExt.APonteAoTM2.aAtribuicaoNaFita, List.ofFn_eq_map,
    List.map_map, Function.comp_def]

/-- Executar um bloco completo acrescenta exatamente a verificação da palavra de respostas. -/
theorem iterado_blocoDaVarredura (R : FormulaTipada → Bool) (f : FormulaCrua) (n : ℕ)
    (bits : List Bool) (acc : Bool) (resto : List FormulaTipada) :
    ∀ (c : ℕ) (qs : List FormulaTipada), 0 < c → qs.length = c →
      ((passoDaVarredura R)^[c]) ⟨f, n, c, bits, acc, qs ++ resto⟩ =
        ⟨f, n, n, [], acc || verificaNaFita f (bits ++ qs.map R), resto⟩ := by
  intro c
  induction c generalizing bits acc with
  | zero => intro qs hpos hlen; omega
  | succ c ih =>
      intro qs hpos hlen
      cases qs with
      | nil => simp at hlen
      | cons φ qs =>
          by_cases hc : c + 1 = 1
          · have hc0 : c = 0 := by omega
            have hq : qs = [] := by
              apply List.length_eq_zero_iff.mp
              simp only [List.length_cons] at hlen
              omega
            subst c
            subst qs
            simp [passoDaVarredura]
          · have hpos' : 0 < c := by omega
            have hlen' : qs.length = c := by
              simp only [List.length_cons] at hlen
              omega
            rw [Function.iterate_succ_apply]
            simp only [List.cons_append, passoDaVarredura, if_neg hc, Nat.add_sub_cancel]
            rw [ih qs hpos' hlen' (bits := bits ++ [R φ]) (acc := acc)]
            simp [List.map_cons, List.append_assoc]

/-- A iteração de todos os blocos produz a disjunção ordenada das verificações. -/
theorem iterado_blocosDaVarredura (R : FormulaTipada → Bool) (f : FormulaCrua) (n : ℕ)
    (acc : Bool) :
    ∀ blocos : List (List FormulaTipada), 0 < n →
      (∀ q ∈ blocos, q.length = n) →
      ((passoDaVarredura R)^[blocos.flatten.length]) ⟨f, n, n, [], acc, blocos.flatten⟩ =
        ⟨f, n, n, [], acc || blocos.any (verificaBloco R f), []⟩ := by
  intro blocos
  induction blocos generalizing acc with
  | nil => intro hn hlen; simp
  | cons q blocos ih =>
      intro hn hlen
      have hq : q.length = n := hlen q (by simp)
      have hresto : ∀ r ∈ blocos, r.length = n := by
        intro r hr
        exact hlen r (by simp [hr])
      simp only [List.flatten_cons, List.length_append]
      rw [hq, Nat.add_comm n blocos.flatten.length, Function.iterate_add_apply]
      rw [iterado_blocoDaVarredura R f n [] acc blocos.flatten n q hn hq]
      simp only [List.nil_append]
      rw [ih (acc := acc || verificaNaFita f (q.map R)) hn hresto]
      simp [verificaBloco, Bool.or_assoc]

theorem iterado_vazioDaVarredura (R : FormulaTipada → Bool) (s : EstadoDaVarredura)
    (h : s.restantes = []) (n : ℕ) : ((passoDaVarredura R)^[n]) s = s := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      simp [passoDaVarredura, h]

/-- Cada consulta contribui ao menos com seu marcador para o comprimento serializado. -/
theorem length_le_codificaConsultas (qs : List FormulaTipada) :
    qs.length ≤ (codificaConsultas qs).length := by
  induction qs with
  | nil => simp [codificaConsultas]
  | cons φ qs ih =>
      simp only [codificaConsultas, List.flatMap_cons, List.length_append, List.length_cons] at ih ⊢
      omega

theorem length_janelaDaVarredura (n faltam : ℕ) :
    (janelaDaVarredura n faltam).length = n + 1 := by
  simp [janelaDaVarredura, List.length_append]
  omega

theorem length_codificaEstadoDaVarredura (s : EstadoDaVarredura) :
    (codificaEstadoDaVarredura s).length =
      (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula s.f).length + 1 +
        (s.n + 1) + 1 + s.respostas.length + 1 + 2 + (codificaConsultas s.restantes).length := by
  simp [codificaEstadoDaVarredura, codificaBits, List.length_append, length_janelaDaVarredura]
  omega

/-- O consumo de uma consulta compensa qualquer acréscimo de uma resposta parcial. -/
theorem passoDaVarredura_nao_cresce (R : FormulaTipada → Bool) (s : EstadoDaVarredura) :
    (codificaEstadoDaVarredura (passoDaVarredura R s)).length ≤
      (codificaEstadoDaVarredura s).length := by
  obtain ⟨f, n, c, bits, acc, qs⟩ := s
  cases qs with
  | nil => rfl
  | cons φ qs =>
      by_cases hc : c = 1
      · simp only [passoDaVarredura, hc, if_pos]
        rw [length_codificaEstadoDaVarredura, length_codificaEstadoDaVarredura]
        simp only [codificaConsultas, List.flatMap_cons, List.length_append, List.length_singleton,
          List.length_nil]
        omega
      · simp only [passoDaVarredura, hc, if_false]
        rw [length_codificaEstadoDaVarredura, length_codificaEstadoDaVarredura]
        simp only [codificaConsultas, List.flatMap_cons, List.length_append, List.length_singleton,
          List.length_append]
        omega

/-- A iteração fornecida pela realimentação já é suficiente para consumir todas as consultas. -/
theorem acc_iterado_decidePorPlaca (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (f : FormulaCrua) :
    (((passoDaVarredura (reconhecedorDaRaiz H))^[
      (codificaEstadoDaVarredura (estadoInicialDaVarredura U f)).length + 1])
      (estadoInicialDaVarredura U f)).acc = decidePorPlaca U H f := by
  let B := blocosDaPlaca U f
  let s0 := estadoInicialDaVarredura U f
  have hn : 0 < nomesDaFita f := nomesDaFita_pos f
  have hlenB : ∀ q ∈ B, q.length = nomesDaFita f := by
    intro q hq
    exact length_mem_blocosDaPlaca U f hq
  have hfull := iterado_blocosDaVarredura (reconhecedorDaRaiz H) f (nomesDaFita f) false
    B hn hlenB
  have hflat : B.flatten = consultasDaPlaca f (U.P f) := flatten_blocosDaPlaca U f
  have hfull' : ((passoDaVarredura (reconhecedorDaRaiz H))^[(consultasDaPlaca f (U.P f)).length]) s0 =
      ⟨f, nomesDaFita f, nomesDaFita f, [], B.any (verificaBloco (reconhecedorDaRaiz H) f), []⟩ := by
    simpa [B, s0, estadoInicialDaVarredura, hflat] using hfull
  have hlen : (consultasDaPlaca f (U.P f)).length ≤
      (codificaEstadoDaVarredura s0).length + 1 := by
    have h := length_le_codificaConsultas (consultasDaPlaca f (U.P f))
    simp [s0, estadoInicialDaVarredura, codificaEstadoDaVarredura, List.length_append]
    omega
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hlen
  rw [hd, Nat.add_comm (consultasDaPlaca f (U.P f)).length d, Function.iterate_add_apply]
  rw [hfull']
  rw [iterado_vazioDaVarredura (reconhecedorDaRaiz H)
    ⟨f, nomesDaFita f, nomesDaFita f, [], B.any (verificaBloco (reconhecedorDaRaiz H) f), []⟩
    rfl d]
  exact any_blocosDaPlaca U H f

/-! ## Inicialização e recolha -/

/-- `nomesDaFita f` marcas unárias, lidas diretamente da fórmula codificada. -/
noncomputable def ticksDaVarredura :
    TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula id
      (fun f => List.replicate (nomesDaFita f) Simbolo.tick) := by
  let M := TGLExt.OLacoDoPomboDadoOPasso.trocaEntrada
    (TGLExt.AConferenciaIncremental.mapa (specAteSep (fun _ => some Simbolo.tick)))
    TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
  exact TGLExt.AOrdemFielNaFita.trocaSaida M (fun f => by
    change TGLExt.AConferenciaIncremental.reescreveComEstado
      (specAteSep (fun _ => some Simbolo.tick)) (codificaEntrada (f, [])) = _
    rw [reescreveAteSep_entrada, filterMap_const_some]
    rfl)

/-- Transporta uma saída de `Simbolo` ao alfabeto da varredura. -/
theorem embMaquinaVarredura {α : Type} {e : α → List Simbolo} {g : α → List Simbolo}
    (M : TM2ComputableInPolyTime e id g) :
    Nonempty (TM2ComputableInPolyTime e id (fun a => (g a).map embVarredura)) := by
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M
    (listMap_computableInPolyTime embVarredura)
  exact ⟨C⟩

/-- Palavra constante produzida a partir da codificação de uma fórmula. -/
theorem constanteNaVarredura (w : List SimboloDaVarredura) :
    Nonempty (TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula id
      (fun _ : FormulaCrua => w)) := by
  letI : Inhabited SimboloDaVarredura := ⟨embVarredura Simbolo.tick⟩
  obtain ⟨I⟩ := embMaquinaVarredura Fronteira418.formulaComoPalavra
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (constante_computaEmTempoPolinomial w)
  exact ⟨C⟩

/-- Inicializador completo: fórmula, janela cheia, campos vazios e consultas do escritor. -/
theorem inicializadorDaVarredura (U : PlacaUniformeNaFita) :
    Nonempty (TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
      codificaEstadoDaVarredura (estadoInicialDaVarredura U)) := by
  obtain ⟨F₀⟩ := embMaquinaVarredura Fronteira418.formulaComoPalavra
  obtain ⟨J₀⟩ := embMaquinaVarredura ticksDaVarredura
  obtain ⟨Cm⟩ := constanteNaVarredura [marcaVarredura]
  obtain ⟨Cj⟩ := constanteNaVarredura [embVarredura Simbolo.sep, marcaVarredura]
  obtain ⟨Cc⟩ := constanteNaVarredura [marcaVarredura, bitDaVarredura false, marcaVarredura]
  let F : TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula id
      (fun f => (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula f).map embVarredura ++
        [marcaVarredura]) := juntaVarredura F₀ Cm
  let J : TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula id
      (fun f => (List.replicate (nomesDaFita f) Simbolo.tick).map embVarredura ++
        [embVarredura Simbolo.sep, marcaVarredura]) := juntaVarredura J₀ Cj
  obtain ⟨W⟩ := U.escritor
  let FC := juntaVarredura (juntaVarredura F J) Cc
  let W' : TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula id
      (fun f => codificaConsultas (consultasDaPlaca f (U.P f))) :=
    TGLExt.AOrdemFielNaFita.trocaSaida W (fun _ => rfl)
  let T := juntaVarredura FC W'
  refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida T (fun f => ?_)⟩
  simp [estadoInicialDaVarredura, codificaEstadoDaVarredura, janelaDaVarredura,
    codificaBits, List.append_assoc]

/-- Controlador que extrai o quarto campo, a resposta acumulada. -/
inductive ModoDaResposta where
  | formula | janela | bits | resposta | resto
  deriving DecidableEq, Fintype

def proximoModoDaResposta : ModoDaResposta → ModoDaResposta
  | .formula => .janela
  | .janela => .bits
  | .bits => .resposta
  | .resposta => .resto
  | .resto => .resto

def specDaResposta : Spec ModoDaResposta SimboloDaVarredura where
  initial := .formula
  action
    | .resposta, x => if x = marcaVarredura then (none, .resto) else (some x, .resposta)
    | .resto, _ => (none, .resto)
    | modo, x => if x = marcaVarredura then (none, proximoModoDaResposta modo) else (none, modo)

private theorem emb_ne_marcaVarredura (x : Simbolo) : embVarredura x ≠ marcaVarredura := by
  simp [embVarredura, marcaVarredura]

private theorem saltaFormulaDaResposta (L R : List SimboloDaVarredura)
    (hL : ∀ x ∈ L, x ≠ marcaVarredura) :
    reescreveDe specDaResposta .formula (L ++ marcaVarredura :: R) =
      reescreveDe specDaResposta .janela R := by
  rw [reescreve_pula specDaResposta .formula L (marcaVarredura :: R) (fun x hx => by
    simp [specDaResposta, hL x hx])]
  exact reescreve_um specDaResposta .formula .janela marcaVarredura R rfl

private theorem saltaJanelaDaResposta (L R : List SimboloDaVarredura)
    (hL : ∀ x ∈ L, x ≠ marcaVarredura) :
    reescreveDe specDaResposta .janela (L ++ marcaVarredura :: R) =
      reescreveDe specDaResposta .bits R := by
  rw [reescreve_pula specDaResposta .janela L (marcaVarredura :: R) (fun x hx => by
    simp [specDaResposta, hL x hx])]
  exact reescreve_um specDaResposta .janela .bits marcaVarredura R rfl

private theorem saltaBitsDaResposta (L R : List SimboloDaVarredura)
    (hL : ∀ x ∈ L, x ≠ marcaVarredura) :
    reescreveDe specDaResposta .bits (L ++ marcaVarredura :: R) =
      reescreveDe specDaResposta .resposta R := by
  rw [reescreve_pula specDaResposta .bits L (marcaVarredura :: R) (fun x hx => by
    simp [specDaResposta, hL x hx])]
  exact reescreve_um specDaResposta .bits .resposta marcaVarredura R rfl

private theorem restoDaResposta (L : List SimboloDaVarredura) :
    reescreveDe specDaResposta .resto L = [] := by
  induction L with
  | nil => rfl
  | cons x L ih => simpa [reescreveDe, specDaResposta] using ih

theorem reescreve_respostaDaVarredura (s : EstadoDaVarredura) :
    reescreve specDaResposta (codificaEstadoDaVarredura s) = [bitDaVarredura s.acc] := by
  have hmap : ∀ L : List Simbolo, ∀ x ∈ L.map embVarredura, x ≠ marcaVarredura := by
    intro L x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    exact emb_ne_marcaVarredura y
  unfold reescreve codificaEstadoDaVarredura
  change reescreveDe specDaResposta ModoDaResposta.formula _ = _
  simp only [List.append_assoc, List.cons_append, List.nil_append]
  rw [saltaFormulaDaResposta _ _ (hmap _)]
  rw [saltaJanelaDaResposta _ _ (hmap _)]
  rw [saltaBitsDaResposta _ _ (hmap _)]
  have hbit : bitDaVarredura s.acc ≠ marcaVarredura := by
    cases s.acc <;> simp [bitDaVarredura, embVarredura, marcaVarredura]
  rw [reescreve_emite specDaResposta .resposta .resposta
    (bitDaVarredura s.acc) (bitDaVarredura s.acc) _ (by simp [specDaResposta, hbit])]
  rw [reescreve_um specDaResposta .resposta .resto marcaVarredura _ rfl]
  rw [restoDaResposta]

def boolDaVarredura : SimboloDaVarredura → Bool
  | Sum.inl Simbolo.um => true
  | _ => false

/-- Recolha polinomial da resposta acumulada. -/
theorem recolheRespostaDaVarredura :
    Nonempty (TM2ComputableInPolyTime codificaEstadoDaVarredura codificaSaida
      (fun s => s.acc)) := by
  let E := maquina specDaResposta
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    (listMap_computableInPolyTime boolDaVarredura)
  let C' := TGLExt.OLacoDoPomboDadoOPasso.trocaEntrada C codificaEstadoDaVarredura
  refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida C' (fun s => ?_)⟩
  simp only [Function.comp_def, id_eq]
  rw [reescreve_respostaDaVarredura]
  cases s.acc <;> rfl

/-- Única lacuna operacional: uma transição completa da varredura, incluindo as chamadas a `R` e à
verificadora. Nenhum habitante deste predicado é declarado aqui. -/
def MaquinaDoPassoDaVarredura (H : AlvoDaRaizTipada) : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaEstadoDaVarredura codificaEstadoDaVarredura
    (passoDaVarredura (reconhecedorDaRaiz H)))

/-- Com a transição operacional, toda a montagem restante fecha a máquina da decisão. -/
theorem maquina_da_decisao_por_placa_de_passo (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (hM : MaquinaDoPassoDaVarredura H) : MaquinaDaDecisaoPorPlaca U H := by
  obtain ⟨M⟩ := hM
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    M marcaVarredura 0 (fun s => by simpa using passoDaVarredura_nao_cresce (reconhecedorDaRaiz H) s)
  obtain ⟨I⟩ := inicializadorDaVarredura U
  obtain ⟨Z⟩ := recolheRespostaDaVarredura
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch I L
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ Z
  refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida C₂ (fun f => ?_)⟩
  simp only [Function.comp_def]
  exact congrArg codificaSaida (acc_iterado_decidePorPlaca U H f)

#print axioms passoDaVarredura_nao_cresce
#print axioms acc_iterado_decidePorPlaca
#print axioms maquina_da_decisao_por_placa_de_passo

end TGLExt.Kimi.AMaquinaDaDecisaoPorPlaca
