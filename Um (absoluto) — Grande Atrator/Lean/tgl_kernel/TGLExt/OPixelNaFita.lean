import TGLExt.AConferenciaIncremental
import TGLExt.OLeitorDoPostoUm

set_option autoImplicit false

/-!
# O pixel na fita (v422, candidato, 01/01/2027)

Alvo do operador (01/01/2027): a fronteira reduzida a **ler um pixel**: lendo só a fórmula na
fita, decidir se, fixada uma letra num valor, ainda sobra Nome, com relógio polinomial. A
autorredução já está selada: `OLeitorDoPostoUm.cada_letra_e_uma_decisao` (ler uma letra é decidir
a fórmula com uma cláusula unitária a mais) e `OLeitorDoPostoUm.o_nome_em_n_leituras_com_o_relogio`
(no posto um, o Nome sai em `n` leituras do passo `1 − betatgl`, uma por letra). Este módulo fecha
o preço do pixel nos dois sentidos possíveis.

**1. O pixel na fórmula crua.** `pixel (f, i, b) = decideSAT ([(i, b)] :: f)`; na fita, fixar a
letra é escrever a cláusula unitária à frente da fórmula (`codificaPixel`, injetiva).
`enfraquece f`: cada letra sobe um índice e cada cláusula ganha a letra zero afirmada.
`enfraquece_tem_nome`: a fórmula enfraquecida SEMPRE tem Nome (`x₀ = 1`).
`o_pixel_do_enfraquecido`: o pixel da letra zero no valor falso da fórmula enfraquecida é
`decideSAT f`.

**2. Na fita (TM2 do Mathlib, relógio polinomial).** O enfraquecimento e a escrita de `¬x₀` à
frente da fórmula são filtros de um símbolo por vez (`boundedLoop`), logo TM2 polinomiais.

* ★★ `o_pixel_na_fita_e_a_fronteira : PixelNaFita ↔ AFronteira`, sem condição.
* ★★★ `um_pixel_fixo_com_nome_e_a_fronteira : UmPixelFixoComNome ↔ AFronteira`: basta UM pixel
  fixo (a letra zero, o valor falso), pedido SÓ nas fórmulas que têm Nome, para ter a fronteira
  inteira. Saber que o Nome existe não baixa o preço de um pixel.
* `o_pixel_na_fita_e_o_nome_na_fita`, `o_pixel_na_fita_e_a_ordem_fiel_na_fita`: o pixel custa o
  mesmo que escrever o Nome (`AOrdemFielNaFita.o_nome_na_fita_e_a_fronteira`) e que escrever a
  ordem fiel (`AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao`).

**3. A verificadora sozinha não lê o pixel (na fórmula de `n` letras).** Uma árvore de
conferências (`Conferencias n`) só pergunta à verificadora se uma palavra é Nome, e escolhe a
próxima pergunta pela resposta.

* ★★★ `a_verificadora_nao_le_o_pixel`: toda árvore que acerta o pixel da letra `i` no valor `b`
  na cláusula vazia e nas fórmulas de um Nome só (`formulaDaPalavra s`, `n` cláusulas unitárias)
  faz pelo menos `2ⁿ⁻¹` conferências em algum caminho.
* ★★ `a_cota_da_verificadora_e_exata`: `2ⁿ⁻¹` conferências bastam, em toda fórmula (as palavras da
  face, `a_face_tem_metade`).
* ★★★ `a_altura_da_verificadora_no_pixel`: a altura mínima de uma árvore de conferências que lê o
  pixel é exatamente `2ⁿ⁻¹`.

**A parede, dita com franqueza.** O pixel não é mais barato que a fronteira: um pixel fixo, com
Nome garantido, JÁ é `AFronteira` (2). E uma máquina que lê o pixel em tempo polinomial não pode
tirá-lo só conferindo palavras, porque a verificadora sozinha paga `2ⁿ⁻¹` (3): ela tem de tirá-lo
das cláusulas. Nenhuma peça selada faz isso: a TM2 polinomial do pixel é a própria `AFronteira`,
que segue [OPEN]. A única promessa que este módulo não cobre é a do posto um (Nome único): na
literatura, passar do posto um à fronteira é aleatório (Valiant–Vazirani, 1986) [KNOWN], não
determinístico.
-/

namespace TGLExt.OPixelNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AOrdemFielNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-! ## 1. O pixel na fórmula crua -/

/-- [DEF] O pixel: fixada a letra `i` no valor `b`, a fórmula ainda tem Nome? -/
noncomputable def pixel (p : FormulaCrua × ℕ × Bool) : Bool :=
  decideSAT ([(p.2.1, p.2.2)] :: p.1)

/-- [DEF] O pixel na fita: fixar a letra é escrever a cláusula unitária à frente da fórmula. -/
def codificaPixel (p : FormulaCrua × ℕ × Bool) : List Simbolo :=
  codificaSoFormula ([(p.2.1, p.2.2)] :: p.1)

/-- A codificação do pixel é injetiva: a fórmula, a letra e o valor saem da fita. -/
theorem codificaPixel_injetiva : Function.Injective codificaPixel := by
  rintro ⟨f, i, b⟩ ⟨f', i', b'⟩ h
  unfold codificaPixel at h
  have h' := codificaSoFormula_injetiva h
  simp only [List.cons.injEq, Prod.mk.injEq, and_true] at h'
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h'
  rfl

/-- A letra sobe um índice. -/
def sobeUmaLetra (q : ℕ × Bool) : ℕ × Bool := (q.1 + 1, q.2)

/-- [DEF] A fórmula enfraquecida: cada letra sobe um índice e cada cláusula ganha a letra zero
afirmada. -/
def enfraquece (f : FormulaCrua) : FormulaCrua :=
  f.map fun C => C.map sobeUmaLetra ++ [(0, true)]

theorem enfraquece_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    enfraquece (C :: f) = (C.map sobeUmaLetra ++ [(0, true)]) :: enfraquece f := rfl

/-- ★ A fórmula enfraquecida sempre tem Nome: a letra zero verdadeira satisfaz toda cláusula. -/
theorem enfraquece_tem_nome (f : FormulaCrua) : satisfazivel (enfraquece f) := by
  refine ⟨[true], ?_⟩
  simp [verificaNaFita, enfraquece, List.all_eq_true, List.any_append]

/-- Com a letra zero falsa, a verificadora da fórmula enfraquecida é a da fórmula. -/
theorem verifica_enfraquecida (f : FormulaCrua) (bs : List Bool) :
    verificaNaFita ([(0, false)] :: enfraquece f) (false :: bs) = verificaNaFita f bs := by
  simp [verificaNaFita, enfraquece, sobeUmaLetra, List.all_map, List.any_map, Function.comp_def]

/-- Fixada a letra zero no valor falso, a fórmula enfraquecida tem Nome se e só se a fórmula tem. -/
theorem o_nome_do_enfraquecido (f : FormulaCrua) :
    satisfazivel ([(0, false)] :: enfraquece f) ↔ satisfazivel f := by
  constructor
  · rintro ⟨bs, h⟩
    cases bs with
    | nil => simp [verificaNaFita] at h
    | cons c bs =>
      cases c
      · exact ⟨bs, by rw [← verifica_enfraquecida]; exact h⟩
      · simp [verificaNaFita] at h
  · rintro ⟨bs, h⟩
    exact ⟨false :: bs, by rw [verifica_enfraquecida]; exact h⟩

/-- ★ O pixel da letra zero no valor falso da fórmula enfraquecida é a decisão da fórmula. -/
theorem o_pixel_do_enfraquecido (f : FormulaCrua) :
    pixel (enfraquece f, 0, false) = decideSAT f := by
  classical
  apply Bool.eq_iff_iff.mpr
  unfold pixel decideSAT
  simp only [decide_eq_true_eq]
  exact o_nome_do_enfraquecido f

/-! ## 2. Na fita -/

/-- O filtro do enfraquecimento: cada marcador de literal ganha um tique (a letra sobe um índice)
e cada fim de cláusula ganha à frente o marcador `litT` sem tique (a letra zero afirmada). -/
def corpoDoEnfraquecimento : LoopBody Simbolo Simbolo where
  emit s := match s with
    | .litT => [.litT, .tick]
    | .litF => [.litF, .tick]
    | .fimC => [.litT, .fimC]
    | s => [s]
  cost _ := 2
  emit_length_le_cost s := by cases s <;> simp

theorem enfraquece_literal (p : ℕ × Bool) :
    (codificaLiteral p).flatMap corpoDoEnfraquecimento.emit = codificaLiteral (sobeUmaLetra p) := by
  obtain ⟨i, b⟩ := p
  rw [sobeUmaLetra, codificaLiteral_eq, codificaLiteral_eq, List.flatMap_cons,
    guarda_os_ticks corpoDoEnfraquecimento.emit rfl, List.replicate_succ]
  cases b <;> rfl

theorem enfraquece_literais (C : List (ℕ × Bool)) :
    (C.flatMap codificaLiteral).flatMap corpoDoEnfraquecimento.emit =
      (C.map sobeUmaLetra).flatMap codificaLiteral := by
  induction C with
  | nil => rfl
  | cons p C ih =>
    rw [List.flatMap_cons, List.flatMap_append, enfraquece_literal, ih, List.map_cons,
      List.flatMap_cons]

theorem enfraquece_clausula (C : List (ℕ × Bool)) :
    (codificaClausula C).flatMap corpoDoEnfraquecimento.emit =
      codificaClausula (C.map sobeUmaLetra ++ [(0, true)]) := by
  rw [codificaClausula, codificaClausula, List.flatMap_append, enfraquece_literais,
    List.flatMap_append]
  simp [codificaLiteral, corpoDoEnfraquecimento]

/-- O filtro do enfraquecimento escreve, a partir da fórmula na fita, a fórmula enfraquecida na
fita. -/
theorem o_enfraquecimento_na_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap corpoDoEnfraquecimento.emit =
      codificaSoFormula (enfraquece f) := by
  have hf : (f.flatMap codificaClausula).flatMap corpoDoEnfraquecimento.emit =
      (enfraquece f).flatMap codificaClausula := by
    induction f with
    | nil => rfl
    | cons C f ih =>
      rw [List.flatMap_cons, List.flatMap_append, enfraquece_clausula, ih, enfraquece_cons,
        List.flatMap_cons]
  have he : ∀ g : FormulaCrua, codificaSoFormula g =
      (g.flatMap codificaClausula ++ [Simbolo.fimF]) ++ [Simbolo.sep] ++ [] := fun _ => rfl
  rw [he, he, List.flatMap_append, List.flatMap_append, List.flatMap_append, hf]
  rfl

/-- Um filtro que apaga tudo menos o terminador `fimF` escreve, na fórmula crua, só o que escreve
em `fimF` (o terminador aparece uma vez). -/
theorem so_o_fim_escreve (g : Simbolo → List Simbolo) (ht : g .tick = []) (hT : g .litT = [])
    (hF : g .litF = []) (hC : g .fimC = []) (hs : g .sep = []) (f : FormulaCrua) :
    (codificaSoFormula f).flatMap g = g .fimF := by
  have hlit : ∀ p : ℕ × Bool, (codificaLiteral p).flatMap g = [] := by
    rintro ⟨i, b⟩
    rw [codificaLiteral_eq, List.flatMap_cons, apaga_os_ticks g ht, List.append_nil]
    cases b <;> simp [hT, hF]
  have hcl : ∀ C : List (ℕ × Bool), (codificaClausula C).flatMap g = [] := by
    intro C
    induction C with
    | nil => simp [codificaClausula, hC]
    | cons p C ih =>
      rw [codificaClausula, List.flatMap_cons, List.append_assoc, List.flatMap_append, hlit,
        List.nil_append]
      exact ih
  have hf : (f.flatMap codificaClausula).flatMap g = [] := by
    induction f with
    | nil => rfl
    | cons C f ih => rw [List.flatMap_cons, List.flatMap_append, hcl, ih, List.append_nil]
  have he : codificaSoFormula f =
      (f.flatMap codificaClausula ++ [Simbolo.fimF]) ++ [Simbolo.sep] ++ [] := rfl
  rw [he, List.flatMap_append, List.flatMap_append, List.flatMap_append, hf]
  simp [hs]

/-- O filtro da letra zero falsa: no terminador `fimF` escreve a cláusula `¬x₀`; apaga o resto. -/
def corpoDaLetraZeroFalsa : LoopBody Simbolo Simbolo where
  emit s := match s with
    | .fimF => [.litF, .fimC]
    | _ => []
  cost _ := 2
  emit_length_le_cost s := by cases s <;> simp

theorem a_letra_zero_falsa_na_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap corpoDaLetraZeroFalsa.emit = [Simbolo.litF, Simbolo.fimC] :=
  so_o_fim_escreve corpoDaLetraZeroFalsa.emit rfl rfl rfl rfl rfl f

/-- O pixel na fita é o literal fixado, o fim de cláusula, e a fórmula na fita. -/
theorem o_pixel_na_fita_em_partes (f : FormulaCrua) (i : ℕ) (b : Bool) :
    codificaPixel (f, i, b) = codificaLiteral (i, b) ++ [Simbolo.fimC] ++ codificaSoFormula f := by
  simp [codificaPixel, codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
    List.append_assoc]

theorem o_prefixo_da_letra_zero_falsa (f : FormulaCrua) :
    codificaPixel (f, 0, false) = [Simbolo.litF, Simbolo.fimC] ++ codificaSoFormula f := by
  rw [o_pixel_na_fita_em_partes]
  rfl

/-- Troca a codificação da entrada quando a nova entrada é a antiga vista por uma função. -/
noncomputable def trocaEntrada {α α' β Γ Δ : Type} {ea : α → List Γ} {ea' : α' → List Γ}
    {eb : β → List Δ} {f : α → β} {f' : α' → β} (C : TM2ComputableInPolyTime ea eb f)
    (h : α' → α) (he : ∀ a, ea' a = ea (h a)) (hf : ∀ a, f' a = f (h a)) :
    TM2ComputableInPolyTime ea' eb f' where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := by
    rw [he a, hf a]
    exact C.outputsFun (h a)

/-- [DEF] O pixel na fita: uma TM2 de tempo polinomial que recebe a fórmula com a letra fixada (a
cláusula unitária à frente) e escreve o bit do pixel, em toda fórmula, toda letra, todo valor. -/
def PixelNaFita : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaPixel codificaSaida pixel)

/-- [DEF] Um pixel fixo com Nome: uma TM2 de tempo polinomial que recebe só a fórmula e, sempre que
a fórmula tem Nome, escreve o pixel da letra zero no valor falso. Fora das fórmulas com Nome, pode
escrever qualquer bit. -/
def UmPixelFixoComNome : Prop :=
  ∃ g : FormulaCrua → Bool, (∀ f, satisfazivel f → g f = pixel (f, 0, false)) ∧
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida g)

/-- O enfraquecimento na fita é TM2 polinomial (filtro de um símbolo por vez). -/
theorem o_enfraquecimento_e_polinomial :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula enfraquece) := by
  obtain ⟨E⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch Fronteira418.formulaComoPalavra
    (boundedLoop_computableInPolyTime corpoDoEnfraquecimento)
  exact ⟨trocaSaida E (fun f => by
    simp only [Function.comp_apply, id_eq]
    exact o_enfraquecimento_na_fita f)⟩

/-- Fixar a letra zero no valor falso na fita (escrever `¬x₀` à frente da fórmula) é TM2
polinomial. -/
theorem fixar_a_letra_zero_e_polinomial :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaPixel
      (fun f => (f, 0, false))) := by
  obtain ⟨K0⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch Fronteira418.formulaComoPalavra
    (boundedLoop_computableInPolyTime corpoDaLetraZeroFalsa)
  let K : TM2ComputableInPolyTime codificaSoFormula id
      (fun _ => [Simbolo.litF, Simbolo.fimC]) :=
    trocaSaida K0 (fun f => by
      simp only [Function.comp_apply, id_eq]
      exact a_letra_zero_falsa_na_fita f)
  exact ⟨trocaSaida (junta K Fronteira418.formulaComoPalavra) (fun f => by
    simp only [id_eq]
    exact (o_prefixo_da_letra_zero_falsa f).symm)⟩

/-- A fronteira dá o pixel na fita: a mesma máquina lê a fórmula com a cláusula unitária. -/
theorem a_fronteira_da_o_pixel (h : AFronteira) : PixelNaFita := by
  obtain ⟨M⟩ := h
  exact ⟨trocaEntrada M (fun p => [(p.2.1, p.2.2)] :: p.1) (fun _ => rfl) (fun _ => rfl)⟩

/-- O pixel na fita dá um pixel fixo (a letra zero, o valor falso), em toda fórmula. -/
theorem o_pixel_da_um_pixel_fixo (h : PixelNaFita) : UmPixelFixoComNome := by
  obtain ⟨P⟩ := h
  obtain ⟨F⟩ := fixar_a_letra_zero_e_polinomial
  obtain ⟨G⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch F P
  exact ⟨fun f => pixel (f, 0, false), fun _ _ => rfl, ⟨trocaSaida G (fun _ => rfl)⟩⟩

/-- ★★ Um pixel fixo, pedido só nas fórmulas com Nome, dá a fronteira: a máquina enfraquece a
fórmula (que passa a ter Nome sempre) e lê o pixel da letra zero no valor falso. -/
theorem um_pixel_fixo_da_a_fronteira (h : UmPixelFixoComNome) : AFronteira := by
  obtain ⟨g, hg, ⟨G⟩⟩ := h
  obtain ⟨E⟩ := o_enfraquecimento_e_polinomial
  obtain ⟨D⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch E G
  refine ⟨trocaSaida D (fun f => ?_)⟩
  simp only [Function.comp_apply]
  rw [hg _ (enfraquece_tem_nome f), o_pixel_do_enfraquecido]

/-- ★★ **O PIXEL NA FITA É A FRONTEIRA**, sem condição. -/
theorem o_pixel_na_fita_e_a_fronteira : PixelNaFita ↔ AFronteira :=
  ⟨fun h => um_pixel_fixo_da_a_fronteira (o_pixel_da_um_pixel_fixo h), a_fronteira_da_o_pixel⟩

/-- ★★★ **UM PIXEL FIXO COM NOME É A FRONTEIRA**: a letra zero, o valor falso, só nas fórmulas
que têm Nome. Saber que o Nome existe não baixa o preço de um pixel. -/
theorem um_pixel_fixo_com_nome_e_a_fronteira : UmPixelFixoComNome ↔ AFronteira :=
  ⟨um_pixel_fixo_da_a_fronteira, fun h => o_pixel_da_um_pixel_fixo (a_fronteira_da_o_pixel h)⟩

/-- O pixel na fita custa o mesmo que escrever o Nome na fita. -/
theorem o_pixel_na_fita_e_o_nome_na_fita : PixelNaFita ↔ NomeNaFita :=
  o_pixel_na_fita_e_a_fronteira.trans o_nome_na_fita_e_a_fronteira.symm

/-- O pixel na fita custa o mesmo que escrever a ordem fiel na fita. -/
theorem o_pixel_na_fita_e_a_ordem_fiel_na_fita : PixelNaFita ↔ OrdemFielNaFita :=
  o_pixel_na_fita_e_a_fronteira.trans
    TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao.symm

/-! ## 3. A verificadora sozinha não lê o pixel -/

section Verificadora

open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- [DEF] A fórmula que escreve a palavra `s`: uma cláusula unitária por letra. -/
def formulaDaPalavra (s : Fin n → Bool) : CNF n :=
  (List.finRange n).map fun i => [(⟨i, s i⟩ : Literal n)]

/-- A fórmula da palavra `s` tem exatamente um Nome: `s`. -/
theorem formulaDaPalavra_custo_zero (s x : Fin n → Bool) :
    custoCNF (formulaDaPalavra s) x = 0 ↔ x = s := by
  rw [custoCNF_zero_sse]
  constructor
  · intro h
    funext i
    have hi := h [⟨i, s i⟩] (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
    simpa [satisfeita, Literal.vale] using hi
  · rintro rfl C hC
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp hC
    simp [satisfeita, Literal.vale]

/-- Na cláusula vazia nenhuma palavra passa. -/
theorem a_clausula_vazia_nao_passa (x : Fin n → Bool) : custoCNF ([[]] : CNF n) x ≠ 0 := by
  simp [custoCNF, satisfeita]

/-- O pixel é a existência de um Nome na face: uma palavra com a letra `i` no valor `b`. -/
theorem o_pixel_e_uma_palavra_da_face (φ : CNF n) (i : Fin n) (b : Bool) :
    SAT ([⟨i, b⟩] :: φ) ↔ ∃ x : Fin n → Bool, x i = b ∧ custoCNF φ x = 0 := by
  rw [TGLExt.AContagemEACarga.sat_e_existir_custo_zero]
  refine exists_congr fun x => ?_
  rw [custoCNF_cons]
  by_cases h : x i = b <;> simp [satisfeita, Literal.vale, h]

/-- O pixel da fórmula da palavra `s` é a letra de `s`. -/
theorem o_pixel_da_palavra (s : Fin n → Bool) (i : Fin n) (b : Bool) :
    SAT ([⟨i, b⟩] :: formulaDaPalavra s) ↔ s i = b := by
  rw [o_pixel_e_uma_palavra_da_face]
  constructor
  · rintro ⟨x, hx, h0⟩
    rw [(formulaDaPalavra_custo_zero s x).mp h0] at hx
    exact hx
  · intro h
    exact ⟨s, h, (formulaDaPalavra_custo_zero s s).mpr rfl⟩

/-- O pixel da cláusula vazia é falso. -/
theorem o_pixel_da_clausula_vazia (i : Fin n) (b : Bool) :
    ¬ SAT ([⟨i, b⟩] :: ([[]] : CNF n)) := by
  rw [o_pixel_e_uma_palavra_da_face]
  rintro ⟨x, -, h0⟩
  exact a_clausula_vazia_nao_passa x h0

/-- A face da letra `i` no valor `b` tem metade das palavras: `2ⁿ⁻¹`. -/
theorem a_face_tem_metade (i : Fin n) (b : Bool) :
    (Finset.univ.filter fun s : Fin n → Bool => s i = b).card = 2 ^ (n - 1) := by
  classical
  have hflip : ∀ c : Bool, (Finset.univ.filter fun s : Fin n → Bool => s i = c).card =
      (Finset.univ.filter fun s : Fin n → Bool => s i = !c).card := by
    intro c
    refine Finset.card_nbij' (fun s => Function.update s i (!s i))
      (fun s => Function.update s i (!s i)) ?_ ?_ ?_ ?_
    · intro s hs
      simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hs ⊢
      simp [hs]
    · intro s hs
      simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hs ⊢
      simp [hs]
    · intro s _
      simp
    · intro s _
      simp
  have htot : (Finset.univ.filter fun s : Fin n → Bool => s i = b).card +
      (Finset.univ.filter fun s : Fin n → Bool => s i = !b).card = 2 ^ n := by
    have := Finset.card_filter_add_card_filter_not
      (s := (Finset.univ : Finset (Fin n → Bool))) (fun s => s i = b)
    simp only [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at this
    rw [← this]
    congr 2
    ext s
    cases s i <;> cases b <;> simp
  rw [← hflip b] at htot
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 :=
    ⟨n - 1, (Nat.succ_pred_eq_of_pos (Nat.lt_of_le_of_lt (Nat.zero_le _) i.2)).symm⟩
  rw [pow_succ] at htot
  simp only [Nat.add_sub_cancel]
  omega

/-- [DEF] Uma árvore de conferências: em cada nó confere uma palavra na verificadora da fórmula e
segue pelo «passa» ou pelo «não passa»; nas folhas, o bit. -/
inductive Conferencias (n : ℕ) where
  | bit (b : Bool)
  | confere (w : Fin n → Bool) (passa naoPassa : Conferencias n)

namespace Conferencias

/-- A árvore lida contra a fórmula: só a verificadora (`custoCNF φ w = 0`) entra. -/
def roda (φ : CNF n) : Conferencias n → Bool
  | bit b => b
  | confere w s t => if custoCNF φ w = 0 then roda φ s else roda φ t

/-- A altura: o maior número de conferências num caminho. -/
def altura : Conferencias n → ℕ
  | bit _ => 0
  | confere _ s t => max (altura s) (altura t) + 1

/-- O caminho do «não passa»: as palavras conferidas quando nenhuma passa. -/
def caminhoDoNao : Conferencias n → List (Fin n → Bool)
  | bit _ => []
  | confere w _ t => w :: caminhoDoNao t

/-- A folha do «não passa». -/
def folhaDoNao : Conferencias n → Bool
  | bit b => b
  | confere _ _ t => folhaDoNao t

theorem caminhoDoNao_length (T : Conferencias n) : (caminhoDoNao T).length ≤ altura T := by
  induction T with
  | bit b => simp [caminhoDoNao, altura]
  | confere w s t _ iht =>
    simp only [caminhoDoNao, altura, List.length_cons]
    omega

/-- Se nenhuma palavra do caminho do «não passa» é Nome, a árvore cai na folha do «não passa». -/
theorem roda_sem_passar (φ : CNF n) (T : Conferencias n)
    (h : ∀ w ∈ caminhoDoNao T, custoCNF φ w ≠ 0) : roda φ T = folhaDoNao T := by
  induction T with
  | bit b => rfl
  | confere w s t _ iht =>
    simp only [caminhoDoNao] at h
    obtain ⟨hw, ht⟩ := List.forall_mem_cons.mp h
    simp only [roda, folhaDoNao, if_neg hw]
    exact iht ht

/-- [DEF] A árvore lê o pixel da letra `i` no valor `b` em toda fórmula de `n` letras. -/
def LeOPixel (T : Conferencias n) (i : Fin n) (b : Bool) : Prop :=
  ∀ φ : CNF n, roda φ T = true ↔ SAT ([⟨i, b⟩] :: φ)

/-- A árvore que confere as palavras de uma lista, na ordem: passa uma, «há»; nenhuma, «não há». -/
def daLista : List (Fin n → Bool) → Conferencias n
  | [] => bit false
  | w :: L => confere w (bit true) (daLista L)

theorem roda_daLista (φ : CNF n) (L : List (Fin n → Bool)) :
    roda φ (daLista L) = decide (∃ w ∈ L, custoCNF φ w = 0) := by
  induction L with
  | nil => simp [daLista, roda]
  | cons w L ih =>
    by_cases h : custoCNF φ w = 0
    · simp [daLista, roda, h]
    · simp only [daLista, roda, if_neg h, ih, List.mem_cons]
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq]
      constructor
      · rintro ⟨u, hu, h0⟩
        exact ⟨u, Or.inr hu, h0⟩
      · rintro ⟨u, hu | hu, h0⟩
        · exact absurd (hu ▸ h0) h
        · exact ⟨u, hu, h0⟩

theorem altura_daLista (L : List (Fin n → Bool)) : altura (daLista L) = L.length := by
  induction L with
  | nil => rfl
  | cons w L ih => simp [daLista, altura, ih]

end Conferencias

open Conferencias

/-- ★★★ **A VERIFICADORA NÃO LÊ O PIXEL.** Uma árvore de conferências que acerta o pixel da letra
`i` no valor `b` na cláusula vazia e em toda fórmula de um Nome só (`n` cláusulas unitárias) faz
pelo menos `2ⁿ⁻¹` conferências em algum caminho. -/
theorem a_verificadora_nao_le_o_pixel (i : Fin n) (b : Bool) (T : Conferencias n)
    (hvazia : T.roda ([[]] : CNF n) = false)
    (hnome : ∀ s : Fin n → Bool, s i = b → T.roda (formulaDaPalavra s) = true) :
    2 ^ (n - 1) ≤ T.altura := by
  classical
  by_contra hlt
  have hlt' := Nat.lt_of_not_le hlt
  obtain ⟨s, hs, hsn⟩ : ∃ s : Fin n → Bool, s i = b ∧ s ∉ T.caminhoDoNao := by
    by_contra hnao
    have hall : ∀ s : Fin n → Bool, s i = b → s ∈ T.caminhoDoNao :=
      fun s hs => by_contra fun hn => hnao ⟨s, hs, hn⟩
    have hsub : (Finset.univ.filter fun s : Fin n → Bool => s i = b) ⊆
        T.caminhoDoNao.toFinset := by
      intro s hs
      rw [Finset.mem_filter] at hs
      exact List.mem_toFinset.mpr (hall s hs.2)
    have h1 := Finset.card_le_card hsub
    have h2 := List.toFinset_card_le T.caminhoDoNao
    have h3 := T.caminhoDoNao_length
    rw [a_face_tem_metade] at h1
    omega
  have h1 : T.roda (formulaDaPalavra s) = T.folhaDoNao :=
    T.roda_sem_passar _ fun u hu h0 => hsn ((formulaDaPalavra_custo_zero s u).mp h0 ▸ hu)
  have h2 : T.roda ([[]] : CNF n) = T.folhaDoNao :=
    T.roda_sem_passar _ fun u _ => a_clausula_vazia_nao_passa u
  rw [hnome s hs] at h1
  rw [hvazia, ← h1] at h2
  exact absurd h2 (by decide)

/-- ★★ **A COTA DA VERIFICADORA É EXATA.** Conferir as `2ⁿ⁻¹` palavras da face lê o pixel em toda
fórmula de `n` letras. -/
theorem a_cota_da_verificadora_e_exata (i : Fin n) (b : Bool) :
    ∃ T : Conferencias n, T.altura = 2 ^ (n - 1) ∧ T.LeOPixel i b := by
  classical
  refine ⟨daLista (Finset.univ.filter fun s : Fin n → Bool => s i = b).toList, ?_, fun φ => ?_⟩
  · rw [altura_daLista, Finset.length_toList, a_face_tem_metade]
  · rw [roda_daLista, decide_eq_true_eq, o_pixel_e_uma_palavra_da_face]
    simp only [Finset.mem_toList, Finset.mem_filter, Finset.mem_univ, true_and]

/-- ★★★ **A ALTURA DA VERIFICADORA NO PIXEL É `2ⁿ⁻¹`.** Há árvore de conferências de altura
`2ⁿ⁻¹` que lê o pixel, e toda árvore que lê o pixel tem altura pelo menos `2ⁿ⁻¹`. -/
theorem a_altura_da_verificadora_no_pixel (i : Fin n) (b : Bool) :
    (∃ T : Conferencias n, T.altura = 2 ^ (n - 1) ∧ T.LeOPixel i b) ∧
      ∀ T : Conferencias n, T.LeOPixel i b → 2 ^ (n - 1) ≤ T.altura := by
  refine ⟨a_cota_da_verificadora_e_exata i b, fun T hT => ?_⟩
  refine a_verificadora_nao_le_o_pixel i b T ?_
    fun s hs => (hT _).mpr ((o_pixel_da_palavra s i b).mpr hs)
  cases h : T.roda ([[]] : CNF n)
  · rfl
  · exact absurd ((hT _).mp h) (o_pixel_da_clausula_vazia i b)

end Verificadora

#print axioms codificaPixel_injetiva
#print axioms enfraquece_tem_nome
#print axioms o_pixel_do_enfraquecido
#print axioms o_enfraquecimento_e_polinomial
#print axioms fixar_a_letra_zero_e_polinomial
#print axioms o_pixel_na_fita_e_a_fronteira
#print axioms um_pixel_fixo_com_nome_e_a_fronteira
#print axioms o_pixel_na_fita_e_o_nome_na_fita
#print axioms o_pixel_na_fita_e_a_ordem_fiel_na_fita
#print axioms a_face_tem_metade
#print axioms a_verificadora_nao_le_o_pixel
#print axioms a_cota_da_verificadora_e_exata
#print axioms a_altura_da_verificadora_no_pixel

end TGLExt.OPixelNaFita
