import TGLExt.OReconhecedorDoPomboNaFita
import TGLExt.AMaquinaDasSetas

set_option autoImplicit false

/-!
# O atalho na fita: as setas e o pombo numa só máquina, e a parede da tautologia à frente

O reconhecedor do pombo (`TGLExt.OReconhecedorDoPomboNaFita`) é uma TM2 de tempo polinomial que,
recebendo só a fórmula, diz se ela é literalmente `pomboCruo k`. `TGLExt.OLacoDoPomboDadoOPasso`
tem máquinas gerais: a escolha por um sinal (`a_escolha_tem_maquina`), a palavra constante
(`a_constante_tem_maquina`), a concatenação de mesma entrada (`junta`) e as trocas entre bit e sinal
(`corpoDoSinal`, `corpoDoBit`). Com elas este módulo prova, sem hipótese:

## Teoremas positivos

* ★ `o_corte_na_fita`: dadas as TM2 polinomiais de `r`, `d₁` e `d₂` (entrada `codificaSoFormula`,
  saída `codificaSaida`), a função `escolhePeloCorte r d₁ d₂` (`d₁` onde `r` aceita, `d₂` fora) tem TM2
  polinomial. ★ `o_atalho_na_fita`: o mesmo com a resposta fixa `b` onde `r` aceita.
* ★ `toda_familia_reconhecivel_soma`: as classes de fórmulas em que alguma TM2 polinomial escreve o
  bit SAT certo (`DecideNaFitaEm`) ficam fechadas por somar uma família reconhecível na fita de
  resposta fixa. ★ `o_pombo_soma_a_toda_classe`: o pombo canônico soma a toda classe decidida.
* ★ `as_setas_e_o_pombo_numa_so_maquina`: uma só TM2 polinomial, `decideSetasEPombo`, escreve o bit
  SAT certo em toda fórmula de cláusulas de até dois lados (a máquina das setas,
  `TGLExt.AMaquinaDasSetas`) e em todo `pomboCruo k` (o reconhecedor do pombo).
  ★ `a_soma_e_maior_que_as_partes`: há fórmula das setas que não é do pombo, e pombo que não é das
  setas.

## Paredes

* ★ `a_fronteira_se_cola_no_corte`: para todo corte `r` com TM2 polinomial,
  `AFronteira ↔ DecideNaFitaEm {r = true} ∧ DecideNaFitaEm {r = false}`: a fronteira se reparte
  em todo corte reconhecível, e as duas metades juntas são ela inteira.
* ★ `todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira`: se o atalho `S` não aceita nenhuma
  fórmula começada por uma cláusula tautológica fixa `T` (uma letra com os dois sinais), decidir
  fora de `S` é `AFronteira`. A cláusula `T` à frente é uma TM2 polinomial (`junta` da constante
  com a cópia da fita) e não muda o bit SAT. Contém a fuga de três lados de
  `TGLExt.OAtalhoDoPomboNaoMoveAFronteira` e a fuga larga da escolha da ordem.
* ★ `nenhum_atalho_que_perde_um_comprimento_move_a_fronteira`: se nenhuma fórmula aceita tem
  cláusula de `n ≥ 2` lados, o resto é `AFronteira`.
* ★ `fora_das_setas_e_do_pombo_e_a_fronteira`: decidir na fita fora das setas e do pombo é
  exatamente `AFronteira` (nenhuma das duas famílias tem cláusula de três lados).
* ★ `o_resto_do_atalho_e_a_fronteira`: o decisor com o atalho do pombo e um resto `g` com TM2
  polinomial acerta toda fórmula se e só se `AFronteira`.

Em síntese: a classe decidida na fita cresce por somas de famílias reconhecíveis de resposta fixa,
sem hipótese a mais; decidir fora de toda soma que perde um comprimento de cláusula `n ≥ 2`
equivale a `AFronteira`. Não é cota inferior de SAT; não prova nem refuta `AFronteira`: [OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.OAtalhoNaFita

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira
open CLRS.Chapter34.Turing.PolyBuilder

/-! ## Da decisão ao sinal e de volta -/

/-- O bit do sinal de `c` é `c`. -/
theorem bit_do_sinal (c : Bool) : bitDoSinal (sinal c) = [c] := by
  cases c <;> rfl

/-- O bit de uma máquina de decisão, escrito como sinal da casa (`um` ou `zero`). -/
theorem o_sinal_de_uma_decisao {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (r f)])) := by
  let B : TM2ComputableInPolyTime codificaSoFormula id (fun f => [r f]) :=
    trocaSaida R (fun _ => rfl)
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (boundedLoop_computableInPolyTime corpoDoSinal)
  refine ⟨trocaSaida C (fun f => ?_)⟩
  simp [corpoDoSinal]

/-- Da escolha entre dois sinais de volta ao bit: `if r f then d₁ f else d₂ f`. -/
theorem o_bit_da_escolha {r d₁ d₂ : FormulaCrua → Bool}
    (SR : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (r f)]))
    (S₁ : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (d₁ f)]))
    (S₂ : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (d₂ f)])) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => if r f then d₁ f else d₂ f)) := by
  obtain ⟨E⟩ := a_escolha_tem_maquina SR S₁ S₂
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    (boundedLoop_computableInPolyTime corpoDoBit)
  refine ⟨trocaSaida C (fun f => ?_)⟩
  show (if r f then [sinal (d₁ f)] else [sinal (d₂ f)]).flatMap corpoDoBit.emit =
    [if r f then d₁ f else d₂ f]
  cases r f <;> simp [corpoDoBit, bit_do_sinal]

/-! ## O corte e o atalho na fita -/

/-- [DEF] A escolha pelo corte `r`: `d₁` onde `r` aceita, `d₂` fora. -/
def escolhePeloCorte (r d₁ d₂ : FormulaCrua → Bool) (f : FormulaCrua) : Bool :=
  if r f then d₁ f else d₂ f

/-- [DEF] O decisor com atalho: a resposta fixa `b` onde o reconhecedor `r` aceita, o bit `g` fora. -/
def comAtalho (r : FormulaCrua → Bool) (b : Bool) (g : FormulaCrua → Bool) (f : FormulaCrua) : Bool :=
  if r f then b else g f

/-- ★ **O CORTE NA FITA**: três TM2 polinomiais com a fórmula na entrada (o corte `r` e os dois
lados `d₁`, `d₂`) dão a TM2 polinomial de `escolhePeloCorte r d₁ d₂`. -/
theorem o_corte_na_fita {r d₁ d₂ : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (D₁ : TM2ComputableInPolyTime codificaSoFormula codificaSaida d₁)
    (D₂ : TM2ComputableInPolyTime codificaSoFormula codificaSaida d₂) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (escolhePeloCorte r d₁ d₂)) := by
  obtain ⟨SR⟩ := o_sinal_de_uma_decisao R
  obtain ⟨S₁⟩ := o_sinal_de_uma_decisao D₁
  obtain ⟨S₂⟩ := o_sinal_de_uma_decisao D₂
  exact o_bit_da_escolha SR S₁ S₂

/-- ★ **O ATALHO NA FITA**: a TM2 polinomial de um reconhecedor `r` e a de um bit `g` dão a TM2
polinomial de `comAtalho r b g`, sem hipótese a mais. -/
theorem o_atalho_na_fita {r g : FormulaCrua → Bool} (b : Bool)
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (G : TM2ComputableInPolyTime codificaSoFormula codificaSaida g) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (comAtalho r b g)) := by
  obtain ⟨SR⟩ := o_sinal_de_uma_decisao R
  obtain ⟨SG⟩ := o_sinal_de_uma_decisao G
  obtain ⟨X⟩ := a_constante_tem_maquina idFitaFormula [sinal b]
  exact o_bit_da_escolha (d₁ := fun _ => b) SR X SG

/-- Se `r` só aceita fórmulas cujo bit SAT é `b`, o decisor com atalho acerta onde `r` aceita e
onde `g` acerta. -/
theorem comAtalho_acerta {r g : FormulaCrua → Bool} {b : Bool}
    (hr : ∀ f, r f = true → decideSAT f = b) (f : FormulaCrua)
    (h : r f = true ∨ g f = decideSAT f) : comAtalho r b g f = decideSAT f := by
  unfold comAtalho
  by_cases hf : r f = true
  · rw [if_pos hf]
    exact (hr f hf).symm
  · rw [if_neg hf]
    rcases h with h | h
    · exact absurd h hf
    · exact h

/-! ## As classes decididas na fita -/

/-- [DEF] A classe `S` é decidida na fita: uma TM2 polinomial, recebendo só a fórmula, escreve o bit
SAT certo em toda fórmula de `S` (fora de `S` pode escrever qualquer coisa). -/
def DecideNaFitaEm (S : FormulaCrua → Prop) : Prop :=
  ∃ d : FormulaCrua → Bool, Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
    ∀ f, S f → d f = decideSAT f

/-- Decidir na fita o complemento de um atalho é a fronteira fora dele. -/
theorem decideNaFitaEm_complemento (S : FormulaCrua → Prop) :
    DecideNaFitaEm (fun f => ¬ S f) ↔ AFronteiraForaDe S := by
  constructor
  · rintro ⟨d, hd, h⟩
    exact ⟨d, h, hd⟩
  · rintro ⟨d, h, hd⟩
    exact ⟨d, hd, h⟩

/-- Uma classe menor que uma classe decidida na fita é decidida na fita. -/
theorem DecideNaFitaEm.mono {S T : FormulaCrua → Prop} (hST : ∀ f, S f → T f)
    (hT : DecideNaFitaEm T) : DecideNaFitaEm S := by
  obtain ⟨d, hd, h⟩ := hT
  exact ⟨d, hd, fun f hf => h f (hST f hf)⟩

/-- ★ Decidir na fita a classe de todas as fórmulas é `AFronteira`. -/
theorem a_fronteira_e_decidir_em_tudo : DecideNaFitaEm (fun _ => True) ↔ AFronteira := by
  constructor
  · rintro ⟨d, ⟨M⟩, h⟩
    have hd : d = decideSAT := funext fun f => h f trivial
    subst hd
    exact ⟨M⟩
  · rintro ⟨M⟩
    exact ⟨decideSAT, ⟨M⟩, fun _ _ => rfl⟩

/-- ★ **TODA FAMÍLIA RECONHECÍVEL SOMA**: se `r` tem TM2 polinomial e só aceita fórmulas de bit SAT
`b`, toda classe decidida na fita continua decidida quando se lhe soma o que `r` aceita. -/
theorem toda_familia_reconhecivel_soma {S : FormulaCrua → Prop} {r : FormulaCrua → Bool} {b : Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (hr : ∀ f, r f = true → decideSAT f = b) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ r f = true) := by
  obtain ⟨g, ⟨G⟩, hg⟩ := hS
  refine ⟨comAtalho r b g, o_atalho_na_fita b R G, ?_⟩
  rintro f (h | h)
  · exact comAtalho_acerta hr f (Or.inr (hg f h))
  · exact comAtalho_acerta hr f (Or.inl h)

/-- ★ **A FRONTEIRA SE COLA NO CORTE**: para todo corte `r` com TM2 polinomial, `AFronteira` vale se e
só se as duas metades do corte são decididas na fita. -/
theorem a_fronteira_se_cola_no_corte {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    AFronteira ↔
      (DecideNaFitaEm (fun f => r f = true) ∧ DecideNaFitaEm (fun f => r f = false)) := by
  constructor
  · rintro ⟨M⟩
    exact ⟨⟨decideSAT, ⟨M⟩, fun _ _ => rfl⟩, ⟨decideSAT, ⟨M⟩, fun _ _ => rfl⟩⟩
  · rintro ⟨⟨d₁, ⟨D₁⟩, h₁⟩, ⟨d₂, ⟨D₂⟩, h₂⟩⟩
    obtain ⟨N⟩ := o_corte_na_fita R D₁ D₂
    have hfun : escolhePeloCorte r d₁ d₂ = decideSAT := by
      funext f
      unfold escolhePeloCorte
      cases h : r f
      · simpa using h₂ f h
      · simpa using h₁ f h
    unfold AFronteira
    rw [← hfun]
    exact ⟨N⟩

/-! ## O pombo e as setas -/

/-- [DEF] O pombo canônico: a fórmula é literalmente `pomboCruo k` para algum `k`. -/
def OPombo (f : FormulaCrua) : Prop := ∃ k, pomboCruo k = f

/-- [DEF] As setas: toda cláusula tem até dois lados (o triângulo aberto, 2-SAT). -/
def AsSetas (f : FormulaCrua) : Prop := ∀ C ∈ f, C.length ≤ 2

/-- O pombo canônico é decidido na fita: o atalho do reconhecedor sobre a classe vazia. -/
theorem o_pombo_na_fita : DecideNaFitaEm OPombo := by
  obtain ⟨R⟩ := OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_tem_maquina
  obtain ⟨d, hd, h⟩ := toda_familia_reconhecivel_soma (S := fun _ => False) R
    (fun _ hf => decideSAT_de_aceitaNoLaco hf)
    ⟨aceitaNoLaco, ⟨R⟩, fun _ hf => False.elim hf⟩
  exact ⟨d, hd, fun f hf => h f (Or.inr ((aceitaNoLaco_eq_true_iff f).mpr hf))⟩

/-- As setas são decididas na fita pela máquina das setas (`TGLExt.AMaquinaDasSetas`). -/
theorem as_setas_na_fita : DecideNaFitaEm AsSetas :=
  ⟨TGLExt.ALeituraDasSetas.leSetas, ⟨TGLExt.AMaquinaDasSetas.aMaquinaDasSetas⟩,
    fun f hf => TGLExt.ALeituraDasSetas.a_leitura_das_setas_le_o_sentido f hf⟩

/-- ★ **O POMBO SOMA A TODA CLASSE**: toda classe decidida na fita continua decidida com o pombo
canônico somado. -/
theorem o_pombo_soma_a_toda_classe {S : FormulaCrua → Prop} (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ OPombo f) := by
  obtain ⟨R⟩ := OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_tem_maquina
  obtain ⟨d, hd, h⟩ := toda_familia_reconhecivel_soma R
    (fun _ hf => decideSAT_de_aceitaNoLaco hf) hS
  refine ⟨d, hd, ?_⟩
  rintro f (hf | hf)
  · exact h f (Or.inl hf)
  · exact h f (Or.inr ((aceitaNoLaco_eq_true_iff f).mpr hf))

/-- [DEF] O decisor das setas e do pombo: o reconhecedor do pombo na frente, a leitura das
setas no resto. -/
def decideSetasEPombo : FormulaCrua → Bool :=
  comAtalho aceitaNoLaco false TGLExt.ALeituraDasSetas.leSetas

/-- `decideSetasEPombo` tem TM2 de tempo polinomial com a fórmula na entrada. -/
theorem a_maquina_das_setas_e_do_pombo :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSetasEPombo) := by
  obtain ⟨R⟩ := OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_tem_maquina
  exact o_atalho_na_fita false R TGLExt.AMaquinaDasSetas.aMaquinaDasSetas

/-- `decideSetasEPombo` escreve o bit SAT certo nas setas e no pombo. -/
theorem decideSetasEPombo_acerta (f : FormulaCrua) (h : AsSetas f ∨ OPombo f) :
    decideSetasEPombo f = decideSAT f := by
  have hr : ∀ g, aceitaNoLaco g = true → decideSAT g = false :=
    fun _ hg => decideSAT_de_aceitaNoLaco hg
  rcases h with h | h
  · exact comAtalho_acerta hr f
      (Or.inr (TGLExt.ALeituraDasSetas.a_leitura_das_setas_le_o_sentido f h))
  · exact comAtalho_acerta hr f (Or.inl ((aceitaNoLaco_eq_true_iff f).mpr h))

/-- ★ **AS SETAS E O POMBO NUMA SÓ MÁQUINA**: uma TM2 de tempo polinomial, recebendo só a fórmula,
escreve o bit SAT certo em toda fórmula de até dois lados por cláusula e em todo `pomboCruo k`. -/
theorem as_setas_e_o_pombo_numa_so_maquina :
    ∃ d : FormulaCrua → Bool,
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
        ∀ f, AsSetas f ∨ OPombo f → d f = decideSAT f :=
  ⟨decideSetasEPombo, a_maquina_das_setas_e_do_pombo, decideSetasEPombo_acerta⟩

/-- O pombo nunca é a fórmula vazia. -/
theorem pomboCruo_ne_nil (k : ℕ) : pomboCruo k ≠ [] := by
  intro h
  have hm := pomboCruo_tem_clausula k
  rw [h] at hm
  simp at hm

/-- ★ **A SOMA É MAIOR QUE AS PARTES**: a fórmula vazia é das setas, é satisfazível e não é do pombo;
`pomboCruo 2` é do pombo e não é das setas (tem cláusula de quatro lados). -/
theorem a_soma_e_maior_que_as_partes :
    (AsSetas [] ∧ ¬ OPombo [] ∧ decideSAT [] = true) ∧ (OPombo (pomboCruo 2) ∧ ¬ AsSetas (pomboCruo 2)) := by
  refine ⟨⟨fun _ hC => by simp at hC, ?_, decideSAT_da_formula_vazia⟩, ⟨⟨2, rfl⟩, ?_⟩⟩
  · rintro ⟨k, hk⟩
    exact pomboCruo_ne_nil k hk
  · intro h
    have hm := pomboCruo_tem_clausula 2
    have h4 := clausulaCrua_mem_length hm
    have h2 := h _ hm
    omega

/-! ## A tautologia à frente -/

/-- [DEF] Uma cláusula tautológica: alguma letra aparece com os dois sinais. -/
def Tautologica (T : List (ℕ × Bool)) : Prop := ∃ v, (v, true) ∈ T ∧ (v, false) ∈ T

/-- A tautologia à frente não muda a satisfatibilidade crua. -/
theorem satcru_tautologia {T : List (ℕ × Bool)} (hT : Tautologica T) (f : FormulaCrua) :
    SATcru (T :: f) ↔ SATcru f := by
  obtain ⟨v, hv₁, hv₀⟩ := hT
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨x, fun C hC => hx C (List.mem_cons_of_mem _ hC)⟩
  · rintro ⟨x, hx⟩
    refine ⟨x, fun C hC => ?_⟩
    rcases List.mem_cons.mp hC with rfl | hC
    · cases h : x v with
      | false => exact ⟨(v, false), hv₀, h⟩
      | true => exact ⟨(v, true), hv₁, h⟩
    · exact hx C hC

/-- A tautologia à frente não muda o bit SAT. -/
theorem decideSAT_tautologia {T : List (ℕ × Bool)} (hT : Tautologica T) (f : FormulaCrua) :
    decideSAT (T :: f) = decideSAT f := by
  classical
  have hs : satisfazivel (T :: f) ↔ satisfazivel f := by
    simpa only [TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru] using satcru_tautologia hT f
  unfold decideSAT
  exact decide_eq_decide.mpr hs

/-- A fita da fórmula com a cláusula `T` à frente: a fita de `T` seguida da fita da fórmula. -/
theorem codificaSoFormula_com_clausula (T : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (T :: f) = codificaClausula T ++ codificaSoFormula f := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, List.append_assoc]

/-- A cláusula `T` à frente tem TM2 de tempo polinomial: a constante `codificaClausula T` junto com a
cópia da fita. -/
theorem a_clausula_a_frente_tem_maquina (T : List (ℕ × Bool)) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => T :: f)) := by
  obtain ⟨W⟩ := a_constante_tem_maquina idFitaFormula (codificaClausula T)
  exact ⟨trocaSaida (junta W idFitaFormula) (fun f => (codificaSoFormula_com_clausula T f).symm)⟩

/-- ★ **TODO ATALHO QUE PERDE UMA TAUTOLOGIA NÃO MOVE A FRONTEIRA**: se o atalho `S` não aceita
nenhuma fórmula começada pela cláusula tautológica `T`, decidir fora de `S` é `AFronteira`. -/
theorem todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira (S : FormulaCrua → Prop)
    (T : List (ℕ × Bool)) (hT : Tautologica T) (hS : ∀ f, ¬ S (T :: f)) :
    AFronteiraForaDe S ↔ AFronteira := by
  obtain ⟨P⟩ := a_clausula_a_frente_tem_maquina T
  exact a_fronteira_fora_do_atalho_por_fuga S (fun f => T :: f) P (decideSAT_tautologia hT) hS

/-- [DEF] A tautologia de `ℓ + 2` lados: `x₀ ∨ ¬x₀ ∨ … ∨ ¬x₀`. -/
def tautologiaDeLados (ℓ : ℕ) : List (ℕ × Bool) := (0, true) :: List.replicate (ℓ + 1) (0, false)

theorem tautologiaDeLados_tautologica (ℓ : ℕ) : Tautologica (tautologiaDeLados ℓ) :=
  ⟨0, by simp [tautologiaDeLados], by simp [tautologiaDeLados]⟩

theorem tautologiaDeLados_length (ℓ : ℕ) : (tautologiaDeLados ℓ).length = ℓ + 2 := by
  simp [tautologiaDeLados]

/-- [DEF] O atalho perde o comprimento `n`: nenhuma fórmula que ele aceita tem cláusula de `n` lados. -/
def PerdeOComprimento (S : FormulaCrua → Prop) (n : ℕ) : Prop :=
  ∀ f, S f → ∀ C ∈ f, C.length ≠ n

/-- A soma de dois atalhos que perdem o comprimento `n` também o perde. -/
theorem PerdeOComprimento.soma {S T : FormulaCrua → Prop} {n : ℕ} (hS : PerdeOComprimento S n)
    (hT : PerdeOComprimento T n) : PerdeOComprimento (fun f => S f ∨ T f) n := by
  rintro f (h | h)
  · exact hS f h
  · exact hT f h

/-- ★ **NENHUM ATALHO QUE PERDE UM COMPRIMENTO MOVE A FRONTEIRA**: se nenhuma fórmula aceita tem
cláusula de `n ≥ 2` lados, decidir fora do atalho é `AFronteira`. -/
theorem nenhum_atalho_que_perde_um_comprimento_move_a_fronteira {S : FormulaCrua → Prop} {n : ℕ}
    (hn : 2 ≤ n) (hS : PerdeOComprimento S n) : AFronteiraForaDe S ↔ AFronteira := by
  obtain ⟨ℓ, rfl⟩ : ∃ ℓ, n = ℓ + 2 := ⟨n - 2, by omega⟩
  refine todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira S (tautologiaDeLados ℓ)
    (tautologiaDeLados_tautologica ℓ) ?_
  intro f hf
  exact hS _ hf (tautologiaDeLados ℓ) (by simp) (tautologiaDeLados_length ℓ)

/-- As setas perdem o comprimento três. -/
theorem as_setas_perdem_tres : PerdeOComprimento AsSetas 3 := by
  intro _ hf C hC h
  have := hf C hC
  omega

/-- O pombo perde todo comprimento ímpar. -/
theorem o_pombo_perde_os_impares (n : ℕ) (hn : n % 2 = 1) : PerdeOComprimento OPombo n := by
  rintro f ⟨k, rfl⟩ C hC h
  have := clausulaCrua_mem_length hC
  omega

/-- ★ **FORA DAS SETAS E DO POMBO É A FRONTEIRA**: uma TM2 polinomial que escreva o bit SAT certo em
toda fórmula que não é das setas nem do pombo existe se e só se `AFronteira`. -/
theorem fora_das_setas_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f) ↔ AFronteira :=
  nenhum_atalho_que_perde_um_comprimento_move_a_fronteira (n := 3) (by omega)
    (PerdeOComprimento.soma as_setas_perdem_tres (o_pombo_perde_os_impares 3 rfl))

/-- ★ **O RESTO DO ATALHO É A FRONTEIRA**: existe um resto `g` com TM2 polinomial tal que o decisor
com o atalho do pombo na frente acerta toda fórmula se e só se `AFronteira`. -/
theorem o_resto_do_atalho_e_a_fronteira :
    (∃ g : FormulaCrua → Bool,
        Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida g) ∧
          ∀ f, comAtalho aceitaNoLaco false g f = decideSAT f) ↔ AFronteira := by
  constructor
  · rintro ⟨g, ⟨G⟩, hg⟩
    obtain ⟨R⟩ := OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_tem_maquina
    obtain ⟨D⟩ := o_atalho_na_fita false R G
    have hfun : comAtalho aceitaNoLaco false g = decideSAT := funext hg
    unfold AFronteira
    rw [← hfun]
    exact ⟨D⟩
  · rintro ⟨M⟩
    exact ⟨decideSAT, ⟨M⟩, fun f =>
      comAtalho_acerta (fun _ hf => decideSAT_de_aceitaNoLaco hf) f (Or.inr rfl)⟩

end TGLExt.OAtalhoNaFita
