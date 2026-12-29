import TGLExt.TraducaoTuring

set_option autoImplicit false

/-!
# A PARIDADE DOS NOMES NÃO DECIDE; NO POSTO ATÉ UM, DECIDE
  [TGLExt — candidato da v421, 24/12/2026; conferência da resposta do Qwen local consultado pelo Kimi
   (`kimi_v421/consulta_qwen_mensagens_setas_resposta.json`)]

O Kimi perguntou ao Qwen local qual mensagem finita cada seta do grafo de incidência transporta para
calcular, só com a fórmula na fita, o bit «há Nome». A resposta propõe uma mensagem de 4 bits
(`Fin 2 × Fin 2`), composta por soma módulo 2, com o bit lido igual a uma paridade, e diz que a
correção nos insatisfazíveis e a cota geral não foram provadas.

Esta pedra põe essa proposta à prova, no tipo do kernel (`CNF`, `satisfeita`, `SAT` de
`TGLExt.TraducaoTuring`):

* `o_nome_existe_sse_ha_nomes`: `SAT φ` se e só se o número de Nomes (palavras que satisfazem a fórmula)
  é positivo.
* ★★ PAREDE `a_paridade_dos_nomes_nao_decide`: nenhuma função da paridade do número de Nomes decide `SAT`.
  Em uma letra, a fórmula vazia tem 2 Nomes e a fórmula com a cláusula vazia tem 0; as duas têm paridade
  par e só a primeira tem Nome.
* ★★ `no_posto_ate_um_a_paridade_decide`: quando a fórmula tem no máximo um Nome (o posto até um do
  kernel, `OLeitorDoNomeProprio`), a paridade decide: `nomes φ % 2 = 1 ↔ SAT φ`.
* `a_soma_de_mensagens_nulas_e_nula`: soma módulo 2 de mensagens que partem de `(0, 0)` nas folhas fica
  `(0, 0)`; uma propagação assim lê o mesmo bit em toda fórmula.

Leitura: a mensagem de paridade só serve sob a promessa de posto até um, que é o ponto aberto «nome
próprio na fita». Fora dela a paridade perde a distinção entre o Nome repetido e o zero. Não move
`AFronteira`. Sem sorry, sem axiom.
-/

namespace Fronteira418.ParidadeDasSetas

open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- A palavra `x` é Nome da fórmula: satisfaz toda cláusula. -/
def EhNome (φ : CNF n) (x : Fin n → Bool) : Bool := φ.all (fun C => satisfeita C x)

/-- O número de Nomes da fórmula. -/
def nomes (φ : CNF n) : ℕ := (Finset.univ.filter (fun x : Fin n → Bool => EhNome φ x = true)).card

theorem ehNome_sse (φ : CNF n) (x : Fin n → Bool) :
    EhNome φ x = true ↔ ∀ C ∈ φ, satisfeita C x = true := by
  simp [EhNome, List.all_eq_true]

/-- `SAT φ` se e só se há pelo menos um Nome. -/
theorem o_nome_existe_sse_ha_nomes (φ : CNF n) : SAT φ ↔ 0 < nomes φ := by
  unfold nomes SAT
  rw [Finset.card_pos]
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨x, Finset.mem_filter.2 ⟨Finset.mem_univ x, (ehNome_sse φ x).2 hx⟩⟩
  · rintro ⟨x, hx⟩
    exact ⟨x, (ehNome_sse φ x).1 (Finset.mem_filter.1 hx).2⟩

/-- ★★ **NO POSTO ATÉ UM, A PARIDADE DECIDE.** -/
theorem no_posto_ate_um_a_paridade_decide (φ : CNF n) (h : nomes φ ≤ 1) :
    nomes φ % 2 = 1 ↔ SAT φ := by
  rw [o_nome_existe_sse_ha_nomes]
  obtain hk | hk : nomes φ = 0 ∨ nomes φ = 1 := by omega
  · rw [hk]; simp
  · rw [hk]; simp

/-- A fórmula vazia em uma letra: toda palavra é Nome. -/
def formulaVazia : CNF 1 := []

/-- A fórmula com a cláusula vazia em uma letra: nenhuma palavra é Nome. -/
def formulaDaClausulaVazia : CNF 1 := [[]]

theorem nomes_formulaVazia : nomes formulaVazia = 2 := by
  simp [nomes, EhNome, formulaVazia]

theorem nomes_formulaDaClausulaVazia : nomes formulaDaClausulaVazia = 0 := by
  simp [nomes, EhNome, formulaDaClausulaVazia, satisfeita]

theorem sat_formulaVazia : SAT formulaVazia :=
  ⟨fun _ => true, by simp [formulaVazia]⟩

theorem nao_sat_formulaDaClausulaVazia : ¬ SAT formulaDaClausulaVazia := by
  rintro ⟨x, hx⟩
  have h := hx [] (by simp [formulaDaClausulaVazia])
  simp [satisfeita] at h

/-- ★★ **PAREDE: A PARIDADE DOS NOMES NÃO DECIDE.** Nenhuma função da paridade do número de Nomes
acerta `SAT` em toda fórmula. -/
theorem a_paridade_dos_nomes_nao_decide :
    ¬ ∃ g : ℕ → Bool, ∀ (m : ℕ) (φ : CNF m), (g (nomes φ % 2) = true ↔ SAT φ) := by
  rintro ⟨g, hg⟩
  have h1 := hg 1 formulaVazia
  have h0 := hg 1 formulaDaClausulaVazia
  rw [nomes_formulaVazia] at h1
  rw [nomes_formulaDaClausulaVazia] at h0
  have ht : g 0 = true := h1.2 sat_formulaVazia
  exact nao_sat_formulaDaClausulaVazia (h0.1 ht)

/-- A soma módulo 2 de mensagens que partem de `(0, 0)` fica `(0, 0)`. -/
theorem a_soma_de_mensagens_nulas_e_nula (l : List (Fin 2 × Fin 2)) (h : ∀ m ∈ l, m = 0) :
    l.sum = 0 :=
  List.sum_eq_zero h

end Fronteira418.ParidadeDasSetas
