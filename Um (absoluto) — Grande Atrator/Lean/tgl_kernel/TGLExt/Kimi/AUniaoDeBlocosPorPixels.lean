import TGLExt.Kimi.AParedeDoViesNaParidade
import TGLExt.Kimi.AQuebraDaSimetriaPorPixel

set_option autoImplicit false

/-!
# União de blocos de igualdade e pixels falsos

Os blocos são unidos por `flatMap`, com índices globalmente sem repetição.  O custo médio se decompõe
em uma contribuição independente por bloco.  Nenhuma máquina ou fronteira é afirmada.
-/

noncomputable section

namespace TGLExt.Kimi.AUniaoDeBlocosPorPixels

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AParedeDoViesNaParidade
open TGLExt.Kimi.AQuebraDaSimetriaPorPixel

/-- A união das duas cláusulas de igualdade de cada bloco. -/
def formulaBlocos {n : ℕ} (bs : List (Fin n × Fin n)) : CNF n :=
  bs.flatMap fun b => clausulasIgualdade b.1 b.2

/-- A contribuição esperada de um bloco de igualdade. -/
def custoDoBloco {n : ℕ} (p : Fin n → ℝ) (b : Fin n × Fin n) : ℝ :=
  p b.1 * (1 - p b.2) + (1 - p b.1) * p b.2

/-- A não repetição global implica que as duas letras de cada bloco são distintas. -/
private theorem letras_bloco_diferentes {n : ℕ} {bs : List (Fin n × Fin n)} {b : Fin n × Fin n}
    (h : (bs.flatMap fun b => [b.1, b.2]).Nodup) (hb : b ∈ bs) : b.1 ≠ b.2 := by
  have hb' := (List.nodup_flatMap.mp h).1 b hb
  simpa using hb'

/-- Toda cláusula da união tem suas duas letras distintas. -/
private theorem clausulas_formulaBlocos_nodup {n : ℕ} (bs : List (Fin n × Fin n))
    (h : (bs.flatMap fun b => [b.1, b.2]).Nodup) :
    ∀ C ∈ formulaBlocos bs, (C.map Literal.var).Nodup := by
  intro C hC
  unfold formulaBlocos at hC
  obtain ⟨b, hb, hCb⟩ := List.mem_flatMap.mp hC
  have hne := letras_bloco_diferentes h hb
  simp [clausulasIgualdade] at hCb
  rcases hCb with rfl | rfl <;> simp [hne]

/-- O produto das falhas das duas cláusulas de um bloco. -/
private theorem produtos_clausulasIgualdade {n : ℕ} (p : Fin n → ℝ) (i j : Fin n) :
    ((clausulasIgualdade i j).map fun C => (C.map (probabilidadeDeFalha p)).prod).sum =
      p i * (1 - p j) + (1 - p i) * p j := by
  simp [clausulasIgualdade, probabilidadeDeFalha]

/-- O custo médio da união é a soma das contribuições dos blocos. -/
theorem custoMedio_formulaBlocos {n : ℕ} (p : Fin n → ℝ) (bs : List (Fin n × Fin n))
    (h : (bs.flatMap fun b => [b.1, b.2]).Nodup) (x : Fin n → Bool) :
    custoMedio p (formulaBlocos bs) x = (bs.map fun b => custoDoBloco p b).sum := by
  rw [custoMedio_como_soma_de_produtos p (formulaBlocos bs)
    (clausulas_formulaBlocos_nodup bs h) x]
  induction bs with
  | nil => simp [formulaBlocos]
  | cons b bs ih =>
      have htail : (bs.flatMap fun b => [b.1, b.2]).Nodup := by
        apply List.Nodup.of_append_right (l₁ := [b.1, b.2])
        simpa only [List.flatMap_cons] using h
      have ih' := ih htail
      unfold formulaBlocos at ih'
      simp only [formulaBlocos, List.flatMap_cons, List.map_append, List.sum_append,
        List.map_cons, List.sum_cons]
      rw [produtos_clausulasIgualdade, ih']
      rfl

/-- A atribuição toda falsa satisfaz toda união de blocos de igualdade. -/
theorem sat_formulaBlocos {n : ℕ} (bs : List (Fin n × Fin n)) : SAT (formulaBlocos bs) := by
  refine ⟨fun _ => false, ?_⟩
  intro C hC
  unfold formulaBlocos at hC
  obtain ⟨b, _, hCb⟩ := List.mem_flatMap.mp hC
  simp [clausulasIgualdade] at hCb
  rcases hCb with rfl | rfl <;> simp [satisfeita, Literal.vale]

/-- Viés zero nas letras dos blocos fixos e uniforme nas demais coordenadas. -/
def viesFixadoNosBlocos {n : ℕ} (fixos : List (Fin n × Fin n)) : Fin n → ℝ :=
  fun i => if i ∈ fixos.flatMap (fun b => [b.1, b.2]) then 0 else 1 / 2

/-- As duas letras de um bloco pertencem à lista global de índices. -/
private theorem letras_mem_indices {n : ℕ} {bs : List (Fin n × Fin n)} {b : Fin n × Fin n}
    (hb : b ∈ bs) :
    b.1 ∈ bs.flatMap (fun b => [b.1, b.2]) ∧ b.2 ∈ bs.flatMap (fun b => [b.1, b.2]) := by
  constructor <;> apply List.mem_flatMap.mpr <;> exact ⟨b, hb, by simp⟩

/-- Fixar as duas letras zera a contribuição de um bloco fixo. -/
private theorem custoDoBloco_fixado {n : ℕ} (fixos : List (Fin n × Fin n)) (b : Fin n × Fin n)
    (hb : b ∈ fixos) : custoDoBloco (viesFixadoNosBlocos fixos) b = 0 := by
  obtain ⟨hb1, hb2⟩ := letras_mem_indices hb
  norm_num [custoDoBloco, viesFixadoNosBlocos, hb1, hb2]

/-- Um bloco do sufixo não toca o prefixo e conserva sua contribuição uniforme `1/2`. -/
private theorem custoDoBloco_restante {n : ℕ} (fixos restantes : List (Fin n × Fin n))
    (b : Fin n × Fin n) (hb : b ∈ restantes)
    (h : ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup) :
    custoDoBloco (viesFixadoNosBlocos fixos) b = 1 / 2 := by
  obtain ⟨hb1, hb2⟩ := letras_mem_indices hb
  have hdis : List.Disjoint (fixos.flatMap fun b => [b.1, b.2])
      (restantes.flatMap fun b => [b.1, b.2]) := by
    apply List.disjoint_of_nodup_append
    simpa only [List.flatMap_append] using h
  have hn1 : b.1 ∉ fixos.flatMap (fun b => [b.1, b.2]) := by
    intro hm
    exact (List.disjoint_left.mp hdis) hm hb1
  have hn2 : b.2 ∉ fixos.flatMap (fun b => [b.1, b.2]) := by
    intro hm
    exact (List.disjoint_left.mp hdis) hm hb2
  norm_num [custoDoBloco, viesFixadoNosBlocos, hn1, hn2]

/-- A soma de uma constante real sobre uma lista é o comprimento vezes a constante. -/
private theorem soma_constante {α : Type} (l : List α) (c : ℝ) :
    (l.map fun _ => c).sum = (l.length : ℝ) * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.cast_add, Nat.cast_one]
      ring

/-- Fixar um prefixo de blocos zera esse prefixo e deixa `1/2` por bloco restante. -/
theorem custoMedio_prefixo_blocos_fixos {n : ℕ} (fixos restantes : List (Fin n × Fin n))
    (h : ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup) (x : Fin n → Bool) :
    custoMedio (viesFixadoNosBlocos fixos) (formulaBlocos (fixos ++ restantes)) x =
      (restantes.length : ℝ) / 2 := by
  rw [custoMedio_formulaBlocos _ _ h x, List.map_append, List.sum_append]
  have hf : (fixos.map fun b => custoDoBloco (viesFixadoNosBlocos fixos) b) =
      fixos.map (fun _ => (0 : ℝ)) := by
    apply List.map_congr_left
    intro b hb
    exact custoDoBloco_fixado fixos b hb
  have hr : (restantes.map fun b => custoDoBloco (viesFixadoNosBlocos fixos) b) =
      restantes.map (fun _ => (1 / 2 : ℝ)) := by
    apply List.map_congr_left
    intro b hb
    exact custoDoBloco_restante fixos restantes b hb h
  rw [hf, hr, soma_constante, soma_constante]
  ring

/-- Fixar todos os blocos exceto o último deixa custo exatamente `1/2`. -/
theorem custoMedio_todos_menos_um {n : ℕ} (fixos : List (Fin n × Fin n)) (b : Fin n × Fin n)
    (h : ((fixos ++ [b]).flatMap fun b => [b.1, b.2]).Nodup) (x : Fin n → Bool) :
    custoMedio (viesFixadoNosBlocos fixos) (formulaBlocos (fixos ++ [b])) x = 1 / 2 := by
  rw [custoMedio_prefixo_blocos_fixos fixos [b] h x]
  norm_num

/-- Em particular, fixar todos os blocos exceto um entra estritamente abaixo de um. -/
theorem custoMedio_todos_menos_um_menor_um {n : ℕ} (fixos : List (Fin n × Fin n))
    (b : Fin n × Fin n) (h : ((fixos ++ [b]).flatMap fun b => [b.1, b.2]).Nodup)
    (x : Fin n → Bool) :
    custoMedio (viesFixadoNosBlocos fixos) (formulaBlocos (fixos ++ [b])) x < 1 := by
  rw [custoMedio_todos_menos_um fixos b h x]
  norm_num

#print axioms custoMedio_formulaBlocos
#print axioms custoMedio_prefixo_blocos_fixos
#print axioms custoMedio_todos_menos_um_menor_um
#print axioms sat_formulaBlocos

end TGLExt.Kimi.AUniaoDeBlocosPorPixels
