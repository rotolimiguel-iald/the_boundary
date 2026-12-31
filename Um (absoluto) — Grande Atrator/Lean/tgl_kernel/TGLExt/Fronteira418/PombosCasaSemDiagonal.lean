import TGLExt.Fronteira418.PombosNegativosSerial

/-!
# A casa dos pombos sem a diagonal, na fita crua (peça do Qwen, v419; absorvida em 31/12/2026)

Origem: branch local `v419-pecas` do Qwen (20–22/12/2026), nunca enviada ao GitHub; chegou na pasta de
workspace baixada pelo operador em 31/12. O rascunho não compilava; aqui ele está reescrito até teorema,
com os enunciados conferidos (o cartão vale para TODO `p`, inclusive `p = 0`, e o exemplo mínimo foi
corrigido: um pombo em dois buracos não tem par negativo nenhum).

`PombosNaFita418.ADiagonalDosNegativos` mostrou que a família tipada `phpCNF p b` carrega os pares
`(u, u)` — cláusulas `¬u ∨ ¬u` — e por isso se refuta para todo `b` com `p ≥ 1`. A casa dos pombos
verdadeira pede os pares com `u ≠ v`; na forma tipada ela está selada como `Fronteira418.QWEN.phpVerdadeira`.
Este módulo escreve a mesma casa na fita crua da ponte (`verificaNaFita`) e fecha os dois lados:

* `paresNegativosSemDiagonal`: os pares `(u, v)` com `u % b = v % b` e `u ≠ v`;
* `sem_diagonal_mora_na_com_diagonal`: toda cláusula da casa sem diagonal está na casa com diagonal;
* ★ `a_testemunha_da_casa_passa`, ★ `a_casa_tem_nome_quando_espaco_ha`: com `p ≤ b`, `bitsDaCasa p b`
  (o pombo `i` no buraco `i`) passa;
* ★ `a_casa_nao_tem_nome_quando_falta_espaco`: com `b < p`, nenhuma testemunha passa — a testemunha
  induz `f : Fin p → Fin b`, que não é injetiva (`Fintype.card_le_of_injective`), e a cláusula do par
  colidente não bate;
* ★ `decideSAT_casa_exatamente_quando`: o bit público da casa é `decide (p ≤ b)`, para todo `p` e `b`;
* `um_pombo_dois_buracos_forma`, `dois_pombos_um_buraco_sem_nome`: os exemplos mínimos, por extenso.

Leitura franca: o lado difícil aqui é cardinal, não de resolução. A cota de Haken para resolução nesta
casa é [KNOWN] e não está tipada no kernel. Nada aqui move `AFronteira`, que segue [OPEN]: a resposta da
família é a comparação `p ≤ b`, lida dos parâmetros, não da fórmula sozinha.

Sem sorry, sem axioma novo.
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-- Os pares negativos **sem a diagonal**: mesmo buraco (`u % b = v % b`) e índices distintos. -/
def paresNegativosSemDiagonal (n b : ℕ) : List (List (ℕ × Bool)) :=
  ((List.range n) ×ˢ (List.range n)).filterMap fun uv =>
    if uv.1 % b = uv.2 % b ∧ uv.1 ≠ uv.2 then
      some [(uv.1, false), (uv.2, false)]
    else
      none

/-- Pertencer à casa sem diagonal, por extenso. -/
theorem mem_paresNegativosSemDiagonal {n b : ℕ} {C : List (ℕ × Bool)} :
    C ∈ paresNegativosSemDiagonal n b ↔
      ∃ u v, u < n ∧ v < n ∧ u % b = v % b ∧ u ≠ v ∧ C = [(u, false), (v, false)] := by
  unfold paresNegativosSemDiagonal
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨⟨u, v⟩, huv, h⟩
    rw [List.mem_product, List.mem_range, List.mem_range] at huv
    by_cases hc : u % b = v % b ∧ u ≠ v
    · rw [if_pos hc] at h
      exact ⟨u, v, huv.1, huv.2, hc.1, hc.2, (Option.some.inj h).symm⟩
    · rw [if_neg hc] at h
      exact absurd h (by simp)
  · rintro ⟨u, v, hu, hv, hm, hne, rfl⟩
    refine ⟨(u, v), ?_, ?_⟩
    · rw [List.mem_product, List.mem_range, List.mem_range]
      exact ⟨hu, hv⟩
    · rw [if_pos ⟨hm, hne⟩]

/-- Pertencer à casa com diagonal, por extenso. -/
theorem mem_paresNegativosSerial {n b : ℕ} {C : List (ℕ × Bool)} :
    C ∈ paresNegativosSerial n b ↔
      ∃ u v, u < n ∧ v < n ∧ u % b = v % b ∧ C = [(u, false), (v, false)] := by
  unfold paresNegativosSerial
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨⟨u, v⟩, huv, h⟩
    rw [List.mem_product, List.mem_range, List.mem_range] at huv
    by_cases hc : u % b = v % b
    · rw [if_pos hc] at h
      exact ⟨u, v, huv.1, huv.2, hc, (Option.some.inj h).symm⟩
    · rw [if_neg hc] at h
      exact absurd h (by simp)
  · rintro ⟨u, v, hu, hv, hm, rfl⟩
    refine ⟨(u, v), ?_, ?_⟩
    · rw [List.mem_product, List.mem_range, List.mem_range]
      exact ⟨hu, hv⟩
    · rw [if_pos hm]

/-- Toda cláusula da casa sem diagonal mora na casa com diagonal (sai só o par `(u, u)`). -/
theorem sem_diagonal_mora_na_com_diagonal (n b : ℕ) :
    ∀ C ∈ paresNegativosSemDiagonal n b, C ∈ paresNegativosSerial n b := by
  intro C hC
  obtain ⟨u, v, hu, hv, hm, _, rfl⟩ := mem_paresNegativosSemDiagonal.mp hC
  exact mem_paresNegativosSerial.mpr ⟨u, v, hu, hv, hm, rfl⟩

/-- Os blocos positivos, por extenso. -/
theorem mem_positivosPHPSerial {p b : ℕ} {C : List (ℕ × Bool)} :
    C ∈ positivosPHPSerial p b ↔ ∃ i, i < p ∧ C = blocoPHPSerial b (b * i) := by
  unfold positivosPHPSerial
  rw [List.mem_map]
  constructor
  · rintro ⟨i, hi, rfl⟩
    exact ⟨i, List.mem_range.mp hi, rfl⟩
  · rintro ⟨i, hi, rfl⟩
    exact ⟨i, List.mem_range.mpr hi, rfl⟩

/-- As letras de um bloco, por extenso. -/
theorem mem_blocoPHPSerial {b base : ℕ} {l : ℕ × Bool} :
    l ∈ blocoPHPSerial b base ↔ ∃ j, j < b ∧ l = (base + j, true) := by
  unfold blocoPHPSerial
  rw [List.mem_map]
  constructor
  · rintro ⟨j, hj, rfl⟩
    exact ⟨j, List.mem_range.mp hj, rfl⟩
  · rintro ⟨j, hj, rfl⟩
    exact ⟨j, List.mem_range.mpr hj, rfl⟩

/-- A testemunha da casa com espaço: a letra `k` (pombo `k / b`, buraco `k % b`) é verdadeira
exatamente quando o pombo e o buraco coincidem. -/
def bitsDaCasa (p b : ℕ) : List Bool :=
  List.ofFn fun k : Fin (p * b) => k.val / b == k.val % b

/-- O bit `k` da testemunha da casa. -/
theorem bitsDaCasa_getElem? (p b k : ℕ) :
    (bitsDaCasa p b)[k]? = if k < p * b then some (k / b == k % b) else none := by
  unfold bitsDaCasa
  rw [List.getElem?_ofFn]
  split_ifs <;> rfl

/-- O bloco do pombo `i` tem a letra `b·i + i` verdadeira, quando `i < p ≤ b`. -/
theorem o_bloco_e_cumprido {p b : ℕ} (hb : p ≤ b) (i : ℕ) (hi : i < p) :
    (bitsDaCasa p b)[b * i + i]? = some true := by
  have hb0 : 0 < b := by omega
  have hlt : b * i + i < p * b := by
    have : b * i + b ≤ p * b := by
      have := Nat.mul_le_mul_left b (show i + 1 ≤ p by omega)
      rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm b p] at this
      exact this
    omega
  rw [bitsDaCasa_getElem?, if_pos hlt]
  have h1 : (b * i + i) / b = i := by
    rw [Nat.add_comm, Nat.add_mul_div_left _ _ hb0, Nat.div_eq_of_lt (by omega), Nat.zero_add]
  have h2 : (b * i + i) % b = i := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  rw [h1, h2]
  simp

/-- Duas letras verdadeiras no mesmo buraco são a mesma letra. -/
theorem duas_verdadeiras_mesmo_resto {p b : ℕ} {u v : ℕ}
    (hus : (bitsDaCasa p b)[u]? = some true)
    (hvs : (bitsDaCasa p b)[v]? = some true)
    (hmod : u % b = v % b) : u = v := by
  rw [bitsDaCasa_getElem?] at hus hvs
  split_ifs at hus hvs with hu hv
  have hu' : u / b = u % b := by simpa using hus
  have hv' : v / b = v % b := by simpa using hvs
  have h1 := Nat.div_add_mod u b
  have h2 := Nat.div_add_mod v b
  rw [hu', hmod] at h1
  rw [hv'] at h2
  omega

/-- ★ A testemunha da casa com espaço passa na verificação: o pombo `i` no buraco `i`. -/
theorem a_testemunha_da_casa_passa (p b : ℕ) (hb : p ≤ b) :
    verificaNaFita (positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b) (bitsDaCasa p b)
      = true := by
  unfold verificaNaFita
  rw [List.all_eq_true]
  intro C hC
  rw [List.any_eq_true]
  rcases List.mem_append.mp hC with hpos | hneg
  · obtain ⟨i, hi, rfl⟩ := mem_positivosPHPSerial.mp hpos
    refine ⟨(b * i + i, true), mem_blocoPHPSerial.mpr ⟨i, by omega, rfl⟩, ?_⟩
    rw [o_bloco_e_cumprido hb i hi]
    rfl
  · obtain ⟨u, v, hu, hv, hm, hne, rfl⟩ := mem_paresNegativosSemDiagonal.mp hneg
    have eu := bitsDaCasa_getElem? p b u
    have ev := bitsDaCasa_getElem? p b v
    rw [if_pos hu] at eu
    rw [if_pos hv] at ev
    by_cases hut : (u / b == u % b) = true
    · have hvf : (v / b == v % b) = false := by
        by_contra hvt
        rw [Bool.not_eq_false] at hvt
        exact hne (duas_verdadeiras_mesmo_resto (by rw [eu, hut]) (by rw [ev, hvt]) hm)
      refine ⟨(v, false), by simp, ?_⟩
      show ((bitsDaCasa p b)[v]? == some false) = true
      rw [ev, hvf]
      decide
    · rw [Bool.not_eq_true] at hut
      refine ⟨(u, false), by simp, ?_⟩
      show ((bitsDaCasa p b)[u]? == some false) = true
      rw [eu, hut]
      decide


/-- ★ Com espaço (`p ≤ b`), a casa sem diagonal tem Nome: `bitsDaCasa p b` (o pombo `i` no
buraco `i`) cumpre todos os blocos e todos os pares. Vale também para `p = 0` (fórmula vazia). -/
theorem a_casa_tem_nome_quando_espaco_ha (p b : ℕ) (hb : p ≤ b) :
    satisfazivel (positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b) :=
  ⟨bitsDaCasa p b, a_testemunha_da_casa_passa p b hb⟩

/-- O índice do pombo `i` no buraco `j` é `b·i + j`, sempre dentro de `p·b`. -/
theorem indice_do_pombo_lt {p b : ℕ} (i : Fin p) (j : Fin b) : b * i.val + j.val < p * b := by
  have h := Nat.mul_le_mul_left b (show i.val + 1 ≤ p from i.isLt)
  rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm b p] at h
  have := j.isLt
  omega

/-- Se a testemunha cumpre o bloco do pombo `i`, algum bit do bloco é `some true`. -/
theorem algum_bloco_bate (b i : ℕ) (bs : List Bool)
    (hC : (blocoPHPSerial b (b * i)).any (fun l => (bs[l.1]? == some l.2)) = true) :
    ∃ j : Fin b, bs[b * i + j.val]? = some true := by
  rw [List.any_eq_true] at hC
  obtain ⟨l, hl, hv⟩ := hC
  obtain ⟨j, hj, rfl⟩ := mem_blocoPHPSerial.mp hl
  exact ⟨⟨j, hj⟩, by simpa using hv⟩

/-- ★ Sem espaço (`b < p`), a casa sem diagonal não tem Nome: dois pombos dividem um buraco e a
cláusula do par colidente não bate em literal nenhum. -/
theorem a_casa_nao_tem_nome_quando_falta_espaco (p b : ℕ) (hpb : b < p) :
    ¬ satisfazivel (positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b) := by
  classical
  rintro ⟨bs, hbs⟩
  unfold verificaNaFita at hbs
  rw [List.all_eq_true] at hbs
  have hblocos : ∀ i : Fin p, ∃ j : Fin b, bs[b * i.val + j.val]? = some true := by
    intro i
    apply algum_bloco_bate b i.val bs
    exact hbs _ (List.mem_append.mpr (Or.inl (mem_positivosPHPSerial.mpr ⟨i.val, i.isLt, rfl⟩)))
  choose f hf using hblocos
  obtain ⟨i, j, hij, hfij⟩ : ∃ i j : Fin p, i ≠ j ∧ f i = f j := by
    by_contra hno
    have hinj : Function.Injective f := fun x y hxy => by
      by_contra hne
      exact hno ⟨x, y, hne, hxy⟩
    have := Fintype.card_le_of_injective f hinj
    simp only [Fintype.card_fin] at this
    omega
  have hu := indice_do_pombo_lt i (f i)
  have hv := indice_do_pombo_lt j (f j)
  have hmem : [(b * i.val + (f i).val, false), (b * j.val + (f j).val, false)] ∈
      paresNegativosSemDiagonal (p * b) b := by
    refine mem_paresNegativosSemDiagonal.mpr ⟨_, _, hu, hv, ?_, ?_, rfl⟩
    · rw [hfij, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.add_comm,
        Nat.add_mul_mod_self_left]
    · intro heq
      apply hij
      apply Fin.ext
      rw [hfij] at heq
      have hb0 : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le _) (f j).isLt
      have := Nat.eq_of_mul_eq_mul_left hb0 (Nat.add_right_cancel heq)
      exact this
  have hc := hbs _ (List.mem_append.mpr (Or.inr hmem))
  rw [List.any_eq_true] at hc
  obtain ⟨l, hl, hlv⟩ := hc
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl
  · rw [hf i] at hlv; exact absurd hlv (by simp)
  · rw [hf j] at hlv; exact absurd hlv (by simp)

/-- ★ O cartão: o bit público da casa sem diagonal é `p ≤ b`, para todo `p` e `b`. -/
theorem decideSAT_casa_exatamente_quando (p b : ℕ) :
    decideSAT (positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b) =
      decide (p ≤ b) := by
  classical
  by_cases h : p ≤ b
  · have := a_casa_tem_nome_quando_espaco_ha p b h
    simp [decideSAT, this, h]
  · have := a_casa_nao_tem_nome_quando_falta_espaco p b (by omega)
    simp [decideSAT, this, h]

/-- O bit público com espaço. -/
theorem decideSAT_casa_sem_diagonal (p b : ℕ) (hb : p ≤ b) :
    decideSAT (positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b) = true := by
  rw [decideSAT_casa_exatamente_quando, decide_eq_true hb]

/-- Um pombo, dois buracos: só o bloco; não há par negativo (os dois buracos são distintos). -/
theorem um_pombo_dois_buracos_forma :
    positivosPHPSerial 1 2 ++ paresNegativosSemDiagonal (1 * 2) 2 = [[(0, true), (1, true)]] := by
  decide

/-- Dois pombos, um buraco: os dois blocos unitários e os dois pares. -/
theorem dois_pombos_um_buraco_forma :
    positivosPHPSerial 2 1 ++ paresNegativosSemDiagonal (2 * 1) 1 =
      [[(0, true)], [(1, true)], [(0, false), (1, false)], [(1, false), (0, false)]] := by
  decide

/-- …e ela não tem Nome. -/
theorem dois_pombos_um_buraco_sem_nome :
    ¬ satisfazivel [[(0, true)], [(1, true)], [(0, false), (1, false)], [(1, false), (0, false)]] := by
  rw [← dois_pombos_um_buraco_forma]
  exact a_casa_nao_tem_nome_quando_falta_espaco 2 1 (by omega)

end Fronteira418

#print axioms Fronteira418.sem_diagonal_mora_na_com_diagonal
#print axioms Fronteira418.a_testemunha_da_casa_passa
#print axioms Fronteira418.a_casa_tem_nome_quando_espaco_ha
#print axioms Fronteira418.a_casa_nao_tem_nome_quando_falta_espaco
#print axioms Fronteira418.decideSAT_casa_exatamente_quando
#print axioms Fronteira418.dois_pombos_um_buraco_sem_nome
