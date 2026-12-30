import Mathlib
import TGLExt.OParLigadoEOSuperoperadorDeLeitura
import TGLExt.JonesTowerZ

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1600000

/-!
# A luz é a simetria combinada da propagação e da estagnação, em dinâmica = CPT

Leitura [ONTO]: a luz é a simetria combinada da propagação e da estagnação; o par de sinais opostos
conserva o momento angular, e por isso o espelho `J` mapeia a álgebra pela simetria da partição; o
colapso é a leitura da fita; `J` é o índice, o que o índice faz na torre de Jones. A leitura não é
enunciado dos teoremas abaixo, que são sobre as velocidades, o plano `(ct, x)`, o par de dois
níveis, as partições de classes iguais e a fita.

Os teoremas são gerais: para toda abertura `c, s > 0` do par (alguns para todo `c` e todo `s`
reais), toda relação de equivalência de classes iguais e toda rapidez; as paredes também são
teoremas. O módulo usa só a Mathlib, a leitura `TGLExt.OGravitonEAImagemDaLeitura.leituraDe` (por
`TGLExt.OParLigadoEOSuperoperadorDeLeitura`) e a torre da fita, `TGLExt.JonesTowerZ`.

## 1–3. A luz e a CPT (o plano da cunha, `(ct, x)`)

* ★★★ `a_luz_e_a_simetria_combinada`: para `c > 0`, uma velocidade `u` é fixa por todo impulso
  (`u ⊕ v = u` para todo `|v| < c`) e tem ritmo próprio nulo (`1 − u²/c² = 0`) se e só se
  `u = ±c`. P e T, cada um sozinho, trocam `c` por `−c`, e a combinação PT fixa `c`; nas
  velocidades, P e T são a mesma troca de sinal, e PT é a identidade.
* ★★★ `a_luz_e_a_unica_direcao_que_o_impulso_conserva`: um vetor não nulo do plano gera uma reta
  que todo impulso conserva se e só se o seu intervalo é zero. Nos dois raios o impulso dilata por
  `e^{r}` e por `e^{−r}` (`nos_raios_o_impulso_dilata_com_sinais_opostos`), e o intervalo de todo
  vetor não muda (`o_intervalo_estagna`).
* ★★★ `so_a_reflexao_combinada_comuta_com_a_dinamica`: entre `{1, P, T, PT}`, só `1` e `PT` comutam
  com todo impulso (P e T, sozinhos, invertem a dinâmica).
* ★★★★ `a_dinamica_no_meio_giro_imaginario_e_pt`: o impulso de rapidez complexa `iπ` é `PT`, e o de
  `2πi` é `1`. O impulso de rapidez imaginária `iθ` é a rotação de ângulo `θ` do plano euclidiano
  `(τ, x)`, com `ct = −iτ` (`o_impulso_imaginario_e_rotacao`). [KNOWN: Bisognano e Wichmann, 1975]
  a conjugação modular da cunha é a CPT composta com uma rotação de π. No kernel, para o campo
  livre de Maxwell, a conjugação antiunitária de `TGLExt.F1Fecho394.CanonicalWedge` é a helicidade
  no meio giro composta com a reflexão `Theta` (`TGLExt.F1Fecho394.ScreenGeometricReflectionR4`),
  `Theta` inverte as translações (`TGLExt.F1Fecho394.ScreenChargeConjugationR2`), e essa
  conjugação comuta com os impulsos da cunha (`TGLExt.F1Fecho394.CanonicalWedgeFlowR2`) e leva a
  translação por `a` na translação pela reflexão de `a` na cunha
  (`TGLExt.F1Fecho394.WedgeReflectionTranslations`); esses módulos não são importados aqui.
* ★★★ `a_cpt_conserva_a_propagacao_e_inverte_o_angulo`: com `cpt v = −v̄` (a conjugação complexa
  composta com `PT`), `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`: a rapidez real fica e a
  imaginária troca de sinal. No par, `J Δ^{it} J = Δ^{it}` é o quarto item de
  `o_gerador_modular_e_o_momento_angular_total`. Com `betatgl ≤ 1` e `θ = arcsin √betatgl`, as
  fases `e^{iθ}` e `e^{−iθ}` têm partes imaginárias `√betatgl` e `−√betatgl`
  (`no_angulo_de_miguel_as_fases_abrem_com_sinais_opostos`).
* ★★★★ `a_luz_e_cpt`: a conjunção de cinco dos enunciados acima, para `c > 0`.

## 4. O par de sinais opostos, J e o momento angular

`Ψ = c|01⟩ + s|10⟩`, em `ℂ² ⊗ ℂ²` escrito como matrizes 2×2: `a ⊗ 1` age à esquerda e `1 ⊗ b` por
`η ↦ η bᵀ`.
* `os_sinais_sao_opostos`: `(Z⊗1)Ψ = −(1⊗Z)Ψ`, isto é, `(Z⊗1 + 1⊗Z)Ψ = 0`;
  `o_par_conserva_o_momento_angular`: o giro conjunto `e^{iφ(Z⊗1 + 1⊗Z)}` fixa o par para todo `φ`
  complexo.
* ★★★ `o_tomita_do_par`: com `c, s > 0`, `J Δ^{1/2}(aΨ) = a*Ψ` para toda matriz `a`, com
  `J η = X ηᴴ X` (o mesmo em toda abertura) e `Δ^{1/2} η = d η d`, `d = diag(√c/√s, √s/√c)`. `J` é
  antiunitário, involutivo e fixa `Ψ`, e `⟨Sξ, Sη⟩ = ⟨η, Δξ⟩` (`delta_e_o_modulo_de_S`).
* ★★★ `o_gerador_modular_e_o_momento_angular_total`: com `c, s > 0` e `κ = log(c/s)`, `Δ` é o giro
  conjunto no ângulo imaginário `−iκ`; o fluxo `Δ^{it}`, o mesmo giro no ângulo `κt`, fixa o par,
  conserva o produto interno e comuta com `J`.
* ★★ `o_espelho_leva_a_algebra_de_A_na_de_B`: `J(a⊗1)J = 1⊗XāX`; em particular
  `J(Z⊗1)J = −(1⊗Z)` (`o_espelho_leva_o_spin_de_A_em_menos_o_de_B`).
* `o_espectro_do_par`: com `c, s > 0`, `Δ` fixa `|01⟩` e `|10⟩` e multiplica `|00⟩` por `(c/s)²` e
  `|11⟩` por `(s/c)²`; `so_o_par_maximo_estagna`: `Δ = 1` se e só se `c = s`.

## 5. O colapso é linguagem; colapso = leitura da fita

* ★★ `o_colapso_e_linguagem`: `(D_f ⊗ 1)Ψ = (1 ⊗ D_g)Ψ`, com `g` a troca das duas entradas de `f`;
  `(P₀ ⊗ 1)Ψ = (1 ⊗ P₁)Ψ` e `(P₁ ⊗ 1)Ψ = (1 ⊗ P₀)Ψ`. Vale para todo `c` e todo `s` reais.
* ★★★ `as_palavras_do_colapso_sao_o_centralizador`: com `c, s > 0` e `c ≠ s`,
  `Δ^{1/2}(aΨ) = aΨ` se e só se `a` é diagonal.
* ★★★ `colapso_e_leitura_da_fita`: a leitura `leituraDe P₀ a = P₀ a P₀ + (1 − P₀) a (1 − P₀)` é a
  diagonal de `a`, guarda o estado do par (`⟨Ψ, E(a)Ψ⟩ = ⟨Ψ, aΨ⟩`) e, com `c, s > 0` e `c ≠ s`,
  fixa `a` se e só se `Δ^{1/2}(aΨ) = aΨ`.
* ★★★ PAREDE `a_parede_da_abertura`: com `c, s > 0`, `J(a*Ψ) = aΨ` para TODA matriz `a` se e só se
  `c = s`. Com `c = √(1 − betatgl)`, `s = √betatgl` e `0 < betatgl < 1`, isso é `betatgl = 1/2`
  (`no_angulo_de_miguel_a_coerencia_paga`).

## 6. J é o índice: o andar seguinte da torre de Jones

* No par, com `N` as diagonais e `M` as matrizes 2×2 do lado `A`: `e = ½(1 − Z⊗Z)` é a projeção
  ortogonal sobre os `dΨ` com `d` diagonal, que são os vetores de diagonal nula
  (`a_projecao_de_jones_e_o_setor_de_sinais_opostos`, com `c, s ≠ 0`; `ejones_autoadjunta`), e tem
  posto 2 em 4 (`o_posto_de_e_e_a_metade`). ★★★ `a_relacao_de_jones`: `e a e = E(a) e`, com `E` a
  leitura `leituraDe P₀`. `J e J = e` (`jota_comuta_com_ejones`). ★★★ `o_espelho_do_comutante` e
  `o_andar_seguinte`: um operador linear `T` tem `J T J` no comutante de `N` se e só se é
  `η ↦ a₀ η P₀ + a₁ η P₁`, e `η ↦ η P₀`, `η ↦ η P₁` se escrevem com `Z ⊗ 1` e `e`
  (`o_lado_B_sai_da_torre`, `o_lado_B_diagonal_na_torre`).
* Na torre comutativa de uma partição (relação de equivalência com todas as classes de tamanho
  `m > 0`), com `M` as diagonais, `N` as funções constantes nas classes e `J` a conjugação:
  `eParticao_idem`, ★★★ `a_relacao_de_jones_da_particao` (`e D_f e = D_{Ef} e`, `E` a média na
  classe), ★★ `o_comutante_de_n_e_o_bloco` (o comutante de `N` é o bloco),
  `o_espelho_guarda_o_bloco` (`J` leva o bloco no bloco), ★★★★ `o_andar_seguinte_e_o_bloco` (o
  fecho linear das palavras `D_f e D_g` é o bloco) e `o_peso_de_markov` (`tr(e)/|ι| = 1/m`).
* Na fita: ★★★ `a_leitura_da_fita_e_a_media_na_classe`: `TGLExt.JonesTowerZ.bitExpectation` é a
  média na classe da partição da mesma cauda, de classes de tamanho 2;
  `a_torre_inteira_tem_indice_dois_a_n`: `TGLExt.JonesTowerZ.jonesRead n` é a média na classe
  única, de tamanho `2ⁿ`.
* ★★★★ `j_e_o_indice`: a conjunção de sete dos enunciados acima; na fita, o do andar seguinte
  entra para a partição da mesma cauda.
* [KNOWN: Jones, 1983] a construção básica, `M₁ = ⟨M, e⟩ = J N′ J`, e o índice como o inverso do
  peso de `e`; aqui, 2 no par e `m` na partição.

## As paredes

* `a_parede_da_abertura` (acima).
* ★★ `j_nao_mora_em_andar_nenhum`: nenhum operador linear é igual a `J`. Nos teoremas acima, `J`
  leva o comutante de `N` no andar seguinte; o índice é o inverso do peso de `e`, um número, e não
  é `J`.
* ★★ `o_relogio_do_par_finito_fecha`: com `κ = log(c/s) ≠ 0`, o fluxo do par é a identidade em
  `t = 2π/κ`. Em toda cunha ergódica o fluxo não tem período
  (`TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico`); o tipo III não é tipado aqui.

O que NÃO está aqui: o teorema CPT geral [KNOWN: Jost, 1957; Streater e Wightman, 1964];
Bisognano–Wichmann fora do campo livre de Maxwell; o tipo III. `AFronteira` não é tocada. Sem
sorry, sem axiom.
-/

namespace TGLExt.ALuzEASimetriaCPT

open Matrix Complex

/-! ## 1. As velocidades: a luz é o ponto que o impulso não move -/

/-- A composição relativística das velocidades (o impulso visto nas velocidades). -/
noncomputable def compoe (c u v : ℝ) : ℝ := (u + v) / (1 + u * v / c ^ 2)

/-- A paridade nas velocidades. -/
def paridadeV (u : ℝ) : ℝ := -u

/-- A inversão do tempo nas velocidades (`dx/dt` troca de sinal). -/
def tempoV (u : ℝ) : ℝ := -u

theorem a_luz_nao_e_movida (c v : ℝ) (hc : 0 < c) (hv : |v| < c) :
    compoe c c v = c ∧ compoe c (-c) v = -c := by
  obtain ⟨h1, h2⟩ := abs_lt.mp hv
  have hcne : c ≠ 0 := hc.ne'
  constructor
  · unfold compoe
    have hd : 1 + c * v / c ^ 2 = (c + v) / c := by field_simp
    rw [hd, div_div_eq_mul_div]
    have : c + v ≠ 0 := by linarith
    field_simp
  · unfold compoe
    have hd : 1 + -c * v / c ^ 2 = (c - v) / c := by field_simp; ring
    rw [hd, div_div_eq_mul_div]
    have : c - v ≠ 0 := by linarith
    field_simp
    ring

theorem so_a_luz_fica (c u : ℝ) (hc : 0 < c) :
    (∀ v, |v| < c → compoe c u v = u) ↔ (u = c ∨ u = -c) := by
  constructor
  · intro h
    have hv : |c / 2| < c := by
      rw [abs_of_pos (by positivity)]; linarith
    have e := h (c / 2) hv
    unfold compoe at e
    by_cases hd : 1 + u * (c / 2) / c ^ 2 = 0
    · rw [hd, div_zero] at e
      rw [← e] at hd
      simp at hd
    · rw [div_eq_iff hd] at e
      have hcne : c ≠ 0 := hc.ne'
      have hsq : u ^ 2 = c ^ 2 := by
        field_simp at e
        nlinarith [e]
      have hm : (u - c) * (u + c) = 0 := by linear_combination hsq
      rcases mul_eq_zero.mp hm with h' | h'
      · left; linarith
      · right; linarith
  · rintro (rfl | rfl) v hv
    · exact (a_luz_nao_e_movida u v hc hv).1
    · exact (a_luz_nao_e_movida c v hc hv).2

/-- O ritmo próprio da luz é nulo: `1 − u²/c² = 0` exatamente nas duas luzes. -/
theorem o_ritmo_proprio_da_luz_e_nulo (c u : ℝ) (hc : 0 < c) :
    1 - u ^ 2 / c ^ 2 = 0 ↔ (u = c ∨ u = -c) := by
  have hcne : c ≠ 0 := hc.ne'
  constructor
  · intro h
    have hsq : u ^ 2 = c ^ 2 := by field_simp at h; linarith
    have hm : (u - c) * (u + c) = 0 := by linear_combination hsq
    rcases mul_eq_zero.mp hm with h' | h'
    · left; linarith
    · right; linarith
  · rintro (rfl | rfl) <;> field_simp <;> ring

/-- A paridade e a inversão do tempo, sozinhas, trocam as duas luzes; a combinação fixa cada uma. -/
theorem p_e_t_trocam_as_luzes_e_pt_fixa (c : ℝ) :
    paridadeV c = -c ∧ tempoV c = -c ∧ paridadeV (tempoV c) = c ∧ paridadeV (tempoV (-c)) = -c := by
  simp [paridadeV, tempoV]

/-- A paridade é simetria da composição (o impulso de `−v` visto no espelho). -/
theorem a_paridade_respeita_a_composicao (c u v : ℝ) :
    paridadeV (compoe c u v) = compoe c (paridadeV u) (paridadeV v) := by
  unfold paridadeV compoe
  rw [← neg_div]
  congr 1
  · ring
  · ring

/-- ★★★ **A LUZ É A SIMETRIA COMBINADA DA PROPAGAÇÃO E DA ESTAGNAÇÃO** (nas velocidades).
    Para `c > 0`: uma velocidade `u` é fixa por todo impulso (`u ⊕ v = u` para todo `|v| < c`:
    a estagnação, nada a move) e tem ritmo próprio nulo (`1 − u²/c² = 0`: o relógio dela não anda)
    se e só se `u = ±c` (a propagação máxima). E cada luz é fixa pela combinação PT, enquanto P e T,
    cada um sozinho, a trocam pela outra (`c ≠ −c`). -/
theorem a_luz_e_a_simetria_combinada (c : ℝ) (hc : 0 < c) :
    (∀ u : ℝ, ((∀ v, |v| < c → compoe c u v = u) ∧ 1 - u ^ 2 / c ^ 2 = 0) ↔ (u = c ∨ u = -c)) ∧
    paridadeV (tempoV c) = c ∧ paridadeV c ≠ c ∧ tempoV c ≠ c := by
  refine ⟨fun u => ?_, by simp [paridadeV, tempoV], ?_, ?_⟩
  · constructor
    · exact fun h => (so_a_luz_fica c u hc).mp h.1
    · intro h
      exact ⟨(so_a_luz_fica c u hc).mpr h, (o_ritmo_proprio_da_luz_e_nulo c u hc).mpr h⟩
  · simp only [paridadeV]; intro h; linarith
  · simp only [tempoV]; intro h; linarith

/-! ## 2. Os eventos: o impulso, os dois raios de luz e a reflexão combinada -/

/-- O impulso de rapidez `r` nas coordenadas `(ct, x)`. -/
noncomputable def impulso (r : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cosh r, Real.sinh r; Real.sinh r, Real.cosh r]

/-- A paridade `x ↦ −x`. -/
def matP : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]

/-- A inversão do tempo `t ↦ −t`. -/
def matT : Matrix (Fin 2) (Fin 2) ℝ := !![-1, 0; 0, 1]

/-- A reflexão combinada `PT : (t, x) ↦ (−t, −x)`. -/
def matPT : Matrix (Fin 2) (Fin 2) ℝ := !![-1, 0; 0, -1]

theorem matP_mul_matT : matP * matT = matPT := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [matP, matT, matPT, Matrix.mul_apply, Fin.sum_univ_two]

theorem impulso_add (r s : ℝ) : impulso r * impulso s = impulso (r + s) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [impulso, Matrix.mul_apply, Fin.sum_univ_two, Real.cosh_add, Real.sinh_add] <;> ring

theorem impulso_zero : impulso 0 = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [impulso]

/-- A paridade inverte o impulso; a inversão do tempo também; a combinação o conserva. -/
theorem p_e_t_invertem_a_dinamica_e_pt_conserva (r : ℝ) :
    matP * impulso r * matP = impulso (-r) ∧ matT * impulso r * matT = impulso (-r) ∧
      matPT * impulso r * matPT = impulso r := by
  refine ⟨?_, ?_, ?_⟩ <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [impulso, matP, matT, matPT, Matrix.mul_apply, Fin.sum_univ_two, Real.cosh_neg, Real.sinh_neg]

/-- As quatro reflexões do plano da cunha. -/
inductive Reflexao
  | um | p | t | pt
  deriving DecidableEq

/-- A matriz de cada reflexão. -/
def Reflexao.mat : Reflexao → Matrix (Fin 2) (Fin 2) ℝ
  | .um => 1
  | .p => matP
  | .t => matT
  | .pt => matPT

/-- ★★★ **SÓ A REFLEXÃO COMBINADA COMUTA COM A DINÂMICA**: entre as quatro reflexões
    `{1, P, T, PT}`, as que comutam com todo impulso são exatamente `1` e `PT`. -/
theorem so_a_reflexao_combinada_comuta_com_a_dinamica (g : Reflexao) :
    (∀ r, g.mat * impulso r = impulso r * g.mat) ↔ (g = .um ∨ g = .pt) := by
  have hs : Real.sinh 1 ≠ 0 := (Real.sinh_pos_iff.mpr one_pos).ne'
  cases g
  · simp [Reflexao.mat]
  · simp only [Reflexao.mat, reduceCtorEq, or_self, iff_false, not_forall]
    refine ⟨1, fun h => hs ?_⟩
    have := congrFun (congrFun h 0) 1
    simp [impulso, matP, Matrix.mul_apply, Fin.sum_univ_two] at this
    linarith
  · simp only [Reflexao.mat, reduceCtorEq, or_self, iff_false, not_forall]
    refine ⟨1, fun h => hs ?_⟩
    have := congrFun (congrFun h 0) 1
    simp [impulso, matT, Matrix.mul_apply, Fin.sum_univ_two] at this
    linarith
  · simp only [Reflexao.mat, or_true, iff_true]
    intro r
    ext i j; fin_cases i <;> fin_cases j <;> simp [impulso, matPT, Matrix.mul_apply, Fin.sum_univ_two]

/-- O raio de luz que vai para a direita e o que vai para a esquerda. -/
def raioDir (a : ℝ) : Fin 2 → ℝ := ![a, a]
def raioEsq (a : ℝ) : Fin 2 → ℝ := ![a, -a]

/-- O intervalo `(ct)² − x²`. -/
def intervalo (w : Fin 2 → ℝ) : ℝ := w 0 ^ 2 - w 1 ^ 2

/-- Nos raios, o impulso só DILATA, com expoentes opostos: `e^{r}` num, `e^{−r}` no outro. -/
theorem nos_raios_o_impulso_dilata_com_sinais_opostos (r a : ℝ) :
    impulso r *ᵥ raioDir a = Real.exp r • raioDir a ∧
      impulso r *ᵥ raioEsq a = Real.exp (-r) • raioEsq a := by
  constructor <;> ext i <;> fin_cases i <;>
    simp [impulso, raioDir, raioEsq, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      ← Real.cosh_add_sinh] <;> ring

/-- O intervalo não muda pelo impulso (a estagnação do invariante). -/
theorem o_intervalo_estagna (r : ℝ) (w : Fin 2 → ℝ) : intervalo (impulso r *ᵥ w) = intervalo w := by
  have h := Real.cosh_sq_sub_sinh_sq r
  simp [intervalo, impulso, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  linear_combination (w 0 ^ 2 - w 1 ^ 2) * h

/-- ★★★ **A LUZ É A ÚNICA DIREÇÃO QUE A DINÂMICA CONSERVA**: um vetor não nulo do plano
    `(ct, x)` gera uma reta que todo impulso conserva se e só se ele é nulo (intervalo zero). -/
theorem a_luz_e_a_unica_direcao_que_o_impulso_conserva (w : Fin 2 → ℝ) (hw : w ≠ 0) :
    (∀ r, ∃ μ : ℝ, impulso r *ᵥ w = μ • w) ↔ intervalo w = 0 := by
  constructor
  · intro h
    obtain ⟨μ, hμ⟩ := h 1
    have e0 := congrFun hμ 0
    have e1 := congrFun hμ 1
    simp [impulso, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at e0 e1
    have hs : Real.sinh 1 ≠ 0 := (Real.sinh_pos_iff.mpr one_pos).ne'
    have key : (Real.cosh 1 - μ) * (w 0 ^ 2 - w 1 ^ 2) = 0 := by
      linear_combination (w 0) * e0 - (w 1) * e1
    rcases mul_eq_zero.mp key with h' | h'
    · exfalso
      apply hw
      have hμ' : μ = Real.cosh 1 := by linarith
      subst hμ'
      have a1 : Real.sinh 1 * w 1 = 0 := by linarith
      have a0 : Real.sinh 1 * w 0 = 0 := by linarith
      ext i; fin_cases i
      · simpa [hs] using a0
      · simpa [hs] using a1
    · simpa [intervalo] using h'
  · intro h r
    have hm : (w 0 - w 1) * (w 0 + w 1) = 0 := by
      simp only [intervalo] at h; linear_combination h
    rcases mul_eq_zero.mp hm with h' | h'
    · refine ⟨Real.exp r, ?_⟩
      have hw' : w = raioDir (w 0) := by
        ext i; fin_cases i <;> simp [raioDir]; linarith
      rw [hw']; exact (nos_raios_o_impulso_dilata_com_sinais_opostos r (w 0)).1
    · refine ⟨Real.exp (-r), ?_⟩
      have hw' : w = raioEsq (w 0) := by
        ext i; fin_cases i <;> simp [raioEsq]; linarith
      rw [hw']; exact (nos_raios_o_impulso_dilata_com_sinais_opostos r (w 0)).2

/-- P troca os raios; T também (com o sinal); PT leva cada raio nele mesmo. -/
theorem as_reflexoes_nos_raios (a : ℝ) :
    matP *ᵥ raioDir a = raioEsq a ∧ matT *ᵥ raioDir a = raioEsq (-a) ∧
      matPT *ᵥ raioDir a = raioDir (-a) ∧ matPT *ᵥ raioEsq a = raioEsq (-a) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ext i <;> fin_cases i <;>
    simp [matP, matT, matPT, raioDir, raioEsq, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-! ## 3. A dinâmica no ângulo imaginário: o meio giro é CPT -/

/-- O impulso de rapidez complexa `z` (rapidez real = propagação; imaginária = ângulo). -/
noncomputable def impulsoC (z : ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![Complex.cosh z, Complex.sinh z; Complex.sinh z, Complex.cosh z]

theorem impulsoC_add (z w : ℂ) : impulsoC z * impulsoC w = impulsoC (z + w) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [impulsoC, Matrix.mul_apply, Fin.sum_univ_two, Complex.cosh_add, Complex.sinh_add] <;> ring

theorem impulsoC_real (r : ℝ) : impulsoC (r : ℂ) = (impulso r).map (fun x : ℝ => (x : ℂ)) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [impulsoC, impulso, Complex.ofReal_cosh, Complex.ofReal_sinh]

/-- ★★★★ **A DINÂMICA NO MEIO GIRO IMAGINÁRIO É A REFLEXÃO COMBINADA**: o impulso de rapidez
    complexa `iπ` é `−1`, isto é, `PT : (t, x) ↦ (−t, −x)`, e o de `2πi` é `1`.
    [KNOWN: Bisognano e Wichmann, 1975] a conjugação modular da cunha é a CPT composta com uma
    rotação de π. -/
theorem a_dinamica_no_meio_giro_imaginario_e_pt :
    impulsoC (Real.pi * I) = matPT.map (fun x : ℝ => (x : ℂ)) ∧
      impulsoC (2 * Real.pi * I) = 1 := by
  constructor
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [impulsoC, matPT, Complex.cosh_mul_I, Complex.sinh_mul_I]
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [impulsoC, Complex.cosh_mul_I, Complex.sinh_mul_I]

/-- Nos raios, o impulso complexo é a fase com sinais opostos: `e^{z}` num, `e^{−z}` no outro;
    no ângulo imaginário `θ`, as fases `e^{iθ}` e `e^{−iθ}`. -/
theorem nos_raios_a_fase_tem_sinais_opostos (z : ℂ) :
    impulsoC z *ᵥ ![1, 1] = Complex.exp z • ![1, 1] ∧
      impulsoC z *ᵥ ![1, -1] = Complex.exp (-z) • ![1, -1] := by
  constructor <;> ext i <;> fin_cases i <;>
    simp [impulsoC, Matrix.mulVec, dotProduct, Fin.sum_univ_two, ← Complex.cosh_add_sinh]

/-- O impulso de rapidez imaginária é uma rotação: na coordenada euclidiana `ct = −iτ`, a rapidez
    `iθ` gira o plano `(τ, x)` pelo ângulo `θ`. -/
theorem o_impulso_imaginario_e_rotacao (θ τ x : ℝ) :
    impulsoC (θ * I) *ᵥ ![-(τ * I), x] =
      ![-(((τ * Real.cos θ - x * Real.sin θ : ℝ) : ℂ) * I), ((τ * Real.sin θ + x * Real.cos θ : ℝ) : ℂ)] := by
  ext i; fin_cases i <;>
    simp [impulsoC, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Complex.cosh_mul_I,
      Complex.sinh_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  · ring
  · ring_nf; simp [Complex.I_sq]

/-- A CPT antiunitária no plano: conjugação complexa composta com `PT`. -/
def cpt (v : Fin 2 → ℂ) : Fin 2 → ℂ := fun i => -(star (v i))

theorem cpt_involutivo (v : Fin 2 → ℂ) : cpt (cpt v) = v := by
  ext i; simp [cpt]

/-- ★★★ **A CPT CONSERVA A PROPAGAÇÃO E INVERTE O ÂNGULO**: com `cpt v = −v̄`,
    `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`. Na rapidez real nada muda; na imaginária o sinal se
    inverte. No par, `J Δ^{it} J = Δ^{it}` é o quarto item de
    `o_gerador_modular_e_o_momento_angular_total`. -/
theorem a_cpt_conserva_a_propagacao_e_inverte_o_angulo (z : ℂ) (v : Fin 2 → ℂ) :
    cpt (impulsoC z *ᵥ cpt v) = impulsoC ((starRingEnd ℂ) z) *ᵥ v := by
  ext i; fin_cases i <;>
    simp [cpt, impulsoC, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Complex.cosh_conj,
      Complex.sinh_conj]

theorem a_cpt_e_o_impulso_real (r : ℝ) (v : Fin 2 → ℂ) :
    cpt (impulsoC r *ᵥ cpt v) = impulsoC r *ᵥ v := by
  rw [a_cpt_conserva_a_propagacao_e_inverte_o_angulo, Complex.conj_ofReal]

/-- Com `betatgl ≤ 1` e `θ = arcsin √betatgl` (o ângulo de Miguel quando `betatgl` é o
    acoplamento): `e^{iθ}` tem parte imaginária `√betatgl`, e `e^{−iθ}`, `−√betatgl`. -/
theorem no_angulo_de_miguel_as_fases_abrem_com_sinais_opostos (betatgl : ℝ) (h1 : betatgl ≤ 1) :
    (Complex.exp ((Real.arcsin (Real.sqrt betatgl) : ℂ) * I)).im = Real.sqrt betatgl ∧
      (Complex.exp (-((Real.arcsin (Real.sqrt betatgl) : ℂ) * I))).im = -Real.sqrt betatgl := by
  have hs : Real.sin (Real.arcsin (Real.sqrt betatgl)) = Real.sqrt betatgl :=
    Real.sin_arcsin (by linarith [Real.sqrt_nonneg betatgl]) (Real.sqrt_le_one.mpr h1)
  constructor
  · rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp [hs]
  · rw [show -((Real.arcsin (Real.sqrt betatgl) : ℂ) * I) =
        ((-Real.arcsin (Real.sqrt betatgl) : ℝ) : ℂ) * I by push_cast; ring,
      Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp [Real.sin_neg, hs]


/-! ## 4. O par de sinais opostos: J, Δ e o momento angular -/

/-- Os vetores de `ℂ² ⊗ ℂ²` escritos como matrizes: `η i j` é o coeficiente de `|i j⟩`. -/
abbrev V := Matrix (Fin 2) (Fin 2) ℂ

/-- O produto interno (Hilbert–Schmidt). -/
def ip (ξ η : V) : ℂ := (ξᴴ * η).trace

/-- O spin `Z` e a troca `X`. -/
def Zm : V := !![1, 0; 0, -1]
def Xm : V := !![0, 1; 1, 0]

@[simp] theorem Zm_00 : Zm 0 0 = 1 := rfl
@[simp] theorem Zm_01 : Zm 0 1 = 0 := rfl
@[simp] theorem Zm_10 : Zm 1 0 = 0 := rfl
@[simp] theorem Zm_11 : Zm 1 1 = -1 := rfl
@[simp] theorem Xm_00 : Xm 0 0 = 0 := rfl
@[simp] theorem Xm_01 : Xm 0 1 = 1 := rfl
@[simp] theorem Xm_10 : Xm 1 0 = 1 := rfl
@[simp] theorem Xm_11 : Xm 1 1 = 0 := rfl

theorem Xm_mul_Xm : Xm * Xm = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]

theorem Xm_conjTranspose : Xmᴴ = Xm := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.conjTranspose_apply]

theorem Xm_transpose : Xmᵀ = Xm := by
  ext i j; fin_cases i <;> fin_cases j <;> simp

/-- `a ⊗ 1` age à esquerda; `1 ⊗ b` age por `η ↦ η bᵀ`. -/
def ladoA (a η : V) : V := a * η
def ladoB (b η : V) : V := η * bᵀ

/-- O par de sinais opostos `Ψ = c |01⟩ + s |10⟩`. -/
def par (c s : ℝ) : V := !![0, (c : ℂ); (s : ℂ), 0]

@[simp] theorem par_00 (c s : ℝ) : par c s 0 0 = 0 := rfl
@[simp] theorem par_01 (c s : ℝ) : par c s 0 1 = c := rfl
@[simp] theorem par_10 (c s : ℝ) : par c s 1 0 = s := rfl
@[simp] theorem par_11 (c s : ℝ) : par c s 1 1 = 0 := rfl

/-- ★ **OS SINAIS SÃO OPOSTOS**: o spin de `A` sobre o par é menos o spin de `B`; o momento angular
    total `Z ⊗ 1 + 1 ⊗ Z` anula o par. -/
theorem os_sinais_sao_opostos (c s : ℝ) :
    ladoA Zm (par c s) = -(ladoB Zm (par c s)) ∧ ladoA Zm (par c s) + ladoB Zm (par c s) = 0 := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [ladoA, ladoB, Matrix.mul_apply, Fin.sum_univ_two]

/-- O giro de ângulo `φ` gerado por `Z`: `e^{iφZ} = diag(e^{iφ}, e^{−iφ})` (`φ` complexo: real = giro,
    imaginário = escala). -/
noncomputable def giro (φ : ℂ) : V := Matrix.diagonal ![Complex.exp (φ * I), Complex.exp (-(φ * I))]

@[simp] theorem giro_00 (φ : ℂ) : giro φ 0 0 = Complex.exp (φ * I) := rfl
@[simp] theorem giro_01 (φ : ℂ) : giro φ 0 1 = 0 := rfl
@[simp] theorem giro_10 (φ : ℂ) : giro φ 1 0 = 0 := rfl
@[simp] theorem giro_11 (φ : ℂ) : giro φ 1 1 = Complex.exp (-(φ * I)) := rfl

theorem giro_transpose (φ : ℂ) : (giro φ)ᵀ = giro φ := by
  simp [giro, Matrix.diagonal_transpose]

theorem giro_add (φ ψ : ℂ) : giro φ * giro ψ = giro (φ + ψ) := by
  simp only [giro, Matrix.diagonal_mul_diagonal]
  congr 1; ext i; fin_cases i <;> simp [← Complex.exp_add] <;> ring_nf

/-- ★ **O PAR CONSERVA O MOMENTO ANGULAR**: o giro conjunto `e^{iφ(Z⊗1 + 1⊗Z)}` fixa o par em
    TODO ângulo `φ` (inclusive o de Miguel e o meio giro). -/
theorem o_par_conserva_o_momento_angular (c s : ℝ) (φ : ℂ) :
    ladoA (giro φ) (ladoB (giro φ) (par c s)) = par c s := by
  simp only [ladoA, ladoB, giro_transpose]
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [giro, Matrix.mul_apply, Matrix.diagonal, mul_comm, mul_left_comm, ← Complex.exp_add]

/-- A raiz do operador modular: `diag(√c/√s, √s/√c)`. -/
noncomputable def dM (c s : ℝ) : V :=
  Matrix.diagonal ![((Real.sqrt c / Real.sqrt s : ℝ) : ℂ), ((Real.sqrt s / Real.sqrt c : ℝ) : ℂ)]

/-- `Δ^{1/2}`, `Δ` e `J` do par. -/
noncomputable def meioDelta (c s : ℝ) (η : V) : V := dM c s * η * dM c s
noncomputable def delta (c s : ℝ) (η : V) : V := (dM c s * dM c s) * η * (dM c s * dM c s)
def jota (η : V) : V := Xm * ηᴴ * Xm

theorem dM_conjTranspose (c s : ℝ) : (dM c s)ᴴ = dM c s := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [dM, Matrix.conjTranspose_apply, Matrix.diagonal]

theorem raiz_ne (x : ℝ) (hx : 0 < x) : ((Real.sqrt x : ℝ) : ℂ) ≠ 0 := by
  exact_mod_cast (Real.sqrt_pos.mpr hx).ne'

theorem raiz_sq (x : ℝ) (hx : 0 ≤ x) : (x : ℂ) = ((Real.sqrt x : ℝ) : ℂ) ^ 2 := by
  rw [← Complex.ofReal_pow, Real.sq_sqrt hx]

theorem par_mul_dM (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    par c s * dM c s = ((Real.sqrt c * Real.sqrt s : ℝ) : ℂ) • Xm := by
  have hc' := raiz_ne c hc
  have hs' := raiz_ne s hs
  ext i j; fin_cases i <;> fin_cases j <;> simp [dM, Matrix.mul_apply, Matrix.diagonal]
  · rw [raiz_sq c hc.le]; field_simp
  · rw [raiz_sq s hs.le]; field_simp

theorem escala_dM_mul_Xm (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    ((Real.sqrt c * Real.sqrt s : ℝ) : ℂ) • (dM c s * Xm) = par c s := by
  have hc' := raiz_ne c hc
  have hs' := raiz_ne s hs
  ext i j; fin_cases i <;> fin_cases j <;> simp [dM, Matrix.mul_apply, Matrix.diagonal]
  · rw [raiz_sq c hc.le]; field_simp
  · rw [raiz_sq s hs.le]; field_simp

/-- ★★★ **O TOMITA DO PAR**: `S(aΨ) = a*Ψ` com `S = J Δ^{1/2}`, para todo `a` de `A`
    (o par é fiel quando `c, s > 0`). O `J` não depende da abertura `(c, s)`. -/
theorem o_tomita_do_par (c s : ℝ) (hc : 0 < c) (hs : 0 < s) (a : V) :
    jota (meioDelta c s (a * par c s)) = aᴴ * par c s := by
  unfold jota meioDelta
  rw [Matrix.mul_assoc (dM c s) (a * par c s), Matrix.mul_assoc a, par_mul_dM c s hc hs,
    Matrix.mul_smul, Matrix.mul_smul, Matrix.conjTranspose_smul, Matrix.conjTranspose_mul,
    Matrix.conjTranspose_mul, Xm_conjTranspose, dM_conjTranspose, ← escala_dM_mul_Xm c s hc hs]
  simp only [Complex.star_def, Complex.conj_ofReal, Matrix.smul_mul, Matrix.mul_smul]
  congr 1
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Xm_mul_Xm, Matrix.one_mul, Matrix.mul_assoc]

/-- `J` é antiunitário e involutivo, e fixa o par. -/
theorem jota_antiunitario (ξ η : V) : ip (jota ξ) (jota η) = ip η ξ := by
  simp [ip, jota, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]
  ring

theorem jota_involutivo (η : V) : jota (jota η) = η := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]

theorem jota_fixa_o_par (c s : ℝ) : jota (par c s) = par c s := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]

/-- `Δ` é o operador de `S`: `⟨Sξ, Sη⟩ = ⟨η, Δξ⟩` (a definição `Δ = S*S̄`). -/
theorem delta_e_o_modulo_de_S (c s : ℝ) (ξ η : V) :
    ip (jota (meioDelta c s ξ)) (jota (meioDelta c s η)) = ip η (delta c s ξ) := by
  rw [jota_antiunitario]
  simp [ip, meioDelta, delta, dM, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two,
    Matrix.conjTranspose_apply, Matrix.diagonal]
  ring

/-- O fluxo modular do par: `Δ^{it} = e^{iκt(Z⊗1 + 1⊗Z)}` com `κ = log(c/s)`. -/
noncomputable def fluxo (c s t : ℝ) (η : V) : V :=
  ladoA (giro (Real.log (c / s) * t)) (ladoB (giro (Real.log (c / s) * t)) η)

theorem dM_mul_dM (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    dM c s * dM c s = giro (-(Real.log (c / s) * I)) := by
  have hc' : Real.sqrt c ≠ 0 := (Real.sqrt_pos.mpr hc).ne'
  have hs' : Real.sqrt s ≠ 0 := (Real.sqrt_pos.mpr hs).ne'
  simp only [dM, giro, Matrix.diagonal_mul_diagonal]
  congr 1; ext i; fin_cases i
  · simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero]
    rw [show -(↑(Real.log (c / s)) * I) * I = ((Real.log (c / s) : ℝ) : ℂ) by
      ring_nf; rw [Complex.I_sq]; ring, ← Complex.ofReal_exp, Real.exp_log (div_pos hc hs),
      ← Complex.ofReal_mul]
    congr 1
    rw [div_mul_div_comm, Real.mul_self_sqrt hc.le, Real.mul_self_sqrt hs.le]
  · simp only [Fin.mk_one, Fin.isValue, Matrix.cons_val_one, Matrix.cons_val_zero]
    rw [show -(-(↑(Real.log (c / s)) * I) * I) = ((-Real.log (c / s) : ℝ) : ℂ) by
      push_cast; ring_nf; rw [Complex.I_sq]; ring, ← Complex.ofReal_exp, Real.exp_neg,
      Real.exp_log (div_pos hc hs), ← Complex.ofReal_mul]
    congr 1
    rw [div_mul_div_comm, Real.mul_self_sqrt hc.le, Real.mul_self_sqrt hs.le, inv_div]

/-- ★★★ **O GERADOR MODULAR É O MOMENTO ANGULAR TOTAL**: com `c, s > 0` e `κ = log(c/s)`, `Δ` é o
    giro conjunto `e^{iφ(Z⊗1 + 1⊗Z)}` no ângulo imaginário `φ = −iκ`; o fluxo `Δ^{it}`, o mesmo
    giro no ângulo real `κt`, fixa o par, conserva o produto interno e comuta com `J`. -/
theorem o_gerador_modular_e_o_momento_angular_total (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ η, delta c s η = ladoA (giro (-(Real.log (c / s) * I)))
        (ladoB (giro (-(Real.log (c / s) * I))) η)) ∧
    (∀ t, fluxo c s t (par c s) = par c s) ∧
    (∀ t ξ η, ip (fluxo c s t ξ) (fluxo c s t η) = ip ξ η) ∧
    (∀ t η, jota (fluxo c s t (jota η)) = fluxo c s t η) := by
  refine ⟨fun η => ?_, fun t => o_par_conserva_o_momento_angular c s _, fun t ξ η => ?_,
    fun t η => ?_⟩
  · simp only [delta, ladoA, ladoB, giro_transpose, dM_mul_dM c s hc hs, Matrix.mul_assoc]
  · simp [ip, fluxo, ladoA, ladoB, giro_transpose, Matrix.trace, Matrix.mul_apply,
      Fin.sum_univ_two, Matrix.conjTranspose_apply, ← Complex.exp_conj,
      Complex.conj_ofReal]
    have he : cexp (-(↑(Real.log (c / s)) * ↑t * I)) * cexp (↑(Real.log (c / s)) * ↑t * I) = 1 := by
      rw [← Complex.exp_add]; simp
    generalize cexp (-(↑(Real.log (c / s)) * ↑t * I)) = a at *
    generalize cexp (↑(Real.log (c / s)) * ↑t * I) = b at *
    linear_combination (a * b + 1) * ((starRingEnd ℂ) (ξ 0 0) * η 0 0 + (starRingEnd ℂ) (ξ 1 0) * η 1 0 +
      ((starRingEnd ℂ) (ξ 0 1) * η 0 1 + (starRingEnd ℂ) (ξ 1 1) * η 1 1)) * he
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [jota, fluxo, ladoA, ladoB, giro_transpose, Matrix.mul_apply, Fin.sum_univ_two,
        Matrix.conjTranspose_apply, ← Complex.exp_conj, Complex.conj_ofReal] <;>
      ring_nf

theorem dM_sq (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    dM c s * dM c s = Matrix.diagonal ![((c / s : ℝ) : ℂ), ((s / c : ℝ) : ℂ)] := by
  simp only [dM, Matrix.diagonal_mul_diagonal]
  congr 1; ext i; fin_cases i <;> simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero,
    Fin.mk_one, Matrix.cons_val_one, ← Complex.ofReal_mul] <;> congr 1 <;>
    rw [div_mul_div_comm, Real.mul_self_sqrt hc.le, Real.mul_self_sqrt hs.le]

/-- ★★ **O ESPELHO LEVA A ÁLGEBRA DE A NA DE B, PELA SIMETRIA DA PARTIÇÃO**:
    `J (a ⊗ 1) J = 1 ⊗ X ā X`. Em particular `J (Z ⊗ 1) J = −(1 ⊗ Z)`: o spin de `A` vira menos
    o spin de `B` (os sinais opostos). -/
theorem o_espelho_leva_a_algebra_de_A_na_de_B (a η : V) :
    jota (ladoA a (jota η)) = ladoB (Xm * a.map star * Xm) η := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, ladoA, ladoB, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply] <;> ring

theorem o_espelho_leva_o_spin_de_A_em_menos_o_de_B (η : V) :
    jota (ladoA Zm (jota η)) = -(ladoB Zm η) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, ladoA, ladoB, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]

/-- ★★ **O ESPECTRO DO PAR**: com `c, s > 0`, `Δ` fixa o setor de sinais opostos (`|01⟩`, `|10⟩`)
    e multiplica `|00⟩` por `(c/s)²` e `|11⟩` por `(s/c)²`. -/
theorem o_espectro_do_par (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    delta c s (Matrix.single 0 1 1) = Matrix.single 0 1 1 ∧
    delta c s (Matrix.single 1 0 1) = Matrix.single 1 0 1 ∧
    delta c s (Matrix.single 0 0 1) = (((c / s) ^ 2 : ℝ) : ℂ) • Matrix.single 0 0 1 ∧
    delta c s (Matrix.single 1 1 1) = (((s / c) ^ 2 : ℝ) : ℂ) • Matrix.single 1 1 1 := by
  have hc' : (c : ℂ) ≠ 0 := by exact_mod_cast hc.ne'
  have hs' : (s : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
  simp only [delta, dM_sq c s hc hs]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal, Matrix.single_apply] <;>
    field_simp

/-- ★★ **ESTAGNAÇÃO = PAR MÁXIMO**: com `c, s > 0`, o operador modular `Δ` é a identidade se e
    só se `c = s`. -/
theorem so_o_par_maximo_estagna (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ η, delta c s η = η) ↔ c = s := by
  constructor
  · intro h
    have e := congrFun (congrFun ((o_espectro_do_par c s hc hs).2.2.1.symm.trans
      (h (Matrix.single 0 0 1))) 0) 0
    simp only [Matrix.smul_apply, Matrix.single_apply_same, smul_eq_mul, mul_one] at e
    have e' : (c / s) ^ 2 = 1 := by exact_mod_cast e
    have hpos : 0 < c / s := div_pos hc hs
    have : c / s = 1 := by nlinarith [e']
    field_simp at this
    linarith
  · rintro rfl η
    rw [delta, dM_sq c c hc hc, div_self hc.ne']
    have : Matrix.diagonal ![((1 : ℝ) : ℂ), ((1 : ℝ) : ℂ)] = 1 := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.diagonal]
    rw [this, Matrix.one_mul, Matrix.mul_one]

/-! ## 5. O colapso é linguagem; colapso = leitura -/

/-- As duas projeções da leitura (as letras da fita). -/
def P0 : V := Matrix.diagonal ![1, 0]
def P1 : V := Matrix.diagonal ![0, 1]

/-- ★★ **O COLAPSO É LINGUAGEM**: toda palavra diagonal de `A` escreve sobre o par o mesmo vetor
    que a palavra trocada de `B`; medir `0` em `A` é medir `1` em `B`, e vice-versa. Vale em toda
    abertura `(c, s)`. -/
theorem o_colapso_e_linguagem (c s : ℝ) (f : Fin 2 → ℂ) :
    ladoA (Matrix.diagonal f) (par c s) = ladoB (Matrix.diagonal ![f 1, f 0]) (par c s) ∧
    ladoA P0 (par c s) = ladoB P1 (par c s) ∧ ladoA P1 (par c s) = ladoB P0 (par c s) := by
  refine ⟨?_, ?_, ?_⟩ <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [ladoA, ladoB, P0, P1, Matrix.mul_apply, Matrix.diagonal] <;> ring

/-- ★★★ **AS PALAVRAS DO COLAPSO SÃO O CENTRALIZADOR**: com `c, s > 0` e `c ≠ s`, `Δ^{1/2}` fixa
    `aΨ` exatamente quando `a` é diagonal. A equivalência com as matrizes que o fluxo `Δ^{it}`
    fixa (o centralizador do estado) não é tipada aqui. -/
theorem as_palavras_do_colapso_sao_o_centralizador (c s : ℝ) (hc : 0 < c) (hs : 0 < s)
    (hcs : c ≠ s) (a : V) :
    meioDelta c s (a * par c s) = a * par c s ↔ (a 0 1 = 0 ∧ a 1 0 = 0) := by
  have hc' := raiz_ne c hc
  have hs' := raiz_ne s hs
  have hcs' : (c : ℂ) - s ≠ 0 := by
    rw [sub_ne_zero]; exact_mod_cast hcs
  constructor
  · intro h
    have e00 := congrFun (congrFun h 0) 0
    have e11 := congrFun (congrFun h 1) 1
    simp [meioDelta, dM, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal] at e00 e11
    rw [raiz_sq s hs.le] at e00
    rw [raiz_sq c hc.le] at e11
    field_simp at e00 e11
    constructor
    · have : a 0 1 * (((Real.sqrt c : ℝ) : ℂ) ^ 2 - ((Real.sqrt s : ℝ) : ℂ) ^ 2) = 0 := by
        linear_combination e00
      rw [← raiz_sq c hc.le, ← raiz_sq s hs.le] at this
      exact (mul_eq_zero.mp this).resolve_right hcs'
    · have : a 1 0 * (((Real.sqrt c : ℝ) : ℂ) ^ 2 - ((Real.sqrt s : ℝ) : ℂ) ^ 2) = 0 := by
        linear_combination -e11
      rw [← raiz_sq c hc.le, ← raiz_sq s hs.le] at this
      exact (mul_eq_zero.mp this).resolve_right hcs'
  · rintro ⟨h01, h10⟩
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [meioDelta, dM, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal, h01, h10] <;>
      field_simp

/-- ★★★ **A PAREDE DA ABERTURA**: com `c, s > 0`, a tradução pelo espelho, `aΨ = J a* Ψ` para TODA
    matriz `a`, vale se e só se o par é máximo (`c = s`). Por `o_tomita_do_par`,
    `J a* Ψ = Δ^{1/2}(aΨ)`, que fora do par máximo difere de `aΨ` nas matrizes não diagonais. -/
theorem a_parede_da_abertura (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ a : V, jota (aᴴ * par c s) = a * par c s) ↔ c = s := by
  have key : ∀ a : V, jota (aᴴ * par c s) = meioDelta c s (a * par c s) := by
    intro a; rw [← o_tomita_do_par c s hc hs a, jota_involutivo]
  simp only [key]
  constructor
  · intro h
    by_contra hcs
    have := (as_palavras_do_colapso_sao_o_centralizador c s hc hs hcs (Matrix.single 0 1 1)).mp
      (h _)
    simp at this
  · rintro rfl a
    have h1 : dM c c = 1 := by
      have hc' : Real.sqrt c ≠ 0 := (Real.sqrt_pos.mpr hc).ne'
      ext i j; fin_cases i <;> fin_cases j <;> simp [dM, Matrix.diagonal, hc']
    rw [meioDelta, h1, Matrix.one_mul, Matrix.mul_one]

/-- Com `0 < betatgl < 1`, `c = √(1 − betatgl)` e `s = √betatgl` (o ângulo de Miguel), a tradução
    de toda matriz pelo espelho vale se e só se `betatgl = 1/2`. -/
theorem no_angulo_de_miguel_a_coerencia_paga (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ a : V, jota (aᴴ * par (Real.sqrt (1 - betatgl)) (Real.sqrt betatgl)) =
        a * par (Real.sqrt (1 - betatgl)) (Real.sqrt betatgl)) ↔ betatgl = 1 / 2 := by
  rw [a_parede_da_abertura _ _ (Real.sqrt_pos.mpr (by linarith)) (Real.sqrt_pos.mpr h0)]
  constructor
  · intro h
    have := congrArg (· ^ 2) h
    simp only [Real.sq_sqrt (by linarith : (0:ℝ) ≤ 1 - betatgl), Real.sq_sqrt h0.le] at this
    linarith
  · intro h; rw [h]; norm_num

open TGLExt.OGravitonEAImagemDaLeitura in
/-- ★★★ **COLAPSO = LEITURA DA FITA**: a leitura do kernel, `leituraDe P ρ = PρP + (1−P)ρ(1−P)`,
    com `P` a letra `0`, guarda a diagonal de `a` e apaga o resto; guarda o estado do par
    (`⟨Ψ, E(a)Ψ⟩ = ⟨Ψ, aΨ⟩`); e, com `c, s > 0` e `c ≠ s`, fixa `a` se e só se
    `Δ^{1/2}(aΨ) = aΨ`. Leitura [ONTO]: o colapso é essa leitura. -/
theorem colapso_e_leitura_da_fita (c s : ℝ) (hc : 0 < c) (hs : 0 < s) (hcs : c ≠ s) (a : V) :
    leituraDe P0 a = Matrix.diagonal ![a 0 0, a 1 1] ∧
    ip (par c s) (leituraDe P0 a * par c s) = ip (par c s) (a * par c s) ∧
    (leituraDe P0 a = a ↔ meioDelta c s (a * par c s) = a * par c s) := by
  have hE : leituraDe P0 a = Matrix.diagonal ![a 0 0, a 1 1] := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [leituraDe, P0, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal, Matrix.sub_apply,
        Matrix.one_apply]
  refine ⟨hE, ?_, ?_⟩
  · rw [hE]
    simp [ip, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal,
      Matrix.conjTranspose_apply]
  · rw [as_palavras_do_colapso_sao_o_centralizador c s hc hs hcs, hE]
    constructor
    · intro h
      exact ⟨by simpa [Matrix.diagonal] using (congrFun (congrFun h 0) 1).symm,
        by simpa [Matrix.diagonal] using (congrFun (congrFun h 1) 0).symm⟩
    · rintro ⟨h01, h10⟩
      ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.diagonal, h01, h10]

/-! ## 6. J é o índice: o andar seguinte da torre de Jones -/

/-- A projeção de Jones da inclusão `diagonal ⊂ M₂` no par: `e = ½(1 − Z ⊗ Z)`, a projeção no
    setor de sinais opostos. -/
noncomputable def ejones (η : V) : V := (1 / 2 : ℂ) • (η - Zm * η * Zm)

theorem ejones_apply (η : V) (i j : Fin 2) :
    ejones η i j = if i = j then 0 else η i j := by
  fin_cases i <;> fin_cases j <;>
    simp [ejones, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

theorem ejones_idem (η : V) : ejones (ejones η) = ejones η := by
  ext i j; simp only [ejones_apply]; split_ifs <;> rfl

theorem ejones_autoadjunta (ξ η : V) : ip (ejones ξ) η = ip ξ (ejones η) := by
  simp [ip, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply,
    ejones_apply]

/-- Com `c, s ≠ 0`, a imagem de `e` é `L²(N)`: os vetores de diagonal nula, isto é, os `dΨ` com
    `d` diagonal. -/
theorem a_projecao_de_jones_e_o_setor_de_sinais_opostos (c s : ℝ) (hc : c ≠ 0) (hs : s ≠ 0)
    (η : V) :
    (ejones η = η ↔ (η 0 0 = 0 ∧ η 1 1 = 0)) ∧
    ((η 0 0 = 0 ∧ η 1 1 = 0) ↔ ∃ f : Fin 2 → ℂ, η = Matrix.diagonal f * par c s) := by
  have hc' : (c : ℂ) ≠ 0 := by exact_mod_cast hc
  have hs' : (s : ℂ) ≠ 0 := by exact_mod_cast hs
  refine ⟨⟨fun h => ⟨?_, ?_⟩, fun ⟨h0, h1⟩ => ?_⟩, ⟨fun ⟨h0, h1⟩ => ?_, ?_⟩⟩
  · have := congrFun (congrFun h 0) 0; simp [ejones_apply] at this; exact this.symm
  · have := congrFun (congrFun h 1) 1; simp [ejones_apply] at this; exact this.symm
  · ext i j; rw [ejones_apply]; split_ifs with hij
    · subst hij; fin_cases i <;> simp [h0, h1]
    · rfl
  · refine ⟨![η 0 1 / c, η 1 0 / s], ?_⟩
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Matrix.diagonal, h0, h1] <;> field_simp
  · rintro ⟨f, rfl⟩
    simp [Matrix.mul_apply, Matrix.diagonal]

open TGLExt.OGravitonEAImagemDaLeitura in
/-- ★★★ **A RELAÇÃO DE JONES COM O COLAPSO**: `e (a ⊗ 1) e = (E(a) ⊗ 1) e`, com `E` a leitura
    `leituraDe P0` do kernel. -/
theorem a_relacao_de_jones (a η : V) :
    ejones (a * ejones η) = leituraDe P0 a * ejones η := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [ejones_apply, leituraDe, P0, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal,
      Matrix.sub_apply, Matrix.one_apply]

theorem jota_comuta_com_ejones (η : V) : jota (ejones (jota η)) = ejones η := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, ejones_apply, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]

/-- O lado `B` nasce do andar seguinte: `1 ⊗ Z = (Z ⊗ 1)(1 − 2e)`. -/
theorem o_lado_B_sai_da_torre (η : V) : η * Zm = Zm * (η - (2 : ℂ) • ejones η) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [ejones_apply, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

theorem jota_diag_jota (f : Fin 2 → ℂ) (η : V) :
    jota (Matrix.diagonal f * jota η) = η * Matrix.diagonal ![star (f 1), star (f 0)] := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [jota, Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply, Matrix.diagonal]

/-- O comutante de `N = diagonal ⊗ 1`. -/
def NoComutanteDeN (T : V → V) : Prop := ∀ (f : Fin 2 → ℂ) (η : V),
  T (Matrix.diagonal f * η) = Matrix.diagonal f * T η

/-- ★★ `J N′ J` é o comutante do lado `B` diagonal. -/
theorem o_espelho_do_comutante (T : V → V) :
    NoComutanteDeN (fun η => jota (T (jota η))) ↔
      ∀ (g : Fin 2 → ℂ) (η : V), T (η * Matrix.diagonal g) = T η * Matrix.diagonal g := by
  constructor
  · intro h g η
    have e := h ![star (g 1), star (g 0)] (jota η)
    simp only [jota_involutivo, jota_diag_jota] at e
    have e2 := congrArg jota e
    rw [jota_involutivo, jota_diag_jota] at e2
    have hg : (![star (![star (g 1), star (g 0)] 1), star (![star (g 1), star (g 0)] 0)] :
        Fin 2 → ℂ) = g := by
      ext i; fin_cases i <;> simp
    rw [hg] at e2
    exact e2
  · intro h f η
    show jota (T (jota (Matrix.diagonal f * η))) = Matrix.diagonal f * jota (T (jota η))
    have e1 : jota (Matrix.diagonal f * η) = jota η * Matrix.diagonal ![star (f 1), star (f 0)] := by
      have := jota_diag_jota f (jota η); rwa [jota_involutivo] at this
    rw [e1, h, ← jota_diag_jota, jota_involutivo]

theorem P0_mul_diag (g : Fin 2 → ℂ) : Matrix.diagonal g * P0 = P0 * Matrix.diagonal g := by
  simp only [P0, Matrix.diagonal_mul_diagonal]; congr 1; ext i; fin_cases i <;> simp [mul_comm]

theorem P1_mul_diag (g : Fin 2 → ℂ) : Matrix.diagonal g * P1 = P1 * Matrix.diagonal g := by
  simp only [P1, Matrix.diagonal_mul_diagonal]; congr 1; ext i; fin_cases i <;> simp [mul_comm]

/-- ★★★ **O ANDAR SEGUINTE**: um operador linear comuta com o lado `B` diagonal se e só se é
    `η ↦ a₀ η P₀ + a₁ η P₁`, com `a₀` e `a₁` matrizes do lado `A`. Por
    `o_lado_B_diagonal_na_torre`, `η ↦ η P₀` e `η ↦ η P₁` se escrevem com `Z ⊗ 1` e `e`.
    [KNOWN: Jones, 1983] `M₁ = ⟨M, e⟩ = J N′ J`. -/
theorem o_andar_seguinte (T : V →ₗ[ℂ] V) :
    (∀ (g : Fin 2 → ℂ) (η : V), T (η * Matrix.diagonal g) = T η * Matrix.diagonal g) ↔
      ∃ a₀ a₁ : V, ∀ η, T η = a₀ * (η * P0) + a₁ * (η * P1) := by
  constructor
  · intro h
    have hcol : ∀ (k l : Fin 2) (i j : Fin 2), j ≠ l → T (Matrix.single k l 1) i j = 0 := by
      intro k l i j hjl
      have e := h (Pi.single l 1) (Matrix.single k l 1)
      have hs : Matrix.single k l (1 : ℂ) * Matrix.diagonal (Pi.single l 1) = Matrix.single k l 1 := by
        ext a b; by_cases hb : b = l
        · subst hb; simp [Matrix.mul_diagonal]
        · simp [Matrix.mul_diagonal, hb, Ne.symm hb]
      rw [hs] at e
      have := congrFun (congrFun e i) j
      rw [Matrix.mul_diagonal] at this
      simpa [Pi.single_apply, hjl] using this
    refine ⟨Matrix.of fun i k => T (Matrix.single k 0 1) i 0,
      Matrix.of fun i k => T (Matrix.single k 1 1) i 1, fun η => ?_⟩
    have hη : η = η 0 0 • Matrix.single 0 0 1 + η 0 1 • Matrix.single 0 1 1 +
        η 1 0 • Matrix.single 1 0 1 + η 1 1 • Matrix.single 1 1 1 := by
      ext a b; fin_cases a <;> fin_cases b <;> simp
    conv_lhs => rw [hη]
    simp only [map_add, map_smul]
    ext i j
    fin_cases j
    · have h1 := hcol 0 1 i 0 (by decide)
      have h2 := hcol 1 1 i 0 (by decide)
      simp [P0, P1, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal, h1, h2]
      ring
    · have h1 := hcol 0 0 i 1 (by decide)
      have h2 := hcol 1 0 i 1 (by decide)
      simp [P0, P1, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal, h1, h2]
      ring
  · rintro ⟨a₀, a₁, h⟩ g η
    rw [h, h]
    simp only [Matrix.add_mul, Matrix.mul_assoc, P0_mul_diag, P1_mul_diag]


/-- A projeção de Jones tem posto `2` em `4`: mata o setor de sinais iguais e fixa o de sinais
    opostos. [KNOWN: Jones, 1983] o índice `[M₂ : diagonal]` é 2, o inverso do peso de `e`. -/
theorem o_posto_de_e_e_a_metade :
    ejones (Matrix.single 0 0 1) = 0 ∧ ejones (Matrix.single 1 1 1) = 0 ∧
    ejones (Matrix.single 0 1 1) = Matrix.single 0 1 1 ∧
    ejones (Matrix.single 1 0 1) = Matrix.single 1 0 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [ejones_apply]

/-! ### 6b. A torre comutativa: a partição, a fita e o índice -/

section Particao

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A projeção de Jones de uma partição (uma relação de equivalência) de classes de tamanho `m`:
    `e i j = 1/m` se `i ~ j`, `0` se não (a média na classe). -/
noncomputable def eParticao (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) : Matrix ι ι ℂ :=
  Matrix.of fun i j => if R i j then (m : ℂ)⁻¹ else 0

/-- A esperança condicional da partição: a média na classe. -/
noncomputable def mediaNaClasse (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) (f : ι → ℂ) (i : ι) : ℂ :=
  (m : ℂ)⁻¹ * ∑ j ∈ Finset.univ.filter (R i), f j

/-- O bloco da partição: os operadores que só ligam pontos da mesma classe. -/
def Bloco (R : ι → ι → Prop) (A : Matrix ι ι ℂ) : Prop := ∀ i j, ¬ R i j → A i j = 0

variable (R : ι → ι → Prop) [DecidableRel R] (hR : Equivalence R) (m : ℕ)
  (hm : ∀ i, (Finset.univ.filter (R i)).card = m) (hm0 : 0 < m)
include hR

omit [DecidableEq ι] in
theorem conta_os_caminhos (i j : ι) :
    (∑ k, (if R i k then (1 : ℂ) else 0) * (if R k j then 1 else 0)) =
      if R i j then ((Finset.univ.filter (R i)).card : ℂ) else 0 := by
  by_cases hij : R i j
  · rw [if_pos hij, Finset.card_filter, Nat.cast_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    by_cases hik : R i k
    · have hkj : R k j := hR.trans (hR.symm hik) hij
      simp [hik, hkj]
    · simp [hik]
  · rw [if_neg hij]
    refine Finset.sum_eq_zero (fun k _ => ?_)
    by_cases hik : R i k
    · have hkj : ¬ R k j := fun h => hij (hR.trans hik h)
      simp [hik, hkj]
    · simp [hik]

include hm hm0 in
omit [DecidableEq ι] in
/-- `e` é uma projeção. -/
theorem eParticao_idem : eParticao R m * eParticao R m = eParticao R m := by
  have hm' : (m : ℂ) ≠ 0 := by exact_mod_cast hm0.ne'
  ext i j
  have h := conta_os_caminhos R hR i j
  simp only [Matrix.mul_apply, eParticao, Matrix.of_apply]
  have : (∑ k, (if R i k then (m : ℂ)⁻¹ else 0) * (if R k j then (m : ℂ)⁻¹ else 0)) =
      (m : ℂ)⁻¹ * (m : ℂ)⁻¹ * ∑ k, (if R i k then (1 : ℂ) else 0) * (if R k j then 1 else 0) := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun k _ => ?_); split_ifs <;> ring
  rw [this, h, hm i]
  split_ifs
  · field_simp
  · simp

omit hR [DecidableEq ι] in
/-- `e` é real e simétrica: o espelho `J` (a conjugação) a fixa, e ela é autoadjunta. -/
theorem eParticao_real (hR' : Equivalence R) :
    (eParticao R m).map star = eParticao R m ∧ (eParticao R m)ᴴ = eParticao R m := by
  constructor
  · ext i j; simp [eParticao]; split_ifs <;> simp
  · ext i j
    simp only [eParticao, Matrix.conjTranspose_apply, Matrix.of_apply]
    by_cases h : R i j
    · rw [if_pos (hR'.symm h), if_pos h]; simp
    · rw [if_neg (fun h' => h (hR'.symm h')), if_neg h]; simp

include hm in
/-- ★★★ **A RELAÇÃO DE JONES DA PARTIÇÃO**: para uma relação de equivalência com todas as classes
    de tamanho `m`, `e D_f e = D_{E f} e`, com `E` a média na classe. -/
theorem a_relacao_de_jones_da_particao (f : ι → ℂ) :
    eParticao R m * Matrix.diagonal f * eParticao R m =
      Matrix.diagonal (mediaNaClasse R m f) * eParticao R m := by
  ext i j
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.diagonal_mul, eParticao, Matrix.of_apply, mediaNaClasse,
    Finset.sum_filter]
  by_cases hij : R i j
  · rw [if_pos hij, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    by_cases hik : R i k
    · have hkj : R k j := hR.trans (hR.symm hik) hij
      simp [hik, hkj]
    · simp [hik]
  · rw [if_neg hij, mul_zero]
    refine Finset.sum_eq_zero (fun k _ => ?_)
    by_cases hik : R i k
    · have hkj : ¬ R k j := fun h => hij (hR.trans hik h)
      simp [hik, hkj]
    · simp [hik]

/-- ★★ **O COMUTANTE DE N É O BLOCO**: `A` comuta com toda função constante nas classes se e só se
    `A` só liga pontos da mesma classe. -/
theorem o_comutante_de_n_e_o_bloco (A : Matrix ι ι ℂ) :
    (∀ f : ι → ℂ, (∀ i j, R i j → f i = f j) →
        A * Matrix.diagonal f = Matrix.diagonal f * A) ↔ Bloco R A := by
  constructor
  · intro h i j hij
    have hf : ∀ a b, R a b → (fun k => if R i k then (1 : ℂ) else 0) a =
        (fun k => if R i k then (1 : ℂ) else 0) b := by
      intro a b hab
      simp only
      by_cases ha : R i a
      · rw [if_pos ha, if_pos (hR.trans ha hab)]
      · rw [if_neg ha, if_neg (fun hb => ha (hR.trans hb (hR.symm hab)))]
    have e := congrFun (congrFun (h _ hf) i) j
    simp [Matrix.mul_diagonal, Matrix.diagonal_mul, hij, hR.refl i] at e
    exact e.symm
  · intro hA f hf
    ext i j
    rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
    by_cases hij : R i j
    · rw [hf i j hij, mul_comm]
    · rw [hA i j hij]; ring

omit hR in
/-- `J N′ J = N′`: o espelho (a conjugação) leva o bloco no bloco. -/
theorem o_espelho_guarda_o_bloco (A : Matrix ι ι ℂ) : Bloco R A ↔ Bloco R (A.map star) := by
  constructor
  · intro h i j hij; simp [h i j hij]
  · intro h i j hij; have := h i j hij; simpa using this

/-- O andar seguinte da torre: o fecho linear das palavras `D_f e D_g`. -/
def AndarSeguinte (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) : Submodule ℂ (Matrix ι ι ℂ) :=
  Submodule.span ℂ {X | ∃ f g : ι → ℂ, X = Matrix.diagonal f * eParticao R m * Matrix.diagonal g}

include hm0 in
/-- ★★★★ **O ANDAR SEGUINTE É O ESPELHO DO COMUTANTE**: para uma relação de equivalência e
    `m > 0`, uma matriz está no fecho linear das palavras `D_f e D_g` se e só se está no bloco, que
    é o comutante de `N` (`o_comutante_de_n_e_o_bloco`) e o seu espelho
    (`o_espelho_guarda_o_bloco`). [KNOWN: Jones, 1983] `⟨M, e⟩ = J N′ J`. -/
theorem o_andar_seguinte_e_o_bloco (A : Matrix ι ι ℂ) :
    A ∈ AndarSeguinte R m ↔ Bloco R A := by
  have hm' : (m : ℂ) ≠ 0 := by exact_mod_cast hm0.ne'
  constructor
  · intro hA
    refine Submodule.span_induction (p := fun X _ => Bloco R X) ?_ ?_ ?_ ?_ hA
    · rintro X ⟨f, g, rfl⟩ i j hij
      simp [Matrix.mul_diagonal, Matrix.diagonal_mul, eParticao, hij]
    · intro i j _; simp
    · intro X Y _ _ hX hY i j hij; simp [hX i j hij, hY i j hij]
    · intro a X _ hX i j hij; simp [hX i j hij]
  · intro hA
    have hsum : A = ∑ i, ∑ j, (A i j * m) •
        (Matrix.diagonal (Pi.single i 1) * eParticao R m * Matrix.diagonal (Pi.single j 1)) := by
      ext a b
      simp only [Matrix.sum_apply, Matrix.smul_apply, Matrix.mul_diagonal, Matrix.diagonal_mul,
        eParticao, Matrix.of_apply, smul_eq_mul]
      rw [Finset.sum_eq_single a, Finset.sum_eq_single b]
      · by_cases hab : R a b
        · simp [hab]; field_simp
        · simp [hab, hA a b hab]
      · intro j _ hj; simp [hj]
      · simp
      · intro i _ hi
        refine Finset.sum_eq_zero (fun j _ => ?_)
        simp [Pi.single_apply, hi]
      · simp
    rw [hsum]
    refine Submodule.sum_mem _ (fun i _ => Submodule.sum_mem _ (fun j _ => ?_))
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨_, _, rfl⟩)

omit [DecidableEq ι] in
/-- O peso de Markov: `tr(e)/|ι| = 1/m`, o inverso do índice. -/
theorem o_peso_de_markov (hne : 0 < Fintype.card ι) :
    (eParticao R m).trace / (Fintype.card ι : ℂ) = (m : ℂ)⁻¹ := by
  have hc : (Fintype.card ι : ℂ) ≠ 0 := by exact_mod_cast hne.ne'
  simp [Matrix.trace, eParticao, hR.refl]
  field_simp

end Particao

/-! ### 6c. A fita: a torre de Jones do kernel é a partição -/

/-- Na fita de `n + 1` letras, a classe de `x` na partição da mesma cauda tem exatamente dois
    pontos: as duas leituras da primeira letra. -/
theorem a_classe_da_cauda (n : ℕ) (x : Fin (n + 1) → Bool) :
    Finset.univ.filter (fun y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) =
      {Fin.cons false (Fin.tail x), Fin.cons true (Fin.tail x)} := by
  ext y
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_singleton]
  constructor
  · intro h
    have hy : y = Fin.cons (y 0) (Fin.tail y) := (Fin.cons_self_tail y).symm
    rw [hy, ← h]
    cases y 0 <;> simp
  · rintro (rfl | rfl) <;> simp

theorem as_duas_leituras_sao_distintas (n : ℕ) (t : Fin n → Bool) :
    (Fin.cons false t : Fin (n + 1) → Bool) ≠ Fin.cons true t := by
  intro h; have := congrFun h 0; simp at this

theorem a_classe_da_cauda_tem_dois (n : ℕ) (x : Fin (n + 1) → Bool) :
    (Finset.univ.filter (fun y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y)).card = 2 := by
  rw [a_classe_da_cauda, Finset.card_pair (as_duas_leituras_sao_distintas n _)]

theorem a_cauda_e_equivalencia (n : ℕ) :
    Equivalence (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) :=
  ⟨fun _ => rfl, fun h => h.symm, fun h1 h2 => h1.trans h2⟩

/-- ★★★ **A LEITURA DA FITA É A MÉDIA NA CLASSE**: a esperança condicional booleana do kernel,
    `TGLExt.JonesTowerZ.bitExpectation`, é a média na classe da partição da mesma cauda, de classes
    de tamanho 2. -/
theorem a_leitura_da_fita_e_a_media_na_classe (n : ℕ) (f : (Fin (n + 1) → Bool) → ℝ)
    (x : Fin (n + 1) → Bool) :
    mediaNaClasse (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2
        (fun y => (f y : ℂ)) x = (TGLExt.JonesTowerZ.bitExpectation f (Fin.tail x) : ℂ) := by
  unfold mediaNaClasse
  rw [a_classe_da_cauda, Finset.sum_pair (as_duas_leituras_sao_distintas n _)]
  simp [TGLExt.JonesTowerZ.bitExpectation]
  ring

/-- ★★★ **A TORRE INTEIRA DA FITA TEM ÍNDICE `2ⁿ`**: a partição trivial da fita de `n` letras
    (tudo numa classe só, de tamanho `2ⁿ`) tem por média `TGLExt.JonesTowerZ.jonesRead n f`; por
    `o_peso_de_markov`, o peso de `e` é `2⁻ⁿ`. -/
theorem a_torre_inteira_tem_indice_dois_a_n (n : ℕ) (f : (Fin n → Bool) → ℝ) (x : Fin n → Bool) :
    (Finset.univ.filter (fun _ : Fin n → Bool => True)).card = 2 ^ n ∧
    mediaNaClasse (fun _ _ : Fin n → Bool => True) (2 ^ n) (fun y => (f y : ℂ)) x =
      (TGLExt.JonesTowerZ.jonesRead n f : ℂ) := by
  constructor
  · simp
  · unfold mediaNaClasse
    rw [TGLExt.JonesTowerZ.jonesRead_eq_normalized]
    simp [div_eq_inv_mul]


/-! ## 7. As paredes e as sínteses -/

/-- A palavra do lado `B` diagonal escrita na torre: `η P₀ = ½(η + Z(η − 2eη))`,
    `η P₁ = ½(η − Z(η − 2eη))`. -/
theorem o_lado_B_diagonal_na_torre (η : V) :
    η * P0 = (1 / 2 : ℂ) • (η + Zm * (η - (2 : ℂ) • ejones η)) ∧
      η * P1 = (1 / 2 : ℂ) • (η - Zm * (η - (2 : ℂ) • ejones η)) := by
  rw [← o_lado_B_sai_da_torre]
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [P0, P1, Matrix.mul_apply, Fin.sum_univ_two, Matrix.diagonal] <;> ring

/-- ★★ **A PAREDE DO ESPELHO**: nenhum operador linear de `V` é igual a `J`. Ele leva um andar no
    outro: `a ⊗ 1` em `1 ⊗ X ā X` (`o_espelho_leva_a_algebra_de_A_na_de_B`) e o comutante de `N`
    no comutante do lado `B` diagonal (`o_espelho_do_comutante`). -/
theorem j_nao_mora_em_andar_nenhum : ¬ ∃ T : V →ₗ[ℂ] V, ∀ η, T η = jota η := by
  rintro ⟨T, hT⟩
  have h1 := hT ((I : ℂ) • (1 : V))
  rw [map_smul, hT] at h1
  have e := congrFun (congrFun h1 0) 0
  simp [jota, Matrix.mul_apply, Fin.sum_univ_two] at e
  have : (2 : ℂ) * I = 0 := by linear_combination e
  simp at this

/-- ★★ **A PAREDE DO TIPO**: com `κ = log(c/s) ≠ 0`, o fluxo do par volta à identidade em
    `t = 2π/κ`. Em toda cunha ergódica o fluxo não tem período
    (`TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico`); o tipo III não é tipado aqui. -/
theorem o_relogio_do_par_finito_fecha (c s : ℝ) (hκ : Real.log (c / s) ≠ 0) (η : V) :
    fluxo c s (2 * Real.pi / Real.log (c / s)) η = η := by
  have hg : giro (((Real.log (c / s)) : ℂ) * ((2 * Real.pi / Real.log (c / s) : ℝ) : ℂ)) = 1 := by
    have : ((Real.log (c / s)) : ℂ) * ((2 * Real.pi / Real.log (c / s) : ℝ) : ℂ) =
        ((2 * Real.pi : ℝ) : ℂ) := by
      have hκ' : ((Real.log (c / s)) : ℂ) ≠ 0 := by exact_mod_cast hκ
      push_cast; field_simp
    rw [this]
    ext i j; fin_cases i <;> fin_cases j <;> simp [giro, Matrix.diagonal, Complex.exp_neg]
  simp only [fluxo, ladoA, ladoB, giro_transpose]
  rw [hg, Matrix.one_mul, Matrix.mul_one]

/-- ★★★★ **A LUZ É A SIMETRIA COMBINADA DA PROPAGAÇÃO E DA ESTAGNAÇÃO, EM DINÂMICA = CPT**.
    Para `c > 0`: (i) `u` é fixa por todo impulso e tem ritmo próprio nulo se e só se `u = ±c`;
    (ii) um vetor não nulo gera uma reta que todo impulso conserva se e só se o seu intervalo é
    zero; (iii) das quatro reflexões, só `1` e `PT` comutam com todo impulso; (iv) o impulso de
    rapidez `iπ` é `PT`; (v) `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`.
    Leitura [ONTO]: a luz é a simetria combinada da propagação e da estagnação. -/
theorem a_luz_e_cpt (c : ℝ) (hc : 0 < c) :
    (∀ u : ℝ, ((∀ v, |v| < c → compoe c u v = u) ∧ 1 - u ^ 2 / c ^ 2 = 0) ↔ (u = c ∨ u = -c)) ∧
    (∀ w : Fin 2 → ℝ, w ≠ 0 → ((∀ r, ∃ μ : ℝ, impulso r *ᵥ w = μ • w) ↔ intervalo w = 0)) ∧
    (∀ g : Reflexao, (∀ r, g.mat * impulso r = impulso r * g.mat) ↔ (g = .um ∨ g = .pt)) ∧
    impulsoC (Real.pi * I) = matPT.map (fun x : ℝ => (x : ℂ)) ∧
    (∀ (z : ℂ) (v : Fin 2 → ℂ), cpt (impulsoC z *ᵥ cpt v) = impulsoC ((starRingEnd ℂ) z) *ᵥ v) :=
  ⟨(a_luz_e_a_simetria_combinada c hc).1,
   a_luz_e_a_unica_direcao_que_o_impulso_conserva,
   so_a_reflexao_combinada_comuta_com_a_dinamica,
   a_dinamica_no_meio_giro_imaginario_e_pt.1,
   a_cpt_conserva_a_propagacao_e_inverte_o_angulo⟩

/-- ★★★★ **O PAR DE SINAIS OPOSTOS E O ESPELHO**. Para o par `Ψ = c|01⟩ + s|10⟩` com `c, s > 0`:
    o momento angular total o anula; `J Δ^{1/2}(aΨ) = a*Ψ` (Tomita); `Δ` é o giro conjunto no
    ângulo imaginário `−i log(c/s)` e o fluxo real fixa o par; `J (Z ⊗ 1) J = −(1 ⊗ Z)`; `Δ = 1`
    se e só se `c = s`; e `J a* Ψ = aΨ` para toda matriz `a` se e só se `c = s`. -/
theorem o_par_de_sinais_opostos_e_o_espelho (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    ladoA Zm (par c s) + ladoB Zm (par c s) = 0 ∧
    (∀ a : V, jota (meioDelta c s (a * par c s)) = aᴴ * par c s) ∧
    (∀ η, delta c s η = ladoA (giro (-(Real.log (c / s) * I)))
        (ladoB (giro (-(Real.log (c / s) * I))) η)) ∧
    (∀ t, fluxo c s t (par c s) = par c s) ∧
    (∀ η, jota (ladoA Zm (jota η)) = -(ladoB Zm η)) ∧
    ((∀ η, delta c s η = η) ↔ c = s) ∧
    ((∀ a : V, jota (aᴴ * par c s) = a * par c s) ↔ c = s) :=
  ⟨(os_sinais_sao_opostos c s).2, o_tomita_do_par c s hc hs,
   (o_gerador_modular_e_o_momento_angular_total c s hc hs).1,
   (o_gerador_modular_e_o_momento_angular_total c s hc hs).2.1,
   o_espelho_leva_o_spin_de_A_em_menos_o_de_B, so_o_par_maximo_estagna c s hc hs,
   a_parede_da_abertura c s hc hs⟩

open TGLExt.OGravitonEAImagemDaLeitura in
/-- ★★★★ **J É O ÍNDICE** (a ação do espelho na torre de Jones). No par: `e = ½(1 − Z⊗Z)` é
    idempotente, `e a e = E(a) e` com `E` a leitura `leituraDe P0`, `J e J = e`, um operador
    linear `T` tem `J T J` no comutante de `N` se e só se é `η ↦ a₀ η P₀ + a₁ η P₁`, e `η ↦ η P₀`
    se escreve com `Z ⊗ 1` e `e`. Na fita de `n + 1` letras, com a partição da mesma cauda:
    `TGLExt.JonesTowerZ.bitExpectation` é a média na classe, e o fecho linear das palavras
    `D_f e D_g` é o bloco. [KNOWN: Jones, 1983] `M₁ = ⟨M, e⟩ = J N′ J`, e o índice é o inverso do
    peso de `e`. Leitura [ONTO]: `J` é o índice. -/
theorem j_e_o_indice :
    (∀ η : V, ejones (ejones η) = ejones η) ∧
    (∀ a η : V, ejones (a * ejones η) = leituraDe P0 a * ejones η) ∧
    (∀ η : V, jota (ejones (jota η)) = ejones η) ∧
    (∀ T : V →ₗ[ℂ] V, NoComutanteDeN (fun η => jota (T (jota η))) ↔
        ∃ a₀ a₁ : V, ∀ η, T η = a₀ * (η * P0) + a₁ * (η * P1)) ∧
    (∀ η : V, η * P0 = (1 / 2 : ℂ) • (η + Zm * (η - (2 : ℂ) • ejones η))) ∧
    (∀ (n : ℕ) (f : (Fin (n + 1) → Bool) → ℝ) (x : Fin (n + 1) → Bool),
      mediaNaClasse (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2
        (fun y => (f y : ℂ)) x = (TGLExt.JonesTowerZ.bitExpectation f (Fin.tail x) : ℂ)) ∧
    (∀ n : ℕ, ∀ A : Matrix (Fin (n + 1) → Bool) (Fin (n + 1) → Bool) ℂ,
      A ∈ AndarSeguinte (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2 ↔
        Bloco (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) A) :=
  ⟨ejones_idem, a_relacao_de_jones, jota_comuta_com_ejones,
   fun T => (o_espelho_do_comutante T).trans (o_andar_seguinte T),
   fun η => (o_lado_B_diagonal_na_torre η).1,
   a_leitura_da_fita_e_a_media_na_classe,
   fun n A => o_andar_seguinte_e_o_bloco _ (a_cauda_e_equivalencia n) 2 (by norm_num) A⟩


end TGLExt.ALuzEASimetriaCPT
