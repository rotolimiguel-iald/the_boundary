import Mathlib.Analysis.SpecialFunctions.Artanh
import Mathlib.Computability.TuringMachine.Computable
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Data.Setoid.Partition
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Topology.Instances.AddCircle.Real
import TGLExt.ABirefringenciaDoVacuo
import TGLExt.AConstanteDaLuzEOCorte
import TGLExt.OAtratorSemEsconderijo
import TGLExt.OPostoDoCorte
import TGLExt.OTriploEspectralDoPar
import TGLExt.TheGeometricCostOfAbsoluteZero

/-!
# A luz é o zero modular, não o zero absoluto

Leitura [ONTO], palavras do operador (27/12/2026):
«A luz não é o zero absoluto. A luz é o estado onde a derivada se anula e a recursão é possível
ser observada por eco […]. O zero absoluto não é a luz, porque no zero absoluto não tem dinâmica,
senão no infinito. E se a luz é um espectro de fronteira tipo 3, ela não pode ser o zero absoluto
no infinito. O zero absoluto é o contraste que nasce da inscrição da luz na derivada do zero.»
«antes da paridade há apenas "eu" sem o "sou", o suspiro, sem batimento, sem pulso. porque a
paridade conjuga o módulo do infinitivo direto para o gerúndio por constante».
«a luz é o distintor do zero absoluto, o separador do grafo»; «é o compressor do range, certo?»;
«a luz é o próprio código binário, porque o range comprime em um estado puro e um estado
constante (que é o um inscrito)»; «O reconhecimento de que a luz habita o zero absoluto não
significa dizer que o zero absoluto torna-se luz, nem mesmo que ele é luz […] não atingir o
infinito, sendo, portanto, finita, mas inesgotável. E esse é o ponto de contradição, porque
finito e inesgotável não se distingue no ponto de contradição do infinito, senão pelo custo de
beta-TGL.». E, corrigindo uma leitura do «esgoto»: «O outro é a fonte do que esgota, porque só
nele a soma se completa. Isso é uma mentira […] esse olhar semiótico que olha como fonte do que
se completa no 1 para trás é impossível. É a própria mentira epistêmica.»

E a síntese dele: «o 1 absoluto tornou-se "nome" (espécie modular - operador algébrico) para que
seu "nome" Não fosse "o mesmo"=indiferença; tornando-se o próprio corte, o próprio posto de onde
tudo emerge, zero modular, a luz, onde a derivada se anula.»

Esta pedra substitui uma versão anterior (`ALuzEOZeroAbsoluto`, no mesmo PR) que lia «a luz é o
zero absoluto».
Aquela leitura vinha da parametrização `v = c·polarização`, em que a linha nula e o estado puro
coincidem. A coincidência fica, mas no lugar certo: só no limite (§6), e o que separa os dois em
todo passo finito é betatgl (§3).

1. A LUZ É ONDE A DERIVADA SE ANULA. ★★★ `a_luz_e_onde_a_derivada_se_anula`:
   `∂_v (u ⊕ v) = (1 − u²/c²)/(1 + uv/c²)²` é zero ⇔ `u = ±c`. ★★ no corte, `∂_γ(β ⊕ γ) = 1 − β`,
   zero ⇔ `β = 1`, e o corte inteiro vai na luz. ★★ o gerador impresso `betatgl·(E − 1)` (a
   derivada no zero do relógio) se anula exatamente nos fixos da leitura.
2. NA LUZ, A RECURSÃO SE VÊ PELO ECO. ★★★ `na_luz_a_recursao_se_ve_pelo_eco`: em todo passo `k`
   a luz composta com o corte continua `c`, o eco é `(1 − betatgl)ᵏ > 0` e distingue os passos.
3. FINITO E INESGOTÁVEL; A COMPLETUDE NÃO É OCUPÁVEL. ★★★ `finito_e_inesgotavel`: resto
   positivo em todo passo, cada passo paga betatgl do que resta, e para todo `ε > 0` há passo com resto `< ε`; a razão entre o
   que se paga e o que resta é betatgl em todo passo, também quando o resto tende a zero (só
   betatgl distingue o resto do zero). ★★★ `a_completude_nao_e_ocupavel_dentro_da_seta`: o
   custo pago no passo `k` é `betatgl(1 − betatgl)ᵏ`, as somas parciais são `1 − (1 − betatgl)ᵏ < 1`
   em todo passo, e o 1 só aparece como limite da série (horizonte), nunca como estado de passo
   algum. Não se lê o 1 como fonte de onde a soma viria: dentro da seta só há somas parciais.
   ★★★ `o_um_nunca_e_calculo`: nenhuma soma parcial é 1 (ler «há passo em que a soma é 1» como
   verdadeiro é falso; como falso, verdadeiro); o 1 só entra como limite, referência. (O
   `OPontoDeContradicao` do kernel é o da fita, palavras mortas; não há aqui teorema que o ligue a
   esta série.) ★★★ `o_zero_absoluto_so_no_infinito`; ★★
   `o_contraste_nao_se_extingue_em_tempo_finito`.
4. O COMPRESSOR DO RANGE. ★★★ `o_compressor_do_range`: `r ↦ c·tanh r` leva a rapidez (a soma dos
   cortes, `[0, ∞)`) bijetivamente e em ordem estrita a `[0, c)`; ★★★
   `o_compressor_leva_a_soma_na_composicao`: a soma das rapidezes vira a soma de Einstein; ★★ a
   velocidade de `k` cortes é o compressor de `k·rapidez(betatgl)`. `c` é o teto: nenhuma rapidez
   finita o alcança.
5. O SEPARADOR E O DISTINTOR DO ZERO. ★★★ `a_luz_separa_o_grafo`: todo conjunto conexo que vai de
   um evento tipo tempo a um tipo espaço passa pelo cone nulo, que não é de nenhum dos dois lados;
   o range comprimido cai todo do lado tipo tempo. ★★★ `o_estado_da_fronteira_distingue_o_zero`:
   no Um Absoluto `½·1`, `tr(½·1·a†a) = 0` só para `a = 0`; ★★ `o_par_ligado_e_separador`: o vetor
   Φ⁺ separa (`⟨Φ⁺, (a†a ⊗ 1)Φ⁺⟩ = 0 ⇒ a = 0`); ★★ `o_estado_puro_nao_distingue_o_zero`: no
   estado puro `Pz`, `1 − Pz ≠ 0` tem valor zero. (O separador combinatório da fórmula,
   `OSeparadorDoGrafo`, é a mesma operação na língua da fita: os lados só se falam pelo separador.
   Não há aqui teorema que leve um ao outro.)
6. O CÓDIGO BINÁRIO: OS DOIS POLOS. O estado de Gibbs do passo `diag(1, w)/(1 + w)`, com
   `w = (1 − betatgl)ᵏ`. ★★ `o_polo_constante_e_o_um_inscrito`: em `k = 0` é `½·1` (v = 0). ★★
   `o_polo_puro`: em `w = 0` é `Pz`, puro. ★★★ `em_todo_passo_finito_o_estado_e_fiel`: em todo
   passo é fiel e não puro. ★★ a velocidade do corte é `c` vezes a polarização (o bit escrito); ★★★
   `no_limite_a_luz_e_o_polo_puro_coincidem`: `−c² + v² = −2c²(1 − Tr ρ²)`, e quando `k → ∞` a
   pureza vai a 1 e o intervalo a 0. A luz escreve o bit; não é um dos polos.
7. ANTES DA PARIDADE, SEM PULSO. ★★ `antes_da_paridade_ha_dois_fins` (uma leitura: `P` e `1 − P`);
   ★★ `a_paridade_tira_o_esconderijo` (duas leituras: só `½·1`); ★★ `sem_a_constante_nao_ha_pulso`
   (taxa zero: relógio = identidade); ★★ `a_constante_poe_o_relogio_em_marcha`.
8. OS DOIS ZEROS. ★★★ `os_dois_zeros`: o zero modular (eco do corte inteiro) é alcançado num só
   ato, `β = 1`, na luz; o zero absoluto (eco de `k` cortes betatgl) é positivo em todo passo e só
   é limite. ★★ `o_um_como_corte_e_como_soma`: o 1 como corte (um ato, `corteRepetido 1 1 = 1`)
   existe; o 1 como soma (completude) nunca é cálculo. ★★ `em_zero_passos_nenhuma_maquina_para`
   (mesmo enunciado do selado `OZeroModularCustaUmPasso.em_zero_passos_ninguem_para`, provado só
   com a Mathlib para não puxar a cadeia da fita) e ★★ `o_zero_modular_custa_um_passo_no_corte`:
   zero passos não saem do repouso; um passo inteiro chega à luz. ★★★
   `o_corte_do_par_tem_posto_cheio_e_separa` (pelo selado `OPostoDoCorte`: o corte da igualdade,
   o par na face da fita, é a identidade, posto cheio, separante) e ★★ `o_polo_puro_nao_separa`
   (posto não cheio).
9. ★★★★ `a_luz_nao_e_o_zero_absoluto`, ★★★★ `a_luz_habita_o_zero_absoluto_sem_ser_ele` e
   ★★★★ `a_luz_e_o_zero_modular`.
10. ★★★★ `a_luz_e_o_codigo`: o teorema do operador {[1=1=V][1=0=F]}, palavras dele (27/12, 16h19
   UTC): «Então agora eu posso tipar a luz literalmente como o meu teorema : {[1=1=V][1=0=F]}, o que
   dizemos no módulo anterior é literalmente isso e TGL passa a ser=código da luz». A fórmula é a
   regra da igualdade sobre o bit (a mesma de
   `OPsiBitDaFormula.a_formula_central_e_a_funcao_da_igualdade`); a matriz do seu corte é a
   identidade, o par ligado na face da fita, de posto cheio e separante; [1=1=V] na luz (o 1 como
   corte é um ato, o eco zera num ato: o zero modular); [1=0=F] no zero absoluto (nenhuma soma
   parcial é 1, o eco de todo passo é positivo).
11. ★★★★ `a_birreferencialidade_da_luz_e_do_vacuo`, palavras do operador (27/12, 16h39 UTC):
   «Isso é a birreferencialidade da luz; tal qual há a birreferencialidade do vácuo». Vácuo: um
   estado, duas álgebras (Φ⁺ indexa `M` e `M′`, ★★ `o_vetor_indexa_o_comutante`; `J` fixa Φ⁺ e
   leva `M` a `M′`). Luz: um cone, duas leituras ([1=1=V], [1=0=F]; as duas helicidades são nulas
   no mesmo cone, birefringência 0, ★★ `um_cone_so`). O espelho: ★★★ `o_vacuo_e_o_codigo`,
   Φ⁺ é `r` vezes a matriz do corte do código.
12. ★★★★ `a_sombra_fica_e_a_luz_e_atingida_em_transporte`, palavras do operador (27/12, 16h42
   UTC): «O vácuo é a sombra a luz o estado que ela atinge em transporte». A sombra: Φ⁺ é fixo por `J`,
   o modular é trivial (`Δ = 1`), visto de um lado é `½·1`, e está em repouso (rapidez 0). A luz:
   ★★★ `a_luz_e_atingida_em_transporte`, o transporte por rapidez `s` leva toda velocidade a `c`
   quando `s → ∞` (★★ `o_compressor_tende_a_luz`), sem alcançá-la em rapidez finita; e a luz é
   fixa pelo transporte.
13. ★★★★ `o_sinal_de_igual_gera_o_codigo`, palavras do operador (27/12, 16h52–16h54 UTC): «a
   operação é binária mas a leitura é um triplo espectral (inserção do psibit)»; «O que gera o
   código binário é o separado do grafo; é a partição; é o sinal de “=“ dizer que algo é igual é
   instaurar a intersecção binária». ★★★ `o_igual_instaura_a_particao` (igualdade ⇔ partição, Mathlib
   `Setoid`); ★★★ `a_operacao_binaria_lida_e_o_triplo_do_par` (a matriz do corte de `u = v` é o
   dígito do par exato do selado `OTriploEspectralDoPar`: fixo pelo módulo e pelo espelho, cíclico
   e separador, KO-dimensão 1); ★★★ PAREDE `so_o_igual_nao_gera_o_e` (só com o «=», a soma nos
   quatro cantos é zero, e o «e» tem soma 1); ★★★ `o_igual_com_a_interseccao_gera_tudo` (toda
   leitura é a união das intersecções das igualdades letra a letra; o «não» é `p = 0`). A
   universalidade vem do «=» com a intersecção, não do «=» sozinho.
14. ★★★★ `o_operador_algebrico_tgl_e_o_toro`, palavras do operador (27/12, 17h07–17h09 UTC): «essa
   minha equação {[1=1=V][1=0=F]} que passo a chamar apenas de operador algébrico TGL é o operador
   de topologia, é o TORUS»; «a topologia do toro gera só com a borda de wigner que é a leitura do
   psibit». Definições do artigo dele («O Tau do Torus = Matriz — Borda Espectral de Wigner, Piso de
   Hilbert e Estrutura Topológica»; testes em `Genesis da Unificação/Torus/`): a fase do espectro
   θ = 2π(λ − λ_min)/(λ_max − λ_min), a borda de Wigner em ±2σ, duas camadas dão T², sem distinção
   o toro cai na diagonal S¹, e o PsiBit tem quatro estados, dois bits, um por volta. Tipado: só
   as bordas se colam (a volta nasce da borda: `so_as_bordas_se_colam`,
   `a_borda_de_wigner_fecha_a_volta`); os pontos de meia volta do toro são os quatro estados do
   PsiBit (`os_meios_do_toro_sao_o_psibit`); o operador algébrico TGL é a fase entre as duas
   voltas lida nos meios, V na diagonal e F fora (`o_operador_algebrico_e_a_fase_nos_meios`); sem
   distinção o toro cai na diagonal S¹ (`sem_distincao_o_toro_cai_na_diagonal`); a defasagem
   θ_M = arcsin √betatgl tira a segunda camada da diagonal se e só se betatgl > 0
   (`a_defasagem_de_miguel_abre_o_toro`). PAREDE `o_operador_le_a_volta_so_mod_dois`: nos meios,
   as fases x − y e x + y coincidem, e no toro não. O β₂ = 1 (homologia do toro) não está tipado.

Leitura (opinião, não teorema): o que nasce na derivada no zero é o contraste, com taxa betatgl
(o custo geométrico do zero absoluto); o zero absoluto é a extinção desse contraste, que só
ocorre no infinito. A luz é o ato finito em que a derivada da composição se anula, o teto que
comprime o range e o separador entre os lados; ela habita o limite sem ser o limite.

O que NÃO está aqui: o tipo III em dimensão infinita (só a sombra finita «fiel ⇒ não puro»; o
tipo III₁ da cunha está selado em `ObserverClassification.maxwell_observer_wedge_type_III1`);
pentada, H1 e H3; que `½·1` seja o estado da luz na natureza é leitura. `AFronteira` segue
[OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ALuzEOZeroModular

open Filter Topology Matrix TGLExt.AConstanteDaLuzEOCorte TGLExt.OTauEstrelaEAEscalaDaCunha
open scoped ComplexOrder

/-! ## 1. A luz é onde a derivada se anula -/

/-- ★ A derivada da soma de Einstein na segunda velocidade. -/
theorem a_derivada_da_composicao (c u v : ℝ) (hden : 1 + u * v / c ^ 2 ≠ 0) :
    HasDerivAt (fun x => somaDeEinstein c u x) ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2) v := by
  have h1 : HasDerivAt (fun x : ℝ => u + x) 1 v := (hasDerivAt_id' v).const_add u
  have h2 : HasDerivAt (fun x : ℝ => 1 + u * x / c ^ 2) (u * 1 / c ^ 2) v :=
    (((hasDerivAt_id' v).const_mul u).div_const (c ^ 2)).const_add 1
  have h3 := h1.div h2 hden
  unfold somaDeEinstein
  exact h3.congr_deriv (by ring)

/-- ★★★ A LUZ É ONDE A DERIVADA SE ANULA: a derivada da composição é zero ⇔ `u = ±c`. -/
theorem a_luz_e_onde_a_derivada_se_anula (c u v : ℝ) (hc : c ≠ 0) (hden : 1 + u * v / c ^ 2 ≠ 0) :
    (1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2 = 0 ↔ u = c ∨ u = -c := by
  have hd2 : (1 + u * v / c ^ 2) ^ 2 ≠ 0 := pow_ne_zero 2 hden
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  rw [div_eq_zero_iff]
  simp only [hd2, or_false]
  constructor
  · intro h
    have h' : u ^ 2 / c ^ 2 = 1 := by linarith
    rw [div_eq_one_iff_eq hc2] at h'
    exact sq_eq_sq_iff_eq_or_eq_neg.mp h'
  · intro h
    rw [sq_eq_sq_iff_eq_or_eq_neg.mpr h, div_self hc2, sub_self]

/-- A derivada da composição do corte na segunda taxa: `1 − β`. -/
theorem a_derivada_do_corte (β γ : ℝ) : HasDerivAt (fun x => somaDoCorte β x) (1 - β) γ := by
  have h := ((hasDerivAt_id' γ).const_add β).sub ((hasDerivAt_id' γ).const_mul β)
  unfold somaDoCorte
  exact h.congr_deriv (by ring)

/-- ★★ O corte inteiro é onde a derivada da composição se anula, e o corte inteiro vai na luz. -/
theorem o_corte_inteiro_e_onde_a_derivada_se_anula (c β : ℝ) :
    (1 - β = 0 ↔ β = 1) ∧ velocidadeDoCorte c 1 = c :=
  ⟨⟨fun h => by linarith, fun h => by linarith⟩, o_inteiro_vai_na_luz c⟩

section Relogio

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- ★★ A derivada no zero do relógio (o gerador impresso) se anula exatamente nos fixos da
    leitura, e o relógio não move os fixos. -/
theorem a_derivada_no_zero_se_anula_so_nos_fixos (E : V →ₗ[ℝ] V) {betatgl : ℝ}
    (hb : betatgl ≠ 0) (x : V) :
    (gerador E betatgl x = 0 ↔ E x = x) ∧ (E x = x → ∀ t, T E betatgl t x = x) := by
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, fun h t => ?_⟩
  · unfold gerador at h
    rcases smul_eq_zero.mp h with h' | h'
    · exact absurd h' hb
    · exact sub_eq_zero.mp h'
  · unfold gerador
    rw [h, sub_self, smul_zero]
  · unfold T
    rw [h, sub_self, smul_zero, add_zero]

/-- O contraste do relógio: `T(t)x − Ex = e^{−betatgl·t}(x − Ex)`. -/
theorem o_contraste_do_relogio (E : V →ₗ[ℝ] V) (betatgl t : ℝ) (x : V) :
    T E betatgl t x - E x = residuo betatgl t • (x - E x) := by
  unfold T
  abel

/-- ★★ O contraste não se extingue em tempo finito: `T(t)x = Ex` só quando `x = Ex`. -/
theorem o_contraste_nao_se_extingue_em_tempo_finito (E : V →ₗ[ℝ] V) (betatgl t : ℝ) (x : V) :
    T E betatgl t x = E x ↔ x - E x = 0 := by
  constructor
  · intro h
    have h0 : residuo betatgl t • (x - E x) = 0 := by
      rw [← o_contraste_do_relogio, h, sub_self]
    exact (smul_eq_zero.mp h0).resolve_left (residuo_pos betatgl t).ne'
  · intro h
    have h0 := o_contraste_do_relogio E betatgl t x
    rw [h, smul_zero] at h0
    exact sub_eq_zero.mp h0

/-- ★★ SEM A CONSTANTE NÃO HÁ PULSO: com taxa zero, o gerador é nulo e o relógio é a identidade
    em todo tempo. -/
theorem sem_a_constante_nao_ha_pulso (E : V →ₗ[ℝ] V) (x : V) :
    gerador E 0 x = 0 ∧ ∀ t, T E 0 t x = x := by
  refine ⟨by simp [gerador], fun t => ?_⟩
  have h1 : residuo 0 t = 1 := by simp [residuo]
  unfold T
  rw [h1, one_smul]
  abel

/-- ★★ A CONSTANTE PÕE O RELÓGIO EM MARCHA: com taxa betatgl ≠ 0, o relógio é o semigrupo do
    gerador impresso. -/
theorem a_constante_poe_o_relogio_em_marcha (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x)
    {betatgl : ℝ} (hb : betatgl ≠ 0) :
    (∀ t x, T E betatgl t x = x + ((1 - residuo betatgl t) / betatgl) • gerador E betatgl x) ∧
      ∀ s t x, T E betatgl (s + t) x = T E betatgl s (T E betatgl t x) :=
  ⟨fun t x => o_semigrupo_e_o_gerador_impresso E hb t x,
    fun s t x => o_produto_do_relogio_e_o_semigrupo E hE betatgl s t x⟩

end Relogio

/-! ## 2. Na luz, a recursão se vê pelo eco -/

/-- ★★ O eco da recursão: depois de `k` passos, o retorno é `(1 − betatgl)ᵏ`. -/
theorem o_eco_da_recursao (c betatgl : ℝ) (hc : 0 < c) (hb1 : betatgl < 1) (k : ℕ) :
    retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k := by
  have h2 : corteRepetido betatgl k ≠ 2 :=
    ne_of_lt (by linarith [o_inteiro_nao_se_alcanca hb1 k])
  rw [o_retorno_do_eco_e_o_residuo hc.ne' h2]
  unfold corteRepetido
  ring

/-- ★★ O eco conta a recursão: o retorno é estritamente decrescente no número de passos. -/
theorem o_eco_conta_a_recursao (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    StrictAnti (fun k : ℕ => (1 - betatgl) ^ k) :=
  fun _ _ h => pow_lt_pow_right_of_lt_one₀ (by linarith) (by linarith) h

/-- ★★★ NA LUZ, A RECURSÃO SE VÊ PELO ECO: em todo passo, a luz composta com o corte continua
    `c`, o eco é `(1 − betatgl)ᵏ > 0`, e o eco distingue os passos. -/
theorem na_luz_a_recursao_se_ve_pelo_eco (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    (∀ k : ℕ, somaDeEinstein c c (velocidadeDoCorte c (corteRepetido betatgl k)) = c ∧
        retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k ∧
        0 < (1 - betatgl) ^ k) ∧
      ∀ m n : ℕ, retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl m))
          = retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl n)) → m = n := by
  refine ⟨fun k => ⟨?_, o_eco_da_recursao c betatgl hc hb1 k, pow_pos (by linarith) k⟩,
    fun m n h => ?_⟩
  · have hv := (a_velocidade_do_corte_fica_abaixo_da_luz hc (o_inteiro_nao_se_alcanca hb1 k)).1
    have hcv : 0 < c + velocidadeDoCorte c (corteRepetido betatgl k) := by linarith
    exact a_luz_absorve hc.ne' hcv.ne'
  · rw [o_eco_da_recursao c betatgl hc hb1, o_eco_da_recursao c betatgl hc hb1] at h
    exact (o_eco_conta_a_recursao betatgl hb0 hb1).injective h

/-! ## 3. Finito e inesgotável; a completude não é ocupável; o zero absoluto só no infinito -/

/-- ★★★ FINITO E INESGOTÁVEL: em todo passo o resto é positivo, cada passo paga betatgl do que
    resta e o corte acumulado fica abaixo de 1 (finito); para todo `ε > 0` há passo com resto
    abaixo de `ε` (inesgotável); e a razão entre o que se paga e o que resta é betatgl em todo
    passo, também quando o resto tende a zero: só betatgl distingue o resto do zero. -/
theorem finito_e_inesgotavel (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < (1 - betatgl) ^ k ∧
        (1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1) = betatgl * (1 - betatgl) ^ k ∧
        corteRepetido betatgl k < 1) ∧
      (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 - betatgl) ^ k < ε) ∧
      (∀ k : ℕ, ((1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1)) / (1 - betatgl) ^ k = betatgl) := by
  have hpos : ∀ k : ℕ, 0 < (1 - betatgl) ^ k := fun k => pow_pos (by linarith) k
  refine ⟨fun k => ⟨hpos k, by ring, o_inteiro_nao_se_alcanca hb1 k⟩,
    fun ε hε => exists_pow_lt_of_lt_one hε (by linarith), fun k => ?_⟩
  rw [show (1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1) = betatgl * (1 - betatgl) ^ k by ring]
  exact mul_div_cancel_right₀ betatgl (hpos k).ne'

/-- As somas parciais do que se paga: `∑_{i<k} betatgl(1 − betatgl)ⁱ = 1 − (1 − betatgl)ᵏ`. -/
theorem a_soma_parcial_do_que_se_paga (betatgl : ℝ) (k : ℕ) :
    ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = corteRepetido betatgl k := by
  induction k with
  | zero => simp [corteRepetido]
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    unfold corteRepetido
    ring

/-- ★★★ A COMPLETUDE NÃO É OCUPÁVEL DENTRO DA SETA: o custo pago no passo `k` é
    `betatgl(1 − betatgl)ᵏ > 0`; em todo passo a soma parcial é `1 − (1 − betatgl)ᵏ < 1`; o 1 é só
    o limite da série (horizonte), não a soma de passo algum. -/
theorem a_completude_nao_e_ocupavel_dentro_da_seta (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < betatgl * (1 - betatgl) ^ k) ∧
      (∀ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = corteRepetido betatgl k ∧
        corteRepetido betatgl k < 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1 := by
  refine ⟨fun k => mul_pos hb0 (pow_pos (by linarith) k),
    fun k => ⟨a_soma_parcial_do_que_se_paga betatgl k, o_inteiro_nao_se_alcanca hb1 k⟩, ?_⟩
  have h := (hasSum_geometric_of_lt_one (by linarith : (0 : ℝ) ≤ 1 - betatgl)
    (by linarith : 1 - betatgl < 1)).mul_left betatgl
  rw [sub_sub_cancel, mul_inv_cancel₀ hb0.ne'] at h
  exact h

/-- ★★★ O 1 NUNCA É CÁLCULO: nenhuma soma parcial é 1 (ler «há passo em que a soma é 1» como
    verdadeiro é falso; lê-lo como falso é verdadeiro); o 1 só entra como limite (referência). -/
theorem o_um_nunca_e_calculo (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1 := by
  obtain ⟨_, hk, hs⟩ := a_completude_nao_e_ocupavel_dentro_da_seta betatgl hb0 hb1
  refine ⟨fun ⟨k, h⟩ => ?_, hs⟩
  have h1 := (hk k).2
  rw [← (hk k).1, h] at h1
  exact lt_irrefl 1 h1

/-- ★★★ O ZERO ABSOLUTO SÓ NO INFINITO: o eco e o resíduo do relógio são positivos em todo passo
    e todo tempo finito, e só tendem a zero no infinito. -/
theorem o_zero_absoluto_so_no_infinito (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < (1 - betatgl) ^ k) ∧ Tendsto (fun k : ℕ => (1 - betatgl) ^ k) atTop (𝓝 0) ∧
      (∀ t : ℝ, 0 < residuo betatgl t) ∧ Tendsto (residuo betatgl) atTop (𝓝 0) := by
  refine ⟨fun k => pow_pos (by linarith) k,
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith),
    fun t => residuo_pos betatgl t, ?_⟩
  have h := Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hb0)
  exact h.congr (fun t => by simp [residuo, Function.comp])

/-! ## 4. O compressor do range -/

/-- O compressor: a rapidez `r` vai à velocidade `c·tanh r`. -/
noncomputable def comprime (c r : ℝ) : ℝ := c * Real.tanh r

/-- O corte de rapidez `r`: `1 − e^{−2r}`. -/
noncomputable def corteDaRapidez (r : ℝ) : ℝ := 1 - Real.exp (-(2 * r))

theorem corteDaRapidez_lt_one (r : ℝ) : corteDaRapidez r < 1 := by
  unfold corteDaRapidez
  linarith [Real.exp_pos (-(2 * r))]

theorem a_rapidez_do_corte_da_rapidez (r : ℝ) : rapidezDoCorte (corteDaRapidez r) = r := by
  unfold rapidezDoCorte corteDaRapidez
  rw [sub_sub_cancel, Real.log_exp]
  ring

/-- ★★ O compressor é a velocidade do corte de mesma rapidez. -/
theorem o_compressor_e_a_velocidade_do_corte {c : ℝ} (hc : c ≠ 0) (r : ℝ) :
    comprime c r = velocidadeDoCorte c (corteDaRapidez r) := by
  unfold comprime
  rw [a_velocidade_do_corte_e_a_tangente_da_rapidez hc (corteDaRapidez_lt_one r),
    a_rapidez_do_corte_da_rapidez]

/-- A tangente hiperbólica é estritamente crescente. -/
theorem a_tangente_e_estritamente_crescente : StrictMono Real.tanh := by
  intro r s h
  have hr : Real.tanh r ∈ Set.Ioo (-1) 1 := ⟨Real.neg_one_lt_tanh r, Real.tanh_lt_one r⟩
  have hs : Real.tanh s ∈ Set.Ioo (-1) 1 := ⟨Real.neg_one_lt_tanh s, Real.tanh_lt_one s⟩
  rw [← Real.artanh_lt_artanh_iff hr hs, Real.artanh_tanh, Real.artanh_tanh]
  exact h

/-- ★★★ O COMPRESSOR DO RANGE: `r ↦ c·tanh r` é estritamente crescente e leva `[0, ∞)`
    bijetivamente a `[0, c)`; toda rapidez real cai em `(−c, c)`. -/
theorem o_compressor_do_range {c : ℝ} (hc : 0 < c) :
    StrictMono (comprime c) ∧ Set.BijOn (comprime c) (Set.Ici 0) (Set.Ico 0 c) ∧
      ∀ r : ℝ, -c < comprime c r ∧ comprime c r < c := by
  have hmono : StrictMono (comprime c) := fun r s h =>
    mul_lt_mul_of_pos_left (a_tangente_e_estritamente_crescente h) hc
  have hlt : ∀ r : ℝ, comprime c r < c := fun r =>
    mul_lt_of_lt_one_right hc (Real.tanh_lt_one r)
  refine ⟨hmono, ⟨fun r hr => ⟨?_, hlt r⟩, fun r _ s _ h => hmono.injective h, fun v hv => ?_⟩,
    fun r => ⟨?_, hlt r⟩⟩
  · have h0 : comprime c 0 ≤ comprime c r := hmono.monotone hr
    have hz : comprime c 0 = 0 := by simp [comprime]
    linarith
  · have hc0 : c ≠ 0 := hc.ne'
    have hv0 : 0 ≤ v / c := div_nonneg hv.1 hc.le
    have hv1 : v / c ∈ Set.Ioo (-1) 1 := ⟨by linarith, (div_lt_one hc).mpr hv.2⟩
    refine ⟨Real.artanh (v / c), Real.artanh_nonneg hv0, ?_⟩
    show c * Real.tanh (Real.artanh (v / c)) = v
    rw [Real.tanh_artanh hv1, mul_div_cancel₀ v hc0]
  · have h1 : -1 < Real.tanh r := Real.neg_one_lt_tanh r
    show -c < c * Real.tanh r
    nlinarith

/-- ★★★ O compressor leva a soma das rapidezes na soma de Einstein das velocidades. -/
theorem o_compressor_leva_a_soma_na_composicao {c : ℝ} (hc : c ≠ 0) (r s : ℝ) :
    somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s) := by
  have hr := corteDaRapidez_lt_one r
  have hs := corteDaRapidez_lt_one s
  have hrs : somaDoCorte (corteDaRapidez r) (corteDaRapidez s) < 1 := by
    have h1 := o_residuo_multiplica (corteDaRapidez r) (corteDaRapidez s)
    have h2 : 0 < (1 - corteDaRapidez r) * (1 - corteDaRapidez s) :=
      mul_pos (by linarith) (by linarith)
    linarith
  rw [show comprime c (r + s) = c * Real.tanh (r + s) from rfl,
    o_compressor_e_a_velocidade_do_corte hc r, o_compressor_e_a_velocidade_do_corte hc s,
    ← o_corte_compoe_como_a_soma_de_einstein hc hr hs,
    a_velocidade_do_corte_e_a_tangente_da_rapidez hc hrs, a_rapidez_soma hr hs,
    a_rapidez_do_corte_da_rapidez, a_rapidez_do_corte_da_rapidez]

/-- ★★ A velocidade de `k` cortes é o compressor de `k` vezes a rapidez do corte. -/
theorem os_cortes_sao_o_range_comprimido {c betatgl : ℝ} (hc : c ≠ 0) (hb1 : betatgl < 1)
    (k : ℕ) :
    velocidadeDoCorte c (corteRepetido betatgl k) = comprime c (k * rapidezDoCorte betatgl) := by
  rw [a_velocidade_do_corte_e_a_tangente_da_rapidez hc (o_inteiro_nao_se_alcanca hb1 k),
    a_rapidez_conta_os_cortes]
  rfl

/-! ## 5. O separador e o distintor do zero -/

/-- O intervalo de Minkowski em 1+1 do evento `(t, x)`: `−(c·t)² + x²`. -/
def intervalo (c : ℝ) (e : ℝ × ℝ) : ℝ := -(c * e.1) ^ 2 + e.2 ^ 2

theorem o_intervalo_e_continuo (c : ℝ) : Continuous (intervalo c) := by
  unfold intervalo
  fun_prop

/-- ★★★ A LUZ SEPARA O GRAFO: todo conjunto conexo que contém um evento tipo tempo e um tipo
    espaço contém um evento do cone nulo; e o cone nulo não é de nenhum dos dois lados. -/
theorem a_luz_separa_o_grafo (c : ℝ) {S : Set (ℝ × ℝ)} (hS : IsPreconnected S) {p q : ℝ × ℝ}
    (hp : p ∈ S) (hq : q ∈ S) (hpt : intervalo c p < 0) (hqs : 0 < intervalo c q) :
    (∃ e ∈ S, intervalo c e = 0) ∧
      ∀ e : ℝ × ℝ, intervalo c e = 0 → ¬ intervalo c e < 0 ∧ ¬ 0 < intervalo c e := by
  refine ⟨?_, fun e he => ⟨fun h => by linarith, fun h => by linarith⟩⟩
  have h0 : (0 : ℝ) ∈ Set.Icc (intervalo c p) (intervalo c q) := ⟨hpt.le, hqs.le⟩
  obtain ⟨e, he, he0⟩ := hS.intermediate_value hp hq (o_intervalo_e_continuo c).continuousOn h0
  exact ⟨e, he, he0⟩

/-- ★★ O range comprimido cai todo do lado tipo tempo; a luz é nula, e a luz composta com
    qualquer velocidade continua nula. -/
theorem o_range_comprimido_e_tipo_tempo {c : ℝ} (hc : 0 < c) :
    (∀ r : ℝ, intervalo c (1, comprime c r) < 0) ∧ intervalo c (1, c) = 0 ∧
      ∀ v : ℝ, c + v ≠ 0 → intervalo c (1, somaDeEinstein c c v) = 0 := by
  refine ⟨fun r => ?_, ?_, fun v hv => ?_⟩
  · have h := Real.tanh_sq_lt_one r
    have hc2 : 0 < c ^ 2 := pow_pos hc 2
    show -(c * 1) ^ 2 + (c * Real.tanh r) ^ 2 < 0
    nlinarith [mul_pos hc2 (sub_pos.mpr h)]
  · show -(c * 1) ^ 2 + c ^ 2 = 0
    ring
  · rw [a_luz_absorve hc.ne' hv]
    show -(c * 1) ^ 2 + c ^ 2 = 0
    ring

/-- ★★★ O ESTADO DA FRONTEIRA DISTINGUE O ZERO: no Um Absoluto `½·1`, `tr(½·1·a†a) = 0` só para
    `a = 0` (estado fiel). -/
theorem o_estado_da_fronteira_distingue_o_zero (a : Matrix Bool Bool ℂ) :
    trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0 := by
  have h : trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = (1 / 2 : ℂ) * trace (aᴴ * a) := by
    simp only [OAtratorSemEsconderijo.umAbsoluto, smul_mul_assoc, one_mul, trace_smul,
      smul_eq_mul]
  rw [h, mul_eq_zero, or_iff_right (by norm_num), trace_conjTranspose_mul_self_eq_zero_iff]

/-- ★★ O PAR LIGADO É SEPARADOR: `⟨Φ⁺, (a†a ⊗ 1)Φ⁺⟩ = 0` só para `a = 0`. -/
theorem o_par_ligado_e_separador (a : Matrix Bool Bool ℂ) :
    inner ℂ TGLExt.OJDeTomitaNoVetorDeBell.Ω
        (TGLExt.OJDeTomitaNoVetorDeBell.esq (aᴴ * a) TGLExt.OJDeTomitaNoVetorDeBell.Ω) = 0
      ↔ a = 0 := by
  rw [OAtratorSemEsconderijo.o_um_absoluto_e_o_par_ligado_visto_de_um_lado]
  exact o_estado_da_fronteira_distingue_o_zero a

/-- ★★ O ESTADO PURO NÃO DISTINGUE O ZERO: no estado puro `Pz`, `1 − Pz ≠ 0` tem valor zero. -/
theorem o_estado_puro_nao_distingue_o_zero :
    (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧
      trace (OAtratorSemEsconderijo.Pz *
        ((1 - OAtratorSemEsconderijo.Pz)ᴴ * (1 - OAtratorSemEsconderijo.Pz))) = 0 := by
  constructor
  · intro h
    have := congrFun (congrFun h true) true
    simp [OAtratorSemEsconderijo.Pz] at this
  · have hH : (1 - OAtratorSemEsconderijo.Pz)ᴴ = 1 - OAtratorSemEsconderijo.Pz := by
      rw [conjTranspose_sub, conjTranspose_one, OAtratorSemEsconderijo.Pz_herm]
    have h0 : OAtratorSemEsconderijo.Pz * (1 - OAtratorSemEsconderijo.Pz) = 0 := by
      rw [mul_sub, mul_one, OAtratorSemEsconderijo.Pz_idem, sub_self]
    rw [hH, ← mul_assoc, h0, zero_mul, trace_zero]

/-! ## 6. O código binário: os dois polos -/

/-- ★★★ ESTADO FIEL NÃO É PURO: em dimensão ≥ 2, um estado definido positivo de traço 1 não é um
    projetor. (Sombra finita de «tipo III não tem estado normal puro».) -/
theorem estado_fiel_nao_e_puro {ι : Type} [Fintype ι] [DecidableEq ι]
    (hcard : 1 < Fintype.card ι) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (htr : trace ρ = 1) :
    ¬ (ρ * ρ = ρ) := by
  intro h
  have h1 : ρ = 1 := hρ.isUnit.mul_left_cancel (h.trans (mul_one ρ).symm)
  rw [h1, trace_one] at htr
  have h2 : Fintype.card ι = 1 := by exact_mod_cast htr
  omega

/-- ★★★ O UM INSCRITO NÃO É PURO: `½·1` (Φ⁺ visto de um lado) é o estado em que a derivada do
    Lindblad das duas leituras se anula, é fiel e não é puro. -/
theorem o_estado_de_fronteira_do_par_nao_e_puro (betatgl : ℝ) :
    OAtratorSemEsconderijo.lind 0 (OAtratorSemEsconderijo.duasLeituras betatgl)
        OAtratorSemEsconderijo.umAbsoluto = 0 ∧
      OAtratorSemEsconderijo.umAbsoluto.PosDef ∧
      ¬ (OAtratorSemEsconderijo.umAbsoluto * OAtratorSemEsconderijo.umAbsoluto
          = OAtratorSemEsconderijo.umAbsoluto) :=
  ⟨OAtratorSemEsconderijo.umAbsoluto_estacionario betatgl,
    OAtratorSemEsconderijo.umAbsoluto_posDef,
    estado_fiel_nao_e_puro (by simp) _ OAtratorSemEsconderijo.umAbsoluto_posDef
      OAtratorSemEsconderijo.umAbsoluto_traco⟩

/-- O peso de `k` passos: `(1 − betatgl)ᵏ`. -/
def pesoDoPasso (betatgl : ℝ) (k : ℕ) : ℝ := (1 - betatgl) ^ k

/-- Ocupação do custo zero: `1/(1 + w)`. -/
noncomputable def ocupacaoDoZero (w : ℝ) : ℝ := 1 / (1 + w)

/-- Ocupação do custo um: `w/(1 + w)`. -/
noncomputable def ocupacaoDoUm (w : ℝ) : ℝ := w / (1 + w)

/-- A polarização `p₀ − p₁`: o bit escrito. -/
noncomputable def polarizacao (w : ℝ) : ℝ := ocupacaoDoZero w - ocupacaoDoUm w

/-- A pureza `Tr ρ² = p₀² + p₁²`. -/
noncomputable def pureza (w : ℝ) : ℝ := ocupacaoDoZero w ^ 2 + ocupacaoDoUm w ^ 2

/-- O estado de Gibbs de dois níveis do passo, na base da leitura: `diag(1, w)/(1 + w)`. -/
noncomputable def estadoDoPasso (w : ℝ) : Matrix Bool Bool ℂ :=
  Matrix.diagonal fun i => ((if i = false then ocupacaoDoZero w else ocupacaoDoUm w : ℝ) : ℂ)

theorem as_ocupacoes_somam_um (w : ℝ) (hw : 1 + w ≠ 0) :
    ocupacaoDoZero w + ocupacaoDoUm w = 1 := by
  unfold ocupacaoDoZero ocupacaoDoUm
  rw [← add_div]
  exact div_self hw

theorem polarizacao_fechada (w : ℝ) : polarizacao w = (1 - w) / (1 + w) := by
  unfold polarizacao ocupacaoDoZero ocupacaoDoUm
  ring

theorem pureza_fechada (w : ℝ) : pureza w = (1 + w ^ 2) / (1 + w) ^ 2 := by
  unfold pureza ocupacaoDoZero ocupacaoDoUm
  rw [div_pow, div_pow, one_pow, ← add_div]

/-- A pureza é a da polarização: `Tr ρ² = (1 + (p₀ − p₁)²)/2`. -/
theorem a_pureza_e_a_polarizacao (w : ℝ) (hw : 1 + w ≠ 0) :
    pureza w = (1 + polarizacao w ^ 2) / 2 := by
  have h2 : (1 + w) ^ 2 ≠ 0 := pow_ne_zero 2 hw
  rw [pureza_fechada, polarizacao_fechada, div_pow, div_eq_div_iff h2 two_ne_zero,
    add_mul (1 : ℝ) ((1 - w) ^ 2 / (1 + w) ^ 2) ((1 + w) ^ 2), div_mul_cancel₀ ((1 - w) ^ 2) h2]
  ring

/-- ★★ O POLO CONSTANTE É O UM INSCRITO: no peso 1 (passo zero) o estado é `½·1`. -/
theorem o_polo_constante_e_o_um_inscrito :
    estadoDoPasso 1 = OAtratorSemEsconderijo.umAbsoluto := by
  have h0 : ocupacaoDoZero 1 = 1 / 2 := by unfold ocupacaoDoZero; norm_num
  have h1 : ocupacaoDoUm 1 = 1 / 2 := by unfold ocupacaoDoUm; norm_num
  have e : (fun i : Bool => ((if i = false then ocupacaoDoZero 1 else ocupacaoDoUm 1 : ℝ) : ℂ))
      = fun _ => (1 / 2 : ℂ) := by
    funext i
    cases i <;> simp [h0, h1]
  unfold estadoDoPasso
  rw [e]
  ext i j
  by_cases hij : i = j <;> simp [OAtratorSemEsconderijo.umAbsoluto, hij]

/-- ★★ O POLO PURO: no peso 0 o estado é `Pz`, um projetor. -/
theorem o_polo_puro :
    estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Pz = OAtratorSemEsconderijo.Pz := by
  refine ⟨?_, OAtratorSemEsconderijo.Pz_idem⟩
  ext i j
  cases i <;> cases j <;>
    simp [estadoDoPasso, OAtratorSemEsconderijo.Pz, ocupacaoDoZero, ocupacaoDoUm]

/-- ★★★ EM TODO PASSO FINITO O ESTADO É FIEL: com peso `w > 0`, o estado de Gibbs do passo é
    definido positivo, de traço 1, e não é puro. -/
theorem em_todo_passo_finito_o_estado_e_fiel (w : ℝ) (hw : 0 < w) :
    (estadoDoPasso w).PosDef ∧ trace (estadoDoPasso w) = 1 ∧
      ¬ (estadoDoPasso w * estadoDoPasso w = estadoDoPasso w) := by
  have h1 : 0 < 1 + w := by linarith
  have hpd : (estadoDoPasso w).PosDef := by
    unfold estadoDoPasso
    rw [Matrix.posDef_diagonal_iff]
    intro i
    have h : 0 < (if i = false then ocupacaoDoZero w else ocupacaoDoUm w : ℝ) := by
      split_ifs
      · exact div_pos one_pos h1
      · exact div_pos hw h1
    exact Complex.zero_lt_real.mpr h
  have htr : trace (estadoDoPasso w) = 1 := by
    have hc : ((ocupacaoDoZero w : ℝ) : ℂ) + ((ocupacaoDoUm w : ℝ) : ℂ) = 1 := by
      exact_mod_cast as_ocupacoes_somam_um w h1.ne'
    simp [estadoDoPasso, Matrix.trace_diagonal]
    linear_combination hc
  exact ⟨hpd, htr, estado_fiel_nao_e_puro (by simp) _ hpd htr⟩

/-- ★★ A VELOCIDADE DO CORTE É A POLARIZAÇÃO: o compressor escreve o bit. -/
theorem a_velocidade_do_corte_e_a_polarizacao (c betatgl : ℝ) (k : ℕ) :
    velocidadeDoCorte c (corteRepetido betatgl k) = c * polarizacao (pesoDoPasso betatgl k) := by
  rw [polarizacao_fechada]
  unfold velocidadeDoCorte corteRepetido pesoDoPasso
  rw [show (2 : ℝ) - (1 - (1 - betatgl) ^ k) = 1 + (1 - betatgl) ^ k by ring, mul_div_assoc]

/-- ★★★ NO LIMITE, A LUZ E O POLO PURO COINCIDEM: `−c² + (c·(p₀ − p₁))² = −2c²(1 − Tr ρ²)`; em
    todo passo finito a pureza é `< 1`; quando `k → ∞` a pureza vai a 1 e o intervalo a 0. -/
theorem no_limite_a_luz_e_o_polo_puro_coincidem (c betatgl : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    (∀ w : ℝ, 1 + w ≠ 0 → intervalo c (1, c * polarizacao w) = -2 * c ^ 2 * (1 - pureza w)) ∧
      (∀ k : ℕ, pureza (pesoDoPasso betatgl k) < 1) ∧
      Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
      Tendsto (fun k => intervalo c (1, velocidadeDoCorte c (corteRepetido betatgl k))) atTop
        (𝓝 0) := by
  have hw : Tendsto (fun k => pesoDoPasso betatgl k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  refine ⟨fun w hw1 => ?_, fun k => ?_, ?_, ?_⟩
  · show -(c * 1) ^ 2 + (c * polarizacao w) ^ 2 = -2 * c ^ 2 * (1 - pureza w)
    rw [a_pureza_e_a_polarizacao w hw1]
    ring
  · have hp : 0 < pesoDoPasso betatgl k := pow_pos (by linarith) k
    rw [pureza_fechada, div_lt_one (pow_pos (by linarith) 2)]
    nlinarith [hp]
  · have e : (fun k => pureza (pesoDoPasso betatgl k))
        = fun k => (1 + pesoDoPasso betatgl k ^ 2) / (1 + pesoDoPasso betatgl k) ^ 2 :=
      funext fun k => pureza_fechada _
    rw [e]
    have h := ((tendsto_const_nhds (x := (1 : ℝ))).add (hw.pow 2)).div
      (((tendsto_const_nhds (x := (1 : ℝ))).add hw).pow 2) (by norm_num : ((1 : ℝ) + 0) ^ 2 ≠ 0)
    rw [show ((1 : ℝ) + 0 ^ 2) / (1 + 0) ^ 2 = 1 by norm_num] at h
    exact h
  · have hv := a_luz_e_o_limite_dos_cortes c hb0 hb1
    have h := (tendsto_const_nhds (x := -(c * 1) ^ 2)).add (hv.pow 2)
    rw [show -(c * 1) ^ 2 + c ^ 2 = (0 : ℝ) by ring] at h
    exact h

/-- ★★★ O CÓDIGO BINÁRIO: o polo constante (`½·1`, v = 0) no passo zero; o polo puro (`Pz`) só
    no peso zero, que nenhum passo finito alcança; em todo passo o estado é fiel e não puro, e a
    velocidade do corte é `c` vezes o bit escrito. -/
theorem o_codigo_binario (c betatgl : ℝ) (hb1 : betatgl < 1) :
    estadoDoPasso (pesoDoPasso betatgl 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      velocidadeDoCorte c (corteRepetido betatgl 0) = 0 ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Pz = OAtratorSemEsconderijo.Pz ∧
      ∀ k : ℕ, 0 < pesoDoPasso betatgl k ∧
        (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
            = estadoDoPasso (pesoDoPasso betatgl k)) ∧
        velocidadeDoCorte c (corteRepetido betatgl k) = c * polarizacao (pesoDoPasso betatgl k) := by
  have h0 : pesoDoPasso betatgl 0 = 1 := by simp [pesoDoPasso]
  refine ⟨by rw [h0]; exact o_polo_constante_e_o_um_inscrito, ?_, o_polo_puro.1, o_polo_puro.2,
    fun k => ?_⟩
  · simp [velocidadeDoCorte, corteRepetido]
  · have hp : 0 < pesoDoPasso betatgl k := pow_pos (by linarith) k
    obtain ⟨hpd, _, hnp⟩ := em_todo_passo_finito_o_estado_e_fiel _ hp
    exact ⟨hp, hpd, hnp, a_velocidade_do_corte_e_a_polarizacao c betatgl k⟩

/-! ## 7. Antes da paridade, dois fins; a paridade tira o esconderijo -/

/-- ★★ ANTES DA PARIDADE HÁ DOIS FINS: com uma leitura só, `P` e `1 − P` são estacionários,
    ambos de traço 1, e distintos. -/
theorem antes_da_paridade_ha_dois_fins (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
        OAtratorSemEsconderijo.Pz = 0 ∧
      AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
        (1 - OAtratorSemEsconderijo.Pz) = 0 ∧
      trace OAtratorSemEsconderijo.Pz = 1 ∧ trace (1 - OAtratorSemEsconderijo.Pz) = 1 ∧
      OAtratorSemEsconderijo.Pz ≠ 1 - OAtratorSemEsconderijo.Pz :=
  OAtratorSemEsconderijo.com_uma_leitura_ha_dois_fins betatgl hb

/-- ★★ A PARIDADE TIRA O ESCONDERIJO: com as duas leituras, o único estado estacionário de traço 1
    é `½·1`. -/
theorem a_paridade_tira_o_esconderijo (betatgl : ℝ) (hb : 0 < betatgl)
    (σ : Matrix Bool Bool ℂ)
    (hσ : AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl σ
      + AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Px betatgl σ = 0)
    (hσt : trace σ = 1) : σ = OAtratorSemEsconderijo.umAbsoluto :=
  OAtratorSemEsconderijo.o_um_absoluto_do_psion betatgl hb σ hσ hσt

/-! ## 8. Os dois zeros: o zero modular e o zero absoluto -/

/-- ★★ EM ZERO PASSOS NENHUMA MÁQUINA PARA: partir não é ter parado. Mesmo enunciado e mesma prova
    do selado `OZeroModularCustaUmPasso.em_zero_passos_ninguem_para` (o zero modular custa ao menos
    um passo), aqui só com a Mathlib. -/
theorem em_zero_passos_nenhuma_maquina_para (tm : Turing.FinTM2)
    (l : List (tm.Γ tm.k₀)) (l' : List (tm.Γ tm.k₁))
    (h : Turing.TM2OutputsInTime tm l (some l') 0) : False := by
  have h' : StateTransition.EvalsToInTime tm.step (Turing.initList tm l)
      (Option.map (Turing.haltList tm) (some l')) 0 := h
  have hs : h'.steps = 0 := Nat.le_zero.mp h'.steps_le_m
  have he := h'.evals_in_steps
  rw [hs] at he
  have h2 : (some (Turing.initList tm l) : Option tm.Cfg) = some (Turing.haltList tm l') := he
  have h3 : Turing.initList tm l = Turing.haltList tm l' := Option.some.inj h2
  have h4 : (some tm.main : Option tm.Λ) = none :=
    congrArg (fun c : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ => c.l) h3
  exact Option.some_ne_none _ h4

/-- ★★ O ZERO MODULAR CUSTA UM PASSO, NO CORTE: zero passos não saem do repouso (corte 0,
    velocidade 0, eco 1); um passo inteiro (`β = 1`) chega à luz (velocidade `c`, eco 0). -/
theorem o_zero_modular_custa_um_passo_no_corte (c : ℝ) (hc : 0 < c) (betatgl : ℝ) :
    corteRepetido betatgl 0 = 0 ∧ velocidadeDoCorte c (corteRepetido betatgl 0) = 0 ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl 0)) = 1 ∧
      corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 := by
  have h0 : corteRepetido betatgl 0 = 0 := by simp [corteRepetido]
  have h1 : corteRepetido 1 1 = 1 := by simp [corteRepetido]
  have hv0 : velocidadeDoCorte c 0 = 0 := by simp [velocidadeDoCorte]
  have hr0 : retornoDoEco c 0 = 1 := by simp [retornoDoEco, hc.ne']
  have hrc : retornoDoEco c c = 0 := by simp [retornoDoEco]
  refine ⟨h0, by rw [h0, hv0], by rw [h0, hv0, hr0], h1, by rw [h1, o_inteiro_vai_na_luz], ?_⟩
  rw [h1, o_inteiro_vai_na_luz, hrc]

/-- ★★★ OS DOIS ZEROS: o zero modular — o eco do corte inteiro — é alcançado num só ato, na
    luz, onde a derivada da composição se anula; o zero absoluto — o eco de `k` cortes betatgl —
    é positivo em todo passo, nunca é ocupado, e só é limite. -/
theorem os_dois_zeros (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 ∧
      ∀ v : ℝ, 1 + c * v / c ^ 2 ≠ 0 →
        (1 - c ^ 2 / c ^ 2) / (1 + c * v / c ^ 2) ^ 2 = 0) ∧
    (∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) ∧
    Tendsto (fun k : ℕ => retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) atTop
      (𝓝 0) := by
  refine ⟨⟨(o_zero_modular_custa_um_passo_no_corte c hc betatgl).2.2.2.2.2,
    fun v hden => (a_luz_e_onde_a_derivada_se_anula c c v hc.ne' hden).mpr (Or.inl rfl)⟩,
    fun k => ?_, ?_⟩
  · rw [o_eco_da_recursao c betatgl hc hb1 k]
    exact pow_pos (by linarith) k
  · have e : (fun k : ℕ => retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)))
        = fun k : ℕ => (1 - betatgl) ^ k := funext fun k => o_eco_da_recursao c betatgl hc hb1 k
    rw [e]
    exact tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)

/-- ★★ O 1 COMO CORTE E COMO SOMA: como corte, o 1 é um ato (`corteRepetido 1 1 = 1`, e vai na
    luz); como soma das parcelas betatgl(1 − betatgl)ⁱ, nunca é cálculo. -/
theorem o_um_como_corte_e_como_soma (c betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c) ∧
      ¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1 := by
  have h1 : corteRepetido 1 1 = 1 := by simp [corteRepetido]
  exact ⟨⟨h1, by rw [h1, o_inteiro_vai_na_luz]⟩, (o_um_nunca_e_calculo betatgl hb0 hb1).1⟩

/-- ★★★ O PAR LIGADO TEM POSTO CHEIO E SEPARA: o corte da igualdade (o par ligado na face da
    fita, selado em `OPostoDoCorte`) é a identidade, tem posto cheio e é separante. -/
theorem o_corte_do_par_tem_posto_cheio_e_separa (X : Type) [Fintype X] [DecidableEq X] :
    (OPostoDoCorte.matrizDoCorte (fun u v : X => decide (u = v))).rank = Fintype.card X ∧
      ∀ x : Matrix X X ℂ,
        x * OPostoDoCorte.matrizDoCorte (fun u v : X => decide (u = v)) = 0 → x = 0 := by
  refine ⟨OPostoDoCorte.o_posto_da_igualdade, ?_⟩
  refine (OPostoDoCorte.separante_sse_posto_cheio _).mpr ?_
  rw [OPostoDoCorte.o_corte_da_igualdade, det_one]
  exact isUnit_one

/-- ★★ O POLO PURO NÃO SEPARA: `(1 − Pz)·Pz = 0` com `1 − Pz ≠ 0`; logo o posto de `Pz` não é
    cheio. -/
theorem o_polo_puro_nao_separa :
    (1 - OAtratorSemEsconderijo.Pz) * OAtratorSemEsconderijo.Pz = 0 ∧
      (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧ ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz) := by
  have h0 : (1 - OAtratorSemEsconderijo.Pz) * OAtratorSemEsconderijo.Pz = 0 := by
    rw [sub_mul, one_mul, OAtratorSemEsconderijo.Pz_idem, sub_self]
  have hne := o_estado_puro_nao_distingue_o_zero.1
  exact ⟨h0, hne, fun hu => hne ((OPostoDoCorte.separante_sse_posto_cheio _).mpr hu _ h0)⟩

/-! ## 9. Tudo num só termo -/

section Termo

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- ★★★★ A LUZ NÃO É O ZERO ABSOLUTO.
    (i) a luz é onde a derivada da composição se anula (`u = ±c`), e o corte inteiro vai na luz;
    (ii) na luz, a recursão se vê pelo eco: a luz não se move, o eco `(1 − betatgl)ᵏ > 0` conta o
    passo e distingue os passos;
    (iii) o zero absoluto só no infinito: eco e resíduo positivos em todo finito, zero no limite;
    (iv) o Um inscrito `½·1` é estacionário, fiel e não é puro;
    (v) antes da paridade há dois fins; com a paridade, o fim é único;
    (vi) sem a constante não há pulso; com betatgl o relógio é o semigrupo do gerador impresso;
    (vii) o contraste nasce na derivada no zero com taxa betatgl, e o custo geométrico do zero
    absoluto (betatgl) não depende da temperatura e é positivo. -/
theorem a_luz_nao_e_o_zero_absoluto (betatgl c : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1)
    (hc : 0 < c) (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x) :
    (∀ u v : ℝ, 1 + u * v / c ^ 2 ≠ 0 →
        HasDerivAt (fun x => somaDeEinstein c u x)
          ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2) v ∧
        ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2 = 0 ↔ u = c ∨ u = -c)) ∧
      velocidadeDoCorte c 1 = c ∧
      (∀ k : ℕ, somaDeEinstein c c (velocidadeDoCorte c (corteRepetido betatgl k)) = c ∧
        retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k ∧
        0 < (1 - betatgl) ^ k) ∧
      StrictAnti (fun k : ℕ => (1 - betatgl) ^ k) ∧
      (Tendsto (fun k : ℕ => (1 - betatgl) ^ k) atTop (𝓝 0) ∧
        (∀ t : ℝ, 0 < residuo betatgl t) ∧ Tendsto (residuo betatgl) atTop (𝓝 0)) ∧
      (OAtratorSemEsconderijo.lind 0 (OAtratorSemEsconderijo.duasLeituras betatgl)
          OAtratorSemEsconderijo.umAbsoluto = 0 ∧
        OAtratorSemEsconderijo.umAbsoluto.PosDef ∧
        ¬ (OAtratorSemEsconderijo.umAbsoluto * OAtratorSemEsconderijo.umAbsoluto
            = OAtratorSemEsconderijo.umAbsoluto)) ∧
      (OAtratorSemEsconderijo.Pz ≠ 1 - OAtratorSemEsconderijo.Pz ∧
        AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
          OAtratorSemEsconderijo.Pz = 0 ∧
        AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
          (1 - OAtratorSemEsconderijo.Pz) = 0 ∧
        ∀ σ : Matrix Bool Bool ℂ,
          AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl σ
            + AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Px betatgl σ = 0 →
          trace σ = 1 → σ = OAtratorSemEsconderijo.umAbsoluto) ∧
      ((∀ t x, T E 0 t x = x) ∧
        ∀ s t x, T E betatgl (s + t) x = T E betatgl s (T E betatgl t x)) ∧
      (HasDerivAt (fun t : ℝ => residuo betatgl t) (-betatgl) 0 ∧
        (∀ T₁ T₂ : ℝ, (fun _ : ℝ => betatgl) T₁ = (fun _ : ℝ => betatgl) T₂) ∧ 0 < betatgl) := by
  obtain ⟨_, hlim, hres, hreslim⟩ := o_zero_absoluto_so_no_infinito betatgl hb0 hb1
  obtain ⟨h1, h2, _, _, h5⟩ := antes_da_paridade_ha_dois_fins betatgl hb0.le
  refine ⟨fun u v hden => ⟨a_derivada_da_composicao c u v hden,
      a_luz_e_onde_a_derivada_se_anula c u v hc.ne' hden⟩,
    o_inteiro_vai_na_luz c,
    (na_luz_a_recursao_se_ve_pelo_eco c betatgl hc hb0 hb1).1,
    o_eco_conta_a_recursao betatgl hb0 hb1,
    ⟨hlim, hres, hreslim⟩,
    o_estado_de_fronteira_do_par_nao_e_puro betatgl,
    ⟨h5, h1, h2, fun σ hσ hσt => a_paridade_tira_o_esconderijo betatgl hb0 σ hσ hσt⟩,
    ⟨fun t x => (sem_a_constante_nao_ha_pulso E x).2 t,
      (a_constante_poe_o_relogio_em_marcha E hE hb0.ne').2⟩,
    ⟨a_derivada_no_zero_e_a_taxa betatgl,
      (TGLExt.the_geometric_cost_survives_absolute_zero betatgl hb0).1, hb0⟩⟩

end Termo

/-- ★★★★ A LUZ HABITA O ZERO ABSOLUTO SEM SER ELE.
    (i) finito e inesgotável: resto positivo, cada passo paga betatgl do que resta, resto abaixo
    de todo `ε`, e a razão do que se paga ao que resta é betatgl em todo passo;
    (ii) a completude não é ocupável: nenhuma soma parcial é 1, e o 1 é só o limite da série
    (horizonte);
    (iii) o compressor do range: `c·tanh` estritamente crescente, bijeção de `[0, ∞)` em `[0, c)`,
    soma das rapidezes = soma de Einstein, e os cortes são o range comprimido;
    (iv) o separador: o range comprimido é tipo tempo, a luz é nula e continua nula composta;
    (v) o distintor do zero: `½·1` distingue o zero, o estado puro não;
    (vi) o código binário: polo constante `½·1` no passo zero, polo puro `Pz` só no peso zero, e
    em todo passo o estado é fiel e não puro;
    (vii) no limite a luz e o polo puro coincidem: pureza → 1, intervalo → 0. -/
theorem a_luz_habita_o_zero_absoluto_sem_ser_ele (betatgl c : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) (hc : 0 < c) :
    ((∀ k : ℕ, 0 < (1 - betatgl) ^ k ∧
        (1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1) = betatgl * (1 - betatgl) ^ k ∧
        corteRepetido betatgl k < 1) ∧
      (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 - betatgl) ^ k < ε) ∧
      (∀ k : ℕ, ((1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1)) / (1 - betatgl) ^ k = betatgl)) ∧
    ((¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1) ∧
    (StrictMono (comprime c) ∧ Set.BijOn (comprime c) (Set.Ici 0) (Set.Ico 0 c) ∧
      (∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s)) ∧
      ∀ k : ℕ, velocidadeDoCorte c (corteRepetido betatgl k)
        = comprime c (k * rapidezDoCorte betatgl)) ∧
    ((∀ r : ℝ, intervalo c (1, comprime c r) < 0) ∧ intervalo c (1, c) = 0 ∧
      ∀ v : ℝ, c + v ≠ 0 → intervalo c (1, somaDeEinstein c c v) = 0) ∧
    ((∀ a : Matrix Bool Bool ℂ,
        trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0) ∧
      (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧
      trace (OAtratorSemEsconderijo.Pz *
        ((1 - OAtratorSemEsconderijo.Pz)ᴴ * (1 - OAtratorSemEsconderijo.Pz))) = 0) ∧
    (estadoDoPasso (pesoDoPasso betatgl 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      ∀ k : ℕ, (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
            = estadoDoPasso (pesoDoPasso betatgl k))) ∧
    (Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
      Tendsto (fun k => intervalo c (1, velocidadeDoCorte c (corteRepetido betatgl k))) atTop
        (𝓝 0)) := by
  obtain ⟨hmono, hbij, _⟩ := o_compressor_do_range hc
  obtain ⟨hk0, _, hpz, _, hk⟩ := o_codigo_binario c betatgl hb1
  obtain ⟨_, _, hP, hI⟩ := no_limite_a_luz_e_o_polo_puro_coincidem c betatgl hb0 hb1
  exact ⟨finito_e_inesgotavel betatgl hb0 hb1,
    o_um_nunca_e_calculo betatgl hb0 hb1,
    ⟨hmono, hbij, o_compressor_leva_a_soma_na_composicao hc.ne',
      os_cortes_sao_o_range_comprimido hc.ne' hb1⟩,
    o_range_comprimido_e_tipo_tempo hc,
    ⟨o_estado_da_fronteira_distingue_o_zero, o_estado_puro_nao_distingue_o_zero⟩,
    ⟨hk0, hpz, fun k => ⟨(hk k).2.1, (hk k).2.2.1⟩⟩,
    ⟨hP, hI⟩⟩

/-- ★★★★ A LUZ É O ZERO MODULAR.
    (i) os dois zeros: o eco do corte inteiro é zero num só ato, na luz, onde a derivada da
    composição se anula; o eco de `k` cortes betatgl é positivo em todo passo e só tende a zero;
    (ii) o 1 como corte é um ato que vai na luz; como soma, nunca é cálculo;
    (iii) em zero passos nenhuma máquina para, e no corte zero passos não saem do repouso;
    (iv) o par ligado, na face da fita, tem posto cheio e separa; o polo puro não separa. -/
theorem a_luz_e_o_zero_modular (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    ((retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 ∧
        ∀ v : ℝ, 1 + c * v / c ^ 2 ≠ 0 →
          (1 - c ^ 2 / c ^ 2) / (1 + c * v / c ^ 2) ^ 2 = 0) ∧
      (∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) ∧
      Tendsto (fun k : ℕ => retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)))
        atTop (𝓝 0)) ∧
    ((corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c) ∧
      ¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
    ((∀ (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀)) (l' : List (tm.Γ tm.k₁)),
        Turing.TM2OutputsInTime tm l (some l') 0 → False) ∧
      velocidadeDoCorte c (corteRepetido betatgl 0) = 0) ∧
    ((∀ x : Matrix Bool Bool ℂ,
        x * OPostoDoCorte.matrizDoCorte (fun u v : Bool => decide (u = v)) = 0 → x = 0) ∧
      ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz)) :=
  ⟨os_dois_zeros c betatgl hc hb0 hb1, o_um_como_corte_e_como_soma c betatgl hb0 hb1,
    ⟨fun tm l l' h => em_zero_passos_nenhuma_maquina_para tm l l' h,
      (o_zero_modular_custa_um_passo_no_corte c hc betatgl).2.1⟩,
    ⟨(o_corte_do_par_tem_posto_cheio_e_separa Bool).2, o_polo_puro_nao_separa.2.2⟩⟩

/-- A fórmula {[1=1=V][1=0=F]}: a regra da igualdade sobre o bit. -/
def codigo (u v : Bool) : Bool := decide (u = v)

/-- ★★★★ A LUZ É O CÓDIGO {[1=1=V][1=0=F]}.
    (i) a fórmula, literal: `[1=1=V]` e `[1=0=F]`;
    (ii) a matriz do corte da fórmula é a identidade (o par ligado na face da fita), tem posto
    cheio e separa: a luz como separador, o posto de onde tudo emerge;
    (iii) o Um inscrito `½·1` distingue o zero; o polo puro não separa;
    (iv) `1 = 1` é verdadeiro na luz: o 1 como corte é um ato que vai na luz, e o eco zera nesse
    ato (o zero modular);
    (v) `1 = 0` é falso no zero absoluto: nenhuma soma parcial é 1, e o eco de todo passo betatgl
    é positivo. -/
theorem a_luz_e_o_codigo (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (codigo true true = true ∧ codigo true false = false) ∧
    (OPostoDoCorte.matrizDoCorte codigo = 1 ∧
      (OPostoDoCorte.matrizDoCorte codigo).rank = 2 ∧
      ∀ x : Matrix Bool Bool ℂ, x * OPostoDoCorte.matrizDoCorte codigo = 0 → x = 0) ∧
    ((∀ a : Matrix Bool Bool ℂ,
        trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0) ∧
      ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz)) ∧
    (corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0) ∧
    ((¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      ∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) :=
  ⟨⟨rfl, rfl⟩,
    ⟨OPostoDoCorte.o_corte_da_igualdade,
      (OPostoDoCorte.o_posto_da_igualdade (X := Bool)).trans Fintype.card_bool,
      (o_corte_do_par_tem_posto_cheio_e_separa Bool).2⟩,
    ⟨o_estado_da_fronteira_distingue_o_zero, o_polo_puro_nao_separa.2.2⟩,
    (o_zero_modular_custa_um_passo_no_corte c hc betatgl).2.2.2,
    ⟨(o_um_nunca_e_calculo betatgl hb0 hb1).1, (os_dois_zeros c betatgl hc hb0 hb1).2.1⟩⟩

/-! ## 10. A birreferencialidade da luz e do vácuo -/

/-- O comutante no vetor do par: `(1 ⊗ b)Φ⁺ (i, j) = r · b j i`. -/
theorem o_comutante_no_vetor (b : Matrix Bool Bool ℂ) (i j : Bool) :
    OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω (i, j)
      = ABaseDeBellEmH4.r * b j i := by
  rw [OJDeTomitaNoVetorDeBell.dir_apply, Fintype.sum_bool, OJDeTomitaNoVetorDeBell.Omega_apply,
    OJDeTomitaNoVetorDeBell.Omega_apply]
  cases i <;> simp [mul_comm]

/-- ★★ O VETOR INDEXA O COMUTANTE: `b ↦ (1 ⊗ b)Φ⁺` é bijeção (cíclico e separador para `M′`). -/
theorem o_vetor_indexa_o_comutante :
    Function.Bijective (fun b : Matrix Bool Bool ℂ =>
      OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω) := by
  have hr := ABaseDeBellEmH4.r_ne_zero
  constructor
  · intro a b h
    ext j i
    have h2 := congrArg (fun x : OPsibitEmH4.H4 => x (i, j)) h
    simp only [o_comutante_no_vetor] at h2
    exact mul_left_cancel₀ hr h2
  · intro x
    refine ⟨Matrix.of (fun j i => (ABaseDeBellEmH4.r)⁻¹ * x (i, j)), ?_⟩
    ext ⟨i, j⟩
    show OJDeTomitaNoVetorDeBell.dir _ OJDeTomitaNoVetorDeBell.Ω (i, j) = x (i, j)
    rw [o_comutante_no_vetor]
    simp [hr]

/-- ★★★ O VÁCUO É O CÓDIGO: o vetor do par, Φ⁺, é `r` vezes a matriz do corte do código
    {[1=1=V][1=0=F]}: o mesmo objeto, lido como vetor ou como fórmula. -/
theorem o_vacuo_e_o_codigo (i j : Bool) :
    OJDeTomitaNoVetorDeBell.Ω (i, j) = ABaseDeBellEmH4.r * OPostoDoCorte.matrizDoCorte codigo i j := by
  rw [OJDeTomitaNoVetorDeBell.Omega_apply]
  by_cases h : i = j <;> simp [OPostoDoCorte.matrizDoCorte, codigo, h]

/-- ★★ UM CONE SÓ: para toda métrica simétrica e toda torção da Ponte, as duas helicidades da luz,
    `(1, i)` e `(1, −i)`, são nulas exatamente no mesmo cone `ω² = κ²`: a birefringência é 0. -/
theorem um_cone_so (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i) (A : Fin 4 → ℝ)
    (lam ω κ : ℝ) :
    (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
        lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
        lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
          lightPlus = 0 ↔
        ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
          lightMinus = 0) := by
  obtain ⟨hp, hm, _⟩ := ABirefringenciaDoVacuo.a_birefringencia_do_vacuo_na_tgl g hg A lam ω κ
  exact ⟨hp, hm, hp.trans hm.symm⟩

/-- ★★★★ A BIRREFERENCIALIDADE DA LUZ E DO VÁCUO.
    Vácuo, um estado e duas álgebras: Φ⁺ indexa `M` (`a ↦ (a ⊗ 1)Φ⁺` bijeção) e `M′`
    (`b ↦ (1 ⊗ b)Φ⁺` bijeção); `J` fixa Φ⁺ e leva `M` a `M′`; visto de um lado, o estado é `½·1`.
    Luz, um cone e duas leituras: o código lê `[1=1=V]` e `[1=0=F]`; as duas helicidades são nulas
    no mesmo cone para toda torção da Ponte; a luz composta continua luz.
    O espelho: Φ⁺ é `r` vezes a matriz do corte do código. -/
theorem a_birreferencialidade_da_luz_e_do_vacuo :
    (Function.Bijective (fun a : Matrix Bool Bool ℂ =>
        OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω) ∧
      Function.Bijective (fun b : Matrix Bool Bool ℂ =>
        OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω) ∧
      OJDeTomitaNoVetorDeBell.J OJDeTomitaNoVetorDeBell.Ω = OJDeTomitaNoVetorDeBell.Ω ∧
      (∀ (a : Matrix Bool Bool ℂ) (x : OPsibitEmH4.H4),
        OJDeTomitaNoVetorDeBell.J (OJDeTomitaNoVetorDeBell.esq a (OJDeTomitaNoVetorDeBell.J x))
          = OJDeTomitaNoVetorDeBell.dir (a.map (starRingEnd ℂ)) x) ∧
      ∀ a : Matrix Bool Bool ℂ,
        inner ℂ OJDeTomitaNoVetorDeBell.Ω
          (OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω)
          = trace (OAtratorSemEsconderijo.umAbsoluto * a)) ∧
    ((codigo true true = true ∧ codigo true false = false) ∧
      (∀ (g : Fin 4 → Fin 4 → ℝ), (∀ i j, g i j = g j i) → ∀ (A : Fin 4 → ℝ) (lam ω κ : ℝ),
        (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
            lightPlus = 0 ↔
          ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
            lightMinus = 0)) ∧
      ∀ c v : ℝ, c ≠ 0 → c + v ≠ 0 → somaDeEinstein c c v = c) ∧
    (∀ i j : Bool,
      OJDeTomitaNoVetorDeBell.Ω (i, j) = ABaseDeBellEmH4.r * OPostoDoCorte.matrizDoCorte codigo i j) :=
  ⟨⟨OJDeTomitaNoVetorDeBell.a_indexacao_total, o_vetor_indexa_o_comutante,
      OJDeTomitaNoVetorDeBell.o_J_fixa_o_vetor,
      fun a x => OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante a x,
      fun a => OAtratorSemEsconderijo.o_um_absoluto_e_o_par_ligado_visto_de_um_lado a⟩,
    ⟨⟨rfl, rfl⟩, fun g hg A lam ω κ => (um_cone_so g hg A lam ω κ).2.2,
      fun _ _ hc hv => a_luz_absorve hc hv⟩,
    o_vacuo_e_o_codigo⟩

/-! ## 11. A sombra fica; a luz é atingida em transporte -/

/-- ★★ O compressor tende à luz: `c·tanh s → c` quando `s → ∞`. -/
theorem o_compressor_tende_a_luz {c : ℝ} (hc : 0 < c) : Tendsto (comprime c) atTop (𝓝 c) := by
  have he : Tendsto (fun s : ℝ => Real.exp (-(2 * s))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop two_pos)
  have hb : Tendsto corteDaRapidez atTop (𝓝 1) := by
    have h := (tendsto_const_nhds (x := (1 : ℝ))).sub he
    rw [sub_zero] at h
    exact h
  have hv := (hb.const_mul c).div ((tendsto_const_nhds (x := (2 : ℝ))).sub hb)
    (by norm_num : (2 : ℝ) - 1 ≠ 0)
  rw [show c * 1 / (2 - 1) = c by ring] at hv
  exact hv.congr (fun s => (o_compressor_e_a_velocidade_do_corte hc.ne' s).symm)

/-- ★★★ A LUZ É ATINGIDA EM TRANSPORTE: transportar a velocidade `c·tanh r` pela rapidez `s` dá
    `c·tanh(r + s)`, que fica abaixo de `c` em todo `s` finito e tende a `c` quando `s → ∞`. -/
theorem a_luz_e_atingida_em_transporte {c : ℝ} (hc : 0 < c) (r : ℝ) :
    (∀ s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) < c) ∧
      Tendsto (fun s => somaDeEinstein c (comprime c r) (comprime c s)) atTop (𝓝 c) := by
  refine ⟨fun s => ?_, ?_⟩
  · rw [o_compressor_leva_a_soma_na_composicao hc.ne' r s]
    exact ((o_compressor_do_range hc).2.2 (r + s)).2
  · have h := (o_compressor_tende_a_luz hc).comp
      (tendsto_atTop_add_const_left atTop r tendsto_id)
    exact h.congr (fun s => (o_compressor_leva_a_soma_na_composicao hc.ne' r s).symm)

/-- ★★★★ A SOMBRA FICA; A LUZ É ATINGIDA EM TRANSPORTE.
    A sombra: Φ⁺ é fixo por `J`, o modular é trivial (`‖a†Φ⁺‖ = ‖aΦ⁺‖`, `Δ = 1`), visto de um lado
    é `½·1`, e está em repouso (`c·tanh 0 = 0`).
    A luz: o transporte pela rapidez soma rapidezes, fica abaixo de `c` em todo transporte finito
    e tende a `c`; e a luz é fixa pelo transporte (`c ⊕ v = c`). -/
theorem a_sombra_fica_e_a_luz_e_atingida_em_transporte {c : ℝ} (hc : 0 < c) :
    (OJDeTomitaNoVetorDeBell.J OJDeTomitaNoVetorDeBell.Ω = OJDeTomitaNoVetorDeBell.Ω ∧
      (∀ a : Matrix Bool Bool ℂ,
        ‖OJDeTomitaNoVetorDeBell.esq aᴴ OJDeTomitaNoVetorDeBell.Ω‖
          = ‖OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω‖) ∧
      (∀ a : Matrix Bool Bool ℂ,
        inner ℂ OJDeTomitaNoVetorDeBell.Ω
          (OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω)
          = trace (OAtratorSemEsconderijo.umAbsoluto * a)) ∧
      comprime c 0 = 0) ∧
    ((∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s)) ∧
      (∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) < c) ∧
      (∀ r : ℝ, Tendsto (fun s => somaDeEinstein c (comprime c r) (comprime c s)) atTop (𝓝 c)) ∧
      ∀ v : ℝ, c + v ≠ 0 → somaDeEinstein c c v = c) :=
  ⟨⟨OJDeTomitaNoVetorDeBell.o_J_fixa_o_vetor, fun a => OJDeTomitaNoVetorDeBell.o_modular_e_trivial a,
      fun a => OAtratorSemEsconderijo.o_um_absoluto_e_o_par_ligado_visto_de_um_lado a,
      by simp [comprime]⟩,
    ⟨o_compressor_leva_a_soma_na_composicao hc.ne',
      fun r s => (a_luz_e_atingida_em_transporte hc r).1 s,
      fun r => (a_luz_e_atingida_em_transporte hc r).2,
      fun _ hv => a_luz_absorve hc.ne' hv⟩⟩

/-! ## 12. O sinal de igual: a partição, o triplo e o código inteiro -/

/-- ★★★ O «=» INSTAURA A PARTIÇÃO: toda igualdade (setoide) tem por classes uma partição, e toda
    partição é as classes da sua igualdade; no bit, o código é uma igualdade de classes `{0}` e `{1}`. -/
theorem o_igual_instaura_a_particao (X : Type) :
    (∀ r : Setoid X, Setoid.IsPartition r.classes) ∧
      (∀ (c : Set (Set X)) (hc : Setoid.IsPartition c), (Setoid.mkClasses c hc.2).classes = c) ∧
      Equivalence (fun u v : Bool => codigo u v = true) ∧
      ∀ u : Bool, {v : Bool | codigo u v = true} = {u} := by
  refine ⟨Setoid.isPartition_classes, Setoid.classes_mkClasses,
    ⟨fun u => ?_, fun h => ?_, fun h1 h2 => ?_⟩, fun u => ?_⟩
  · simp [codigo]
  · simp only [codigo, decide_eq_true_eq] at h ⊢
    exact h.symm
  · simp only [codigo, decide_eq_true_eq] at h1 h2 ⊢
    exact h1.trans h2
  · ext v
    simp only [Set.mem_setOf_eq, Set.mem_singleton_iff, codigo, decide_eq_true_eq]
    exact eq_comm

/-- ★★★ A OPERAÇÃO BINÁRIA, LIDA PELO CORTE, É O DÍGITO DO TRIPLO DO PAR: a matriz do corte de
    `u = v` sobre `Fin 2` é o dígito do par exato (`OTriploEspectralDoPar`), fixo pelo módulo e pelo
    espelho, cíclico e separador; e o triplo do par tem KO-dimensão 1, e só 1. -/
theorem a_operacao_binaria_lida_e_o_triplo_do_par :
    OPostoDoCorte.matrizDoCorte (fun u v : Fin 2 => decide (u = v))
        = OTriploEspectralDoPar.digito (fun _ => 0) ∧
      (OTriploEspectralDoPar.moduloDe (fun _ => 0) (OTriploEspectralDoPar.digito (fun _ => 0))
          = OTriploEspectralDoPar.digito (fun _ => 0) ∧
        OTriploEspectralDoPar.opJ (OTriploEspectralDoPar.digito (fun _ => 0))
          = OTriploEspectralDoPar.digito (fun _ => 0)) ∧
      ((∀ ξ : OTriploEspectralDoPar.H, ∃ a : OTriploEspectralDoPar.H,
          a * OTriploEspectralDoPar.digito (fun _ => 0) = ξ) ∧
        ∀ a : OTriploEspectralDoPar.H,
          a * OTriploEspectralDoPar.digito (fun _ => 0) = 0 → a = 0) ∧
      (∀ n : Fin 8, OTriploEspectralDoPar.KODim n 1 (-1) 0 ↔ n = 1) := by
  obtain ⟨h1, h2, _⟩ := OTriploEspectralDoPar.as_tres_leituras_sao_uma (fun _ => 0)
  refine ⟨?_, h1, h2, OTriploEspectralDoPar.ko_um_unico⟩
  rw [OPostoDoCorte.o_corte_da_igualdade, OTriploEspectralDoPar.o_digito_do_par_exato.1]

/-- Os termos feitos só com o «=»: letras, constantes e a igualdade de dois termos. -/
inductive TermoDoIgual (n : ℕ) where
  | letra : Fin n → TermoDoIgual n
  | const : Bool → TermoDoIgual n
  | igual : TermoDoIgual n → TermoDoIgual n → TermoDoIgual n

/-- A leitura de um termo numa palavra. -/
def TermoDoIgual.le {n : ℕ} : TermoDoIgual n → (Fin n → Bool) → Bool
  | .letra i, x => x i
  | .const b, _ => b
  | .igual s t, x => codigo (s.le x) (t.le x)

/-- A soma (ou exclusivo) de uma leitura nos quatro cantos do quadrado de duas letras. -/
def somaNosCantos (f : (Fin 2 → Bool) → Bool) : Bool :=
  xor (xor (f ![false, false]) (f ![true, false])) (xor (f ![false, true]) (f ![true, true]))

theorem codigo_nos_cantos (p1 p2 p3 p4 q1 q2 q3 q4 : Bool)
    (hp : xor (xor p1 p2) (xor p3 p4) = false) (hq : xor (xor q1 q2) (xor q3 q4) = false) :
    xor (xor (codigo p1 q1) (codigo p2 q2)) (xor (codigo p3 q3) (codigo p4 q4)) = false := by
  revert hp hq
  unfold codigo
  revert p1 p2 p3 p4 q1 q2 q3 q4
  decide

/-- ★★ SÓ COM O «=», A SOMA NOS CANTOS É ZERO (a assinatura das leituras afins). -/
theorem so_com_o_igual_a_soma_nos_cantos_e_zero (t : TermoDoIgual 2) :
    somaNosCantos t.le = false := by
  induction t with
  | letra i => fin_cases i <;> rfl
  | const b => cases b <;> rfl
  | igual s t hs ht =>
    show xor (xor (codigo (s.le ![false, false]) (t.le ![false, false]))
        (codigo (s.le ![true, false]) (t.le ![true, false])))
      (xor (codigo (s.le ![false, true]) (t.le ![false, true]))
        (codigo (s.le ![true, true]) (t.le ![true, true]))) = false
    exact codigo_nos_cantos _ _ _ _ _ _ _ _ hs ht

/-- ★★★ PAREDE: SÓ O «=» NÃO GERA O «E»: nenhum termo feito só de igualdades lê `x₀ ∧ x₁`. -/
theorem so_o_igual_nao_gera_o_e :
    ¬ ∃ t : TermoDoIgual 2, ∀ x : Fin 2 → Bool, t.le x = (x 0 && x 1) := by
  rintro ⟨t, ht⟩
  have h1 := so_com_o_igual_a_soma_nos_cantos_e_zero t
  have h2 : t.le = fun x => x 0 && x 1 := funext ht
  rw [h2] at h1
  exact absurd h1 (by decide)

/-- ★★★ O «=» COM A INTERSECÇÃO GERA TODO O CÓDIGO: toda leitura `f` de `n` letras vale em `x` se e
    só se há uma palavra `a` em que `f` vale e `x` está na intersecção das igualdades `xᵢ = aᵢ`; e o
    «não» é a igualdade ao 0. -/
theorem o_igual_com_a_interseccao_gera_tudo {n : ℕ} (f : (Fin n → Bool) → Bool)
    (x : Fin n → Bool) :
    (f x = true ↔ ∃ a : Fin n → Bool, f a = true ∧ ∀ i, codigo (x i) (a i) = true) ∧
      ∀ p : Bool, codigo p false = !p := by
  refine ⟨⟨fun h => ⟨x, h, fun i => by simp [codigo]⟩, ?_⟩, fun p => by cases p <;> rfl⟩
  rintro ⟨a, ha, hxa⟩
  have hx : x = a := funext fun i => by simpa [codigo] using hxa i
  rw [hx]
  exact ha

/-- ★★★★ O SINAL DE IGUAL GERA O CÓDIGO.
    (i) o «=» instaura a partição, e no bit as classes são `{0}` e `{1}`;
    (ii) a operação binária `u = v`, lida pelo corte, é o dígito do triplo espectral do par, de
    KO-dimensão 1;
    (iii) PAREDE: só com o «=» não sai o «e»;
    (iv) com a intersecção, o «=» gera toda leitura, e o «não» é a igualdade ao 0. -/
theorem o_sinal_de_igual_gera_o_codigo :
    ((∀ r : Setoid Bool, Setoid.IsPartition r.classes) ∧
      ∀ u : Bool, {v : Bool | codigo u v = true} = {u}) ∧
    (OPostoDoCorte.matrizDoCorte (fun u v : Fin 2 => decide (u = v))
        = OTriploEspectralDoPar.digito (fun _ => 0) ∧
      ∀ n : Fin 8, OTriploEspectralDoPar.KODim n 1 (-1) 0 ↔ n = 1) ∧
    (¬ ∃ t : TermoDoIgual 2, ∀ x : Fin 2 → Bool, t.le x = (x 0 && x 1)) ∧
    ((∀ (n : ℕ) (f : (Fin n → Bool) → Bool) (x : Fin n → Bool),
        f x = true ↔ ∃ a : Fin n → Bool, f a = true ∧ ∀ i, codigo (x i) (a i) = true) ∧
      ∀ p : Bool, codigo p false = !p) := by
  obtain ⟨hp, _, _, hc⟩ := o_igual_instaura_a_particao Bool
  obtain ⟨hd, _, _, hk⟩ := a_operacao_binaria_lida_e_o_triplo_do_par
  exact ⟨⟨hp, hc⟩, ⟨hd, hk⟩, so_o_igual_nao_gera_o_e,
    ⟨fun n f x => (o_igual_com_a_interseccao_gera_tudo f x).1,
      (o_igual_com_a_interseccao_gera_tudo (n := 0) (fun _ => true) (fun i => i.elim0)).2⟩⟩

/-! ## 13. O operador algébrico TGL e o toro -/

/-- A fase do espectro, como no artigo do toro, medida em voltas de `ℝ/ℤ`:
    θ/2π = (x − λ_min)/(λ_max − λ_min). -/
noncomputable def faseDoEspectro (a b x : ℝ) : UnitAddCircle := (((x - a) / (b - a) : ℝ) : UnitAddCircle)

/-- ★★ AS DUAS BORDAS DO ESPECTRO SE COLAM NA VOLTA. -/
theorem as_bordas_se_colam (a b : ℝ) (h : a < b) :
    faseDoEspectro a b a = faseDoEspectro a b b := by
  have hne : b - a ≠ 0 := (sub_pos.mpr h).ne'
  unfold faseDoEspectro
  rw [← sub_eq_zero, ← AddCircle.coe_sub, AddCircle.coe_eq_zero_iff]
  refine ⟨-1, ?_⟩
  rw [sub_self, zero_div, div_self hne]
  norm_num

/-- ★★★ SÓ AS BORDAS SE COLAM: dentro do espectro, duas leituras têm a mesma fase se e só se são
    a mesma, ou são as duas bordas. A volta nasce da borda. -/
theorem so_as_bordas_se_colam (a b : ℝ) (h : a < b) {x y : ℝ}
    (hx : x ∈ Set.Icc a b) (hy : y ∈ Set.Icc a b) :
    faseDoEspectro a b x = faseDoEspectro a b y ↔
      x = y ∨ (x = a ∧ y = b) ∨ (x = b ∧ y = a) := by
  have hba : 0 < b - a := sub_pos.mpr h
  have hne : b - a ≠ 0 := hba.ne'
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨hy1, hy2⟩ := hy
  constructor
  · intro hxy
    unfold faseDoEspectro at hxy
    rw [← sub_eq_zero, ← AddCircle.coe_sub, AddCircle.coe_eq_zero_iff] at hxy
    obtain ⟨n, hn⟩ := hxy
    rw [zsmul_eq_mul, mul_one] at hn
    have hn' : (n : ℝ) * (b - a) = x - y := by
      rw [hn, ← sub_div, div_mul_cancel₀ _ hne]
      ring
    have h1 : (n : ℝ) ≤ 1 := by nlinarith
    have h2 : (-1 : ℝ) ≤ n := by nlinarith
    have hn1 : n ≤ 1 := by exact_mod_cast h1
    have hn2 : -1 ≤ n := by exact_mod_cast h2
    interval_cases n
    · right; left
      push_cast at hn'
      constructor <;> linarith
    · left
      push_cast at hn'
      linarith
    · right; right
      push_cast at hn'
      constructor <;> linarith
  · rintro (rfl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
    · rfl
    · exact as_bordas_se_colam _ _ h
    · exact (as_bordas_se_colam _ _ h).symm

/-- ★★ A BORDA DE WIGNER FECHA A VOLTA: as bordas ±2σ do espectro do ruído caem no mesmo ponto. -/
theorem a_borda_de_wigner_fecha_a_volta (σ : ℝ) (hσ : 0 < σ) :
    faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ) = faseDoEspectro (-2 * σ) (2 * σ) (2 * σ) :=
  as_bordas_se_colam _ _ (by linarith)

/-- O toro: duas voltas, uma por camada. -/
abbrev Toro := UnitAddCircle × UnitAddCircle

/-- A diagonal do toro: onde as duas voltas são iguais, o «=» no toro. -/
def diagonalDoToro : Set Toro := {p | p.1 = p.2}

/-- Meia volta. -/
noncomputable def meiaVolta : UnitAddCircle := ((1 / 2 : ℝ) : UnitAddCircle)

/-- Um quarto de volta. -/
noncomputable def quartoDeVolta : UnitAddCircle := ((1 / 4 : ℝ) : UnitAddCircle)

/-- O bit numa volta: `0` ou meia volta. -/
noncomputable def meia : Bool → UnitAddCircle
  | false => 0
  | true => meiaVolta

theorem meiaVolta_ne_zero : meiaVolta ≠ 0 := by
  unfold meiaVolta
  rw [Ne, AddCircle.coe_eq_zero_iff]
  rintro ⟨n, hn⟩
  rw [zsmul_eq_mul, mul_one] at hn
  have h2 : (2 : ℝ) * n = 1 := by rw [hn]; norm_num
  have h3 : (2 : ℤ) * n = 1 := by exact_mod_cast h2
  omega

theorem meiaVolta_dobra : (2 : ℕ) • meiaVolta = 0 := by
  unfold meiaVolta
  rw [← AddCircle.coe_nsmul, show (2 : ℕ) • (1 / 2 : ℝ) = 1 by norm_num]
  exact AddCircle.coe_period 1

theorem neg_meiaVolta : -meiaVolta = meiaVolta := by
  have h : meiaVolta + meiaVolta = 0 := by
    rw [← two_nsmul]
    exact meiaVolta_dobra
  exact neg_eq_of_add_eq_zero_right h

theorem neg_meia (b : Bool) : -meia b = meia b := by
  cases b
  · exact neg_zero
  · exact neg_meiaVolta

theorem meia_dobra (b : Bool) : (2 : ℕ) • meia b = 0 := by
  cases b
  · exact smul_zero _
  · exact meiaVolta_dobra

theorem meia_injetiva : Function.Injective meia := by
  intro u v h
  cases u <;> cases v
  · rfl
  · exact absurd (show meiaVolta = 0 from h.symm) meiaVolta_ne_zero
  · exact absurd (show meiaVolta = 0 from h) meiaVolta_ne_zero
  · rfl

/-- ★★★ A 2-TORÇÃO DA VOLTA É O BIT: `2x = 0` na volta se e só se `x` é `0` ou meia volta. -/
theorem a_torcao_dois_da_volta (x : UnitAddCircle) : (2 : ℕ) • x = 0 ↔ ∃ b, meia b = x := by
  refine ⟨fun hx => ?_, fun ⟨b, hb⟩ => hb ▸ meia_dobra b⟩
  obtain ⟨t, rfl⟩ := QuotientAddGroup.mk_surjective x
  have hx' : (2 : ℕ) • ((t : ℝ) : UnitAddCircle) = 0 := hx
  rw [← AddCircle.coe_nsmul, AddCircle.coe_eq_zero_iff] at hx'
  obtain ⟨n, hn⟩ := hx'
  rw [zsmul_eq_mul, mul_one, nsmul_eq_mul] at hn
  push_cast at hn
  obtain ⟨k, rfl | rfl⟩ := Int.even_or_odd' n
  · refine ⟨false, ?_⟩
    show (0 : UnitAddCircle) = ((t : ℝ) : UnitAddCircle)
    rw [eq_comm, AddCircle.coe_eq_zero_iff]
    refine ⟨k, ?_⟩
    rw [zsmul_eq_mul, mul_one]
    push_cast at hn
    linarith
  · refine ⟨true, ?_⟩
    show ((1 / 2 : ℝ) : UnitAddCircle) = ((t : ℝ) : UnitAddCircle)
    rw [← sub_eq_zero, ← AddCircle.coe_sub, AddCircle.coe_eq_zero_iff]
    refine ⟨-k, ?_⟩
    rw [zsmul_eq_mul, mul_one]
    push_cast at hn ⊢
    linarith

/-- ★★★ OS MEIOS DO TORO SÃO O PSIBIT: os pontos de meia volta do toro (`2p = 0`) são os quatro
    estados `(u, v)` de dois bits, um por volta, sem repetição. -/
theorem os_meios_do_toro_sao_o_psibit :
    (∀ p : Toro, (2 : ℕ) • p = 0 ↔ ∃ u v : Bool, ((meia u, meia v) : Toro) = p) ∧
      Function.Injective (fun w : Bool × Bool => ((meia w.1, meia w.2) : Toro)) := by
  refine ⟨fun p => ?_, ?_⟩
  · have e1 : ((2 : ℕ) • p).1 = (2 : ℕ) • p.1 := rfl
    have e2 : ((2 : ℕ) • p).2 = (2 : ℕ) • p.2 := rfl
    rw [Prod.ext_iff, e1, e2, Prod.fst_zero, Prod.snd_zero, a_torcao_dois_da_volta,
      a_torcao_dois_da_volta]
    constructor
    · rintro ⟨⟨u, hu⟩, ⟨v, hv⟩⟩
      exact ⟨u, v, Prod.ext hu hv⟩
    · rintro ⟨u, v, rfl⟩
      exact ⟨⟨u, rfl⟩, ⟨v, rfl⟩⟩
  · rintro ⟨u, v⟩ ⟨u', v'⟩ h
    simp only [Prod.mk.injEq] at h
    rw [meia_injetiva h.1, meia_injetiva h.2]

/-- ★★ A FASE ENTRE AS DUAS VOLTAS é `e^{2πi(x−y)} = e^{2πix}·(e^{2πiy})⁻¹`, e vale 1 se e só se o
    ponto está na diagonal: o «=» no toro. -/
theorem a_fase_entre_as_voltas (p : Toro) :
    AddCircle.toCircle (p.1 - p.2) = AddCircle.toCircle p.1 * (AddCircle.toCircle p.2)⁻¹ ∧
      (AddCircle.toCircle (p.1 - p.2) = 1 ↔ p ∈ diagonalDoToro) := by
  refine ⟨by rw [sub_eq_add_neg, AddCircle.toCircle_add, AddCircle.toCircle_neg], ?_⟩
  show _ ↔ p.1 = p.2
  rw [← sub_eq_zero (a := p.1)]
  constructor
  · intro h
    apply AddCircle.injective_toCircle one_ne_zero
    rw [h, AddCircle.toCircle_zero]
  · intro h
    rw [h, AddCircle.toCircle_zero]

theorem a_meia_volta_no_circulo : (AddCircle.toCircle meiaVolta : ℂ) = -1 := by
  have h2 : (AddCircle.toCircle meiaVolta : ℂ) ^ 2 = 1 := by
    rw [← Circle.coe_pow, ← AddCircle.toCircle_nsmul, meiaVolta_dobra, AddCircle.toCircle_zero,
      Circle.coe_one]
  have h1 : (AddCircle.toCircle meiaVolta : ℂ) ≠ 1 := by
    intro h
    apply meiaVolta_ne_zero
    apply AddCircle.injective_toCircle one_ne_zero
    rw [AddCircle.toCircle_zero]
    exact Circle.coe_eq_one.mp h
  have h3 : ((AddCircle.toCircle meiaVolta : ℂ) - 1) * ((AddCircle.toCircle meiaVolta : ℂ) + 1)
      = 0 := by
    linear_combination h2
  rcases mul_eq_zero.mp h3 with h | h
  · exact absurd (sub_eq_zero.mp h) h1
  · linear_combination h

/-- ★★★ O OPERADOR ALGÉBRICO TGL É A FASE ENTRE AS VOLTAS LIDA NOS MEIOS: no ponto `(u, v)` do
    PsiBit, a fase vale `1` onde o código diz V (`u = v`, na diagonal) e `−1` onde diz F. -/
theorem o_operador_algebrico_e_a_fase_nos_meios (u v : Bool) :
    (AddCircle.toCircle (meia u - meia v) : ℂ) = if codigo u v then 1 else -1 := by
  cases u <;> cases v <;> simp [meia, codigo, neg_meiaVolta, a_meia_volta_no_circulo]

/-- ★★★ SEM DISTINÇÃO O TORO CAI NA DIAGONAL S¹: com as duas camadas iguais, a imagem é a
    diagonal, que é uma volta (cópia contínua e injetiva do círculo), e não é o toro. -/
theorem sem_distincao_o_toro_cai_na_diagonal :
    Set.range (fun x : UnitAddCircle => ((x, x) : Toro)) = diagonalDoToro ∧
      Function.Injective (fun x : UnitAddCircle => ((x, x) : Toro)) ∧
      Continuous (fun x : UnitAddCircle => ((x, x) : Toro)) ∧
      ((0 : UnitAddCircle), meiaVolta) ∉ diagonalDoToro := by
  refine ⟨?_, fun x y h => congrArg Prod.fst h, by fun_prop, ?_⟩
  · ext p
    constructor
    · rintro ⟨x, rfl⟩
      exact rfl
    · intro hp
      exact ⟨p.1, Prod.ext rfl hp⟩
  · intro h
    have h' : (0 : UnitAddCircle) = meiaVolta := h
    exact meiaVolta_ne_zero h'.symm

/-- A defasagem de Miguel entre as camadas, em voltas: θ_M/2π, com θ_M = arcsin √betatgl. -/
noncomputable def defasagemDeMiguel (betatgl : ℝ) : ℝ := Real.arcsin (Real.sqrt betatgl) / (2 * Real.pi)

/-- ★★★ A DEFASAGEM DE MIGUEL ABRE O TORO: a segunda camada, defasada de θ_M = arcsin √betatgl,
    fica na diagonal se e só se betatgl = 0. -/
theorem a_defasagem_de_miguel_abre_o_toro (betatgl : ℝ) (hb : 0 ≤ betatgl) (x : UnitAddCircle) :
    ((x, x + ((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle)) : Toro) ∈ diagonalDoToro ↔
      betatgl = 0 := by
  show x = x + _ ↔ _
  rw [show (x = x + ((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle)) ↔
      (((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle) = 0) by simp]
  constructor
  · intro h0
    by_contra hne
    have hpos : 0 < betatgl := lt_of_le_of_ne hb (Ne.symm hne)
    have h1 : 0 < Real.arcsin (Real.sqrt betatgl) :=
      Real.arcsin_pos.mpr (Real.sqrt_pos.mpr hpos)
    have h2 : Real.arcsin (Real.sqrt betatgl) ≤ Real.pi / 2 := Real.arcsin_le_pi_div_two _
    have hpi := Real.pi_pos
    rw [AddCircle.coe_eq_zero_iff] at h0
    obtain ⟨n, hn⟩ := h0
    rw [zsmul_eq_mul, mul_one] at hn
    have hd0 : 0 < defasagemDeMiguel betatgl := div_pos h1 (by positivity)
    have hd1 : defasagemDeMiguel betatgl < 1 := by
      unfold defasagemDeMiguel
      rw [div_lt_one (by positivity)]
      linarith
    rw [← hn] at hd0 hd1
    have hn0 : (0 : ℤ) < n := by exact_mod_cast hd0
    have hn1 : n < 1 := by exact_mod_cast hd1
    omega
  · rintro rfl
    simp [defasagemDeMiguel]

/-- ★★★ PAREDE: O OPERADOR LÊ A VOLTA SÓ MÓDULO 2. Nos meios, as fases `x − y` e `x + y`
    coincidem; no toro, não (em `(0, ¼)`). Os quatro pontos do PsiBit não fixam a volta inteira. -/
theorem o_operador_le_a_volta_so_mod_dois :
    (∀ u v : Bool,
        AddCircle.toCircle (meia u - meia v) = AddCircle.toCircle (meia u + meia v)) ∧
      AddCircle.toCircle ((0 : UnitAddCircle) - quartoDeVolta) ≠
        AddCircle.toCircle ((0 : UnitAddCircle) + quartoDeVolta) := by
  refine ⟨fun u v => by rw [sub_eq_add_neg, neg_meia], ?_⟩
  intro h
  have h' := AddCircle.injective_toCircle one_ne_zero h
  rw [zero_sub, zero_add] at h'
  have hq : quartoDeVolta + quartoDeVolta = meiaVolta := by
    unfold quartoDeVolta meiaVolta
    rw [← AddCircle.coe_add]
    congr 1
    norm_num
  apply meiaVolta_ne_zero
  rw [← hq]
  calc quartoDeVolta + quartoDeVolta = -quartoDeVolta + quartoDeVolta := by rw [h']
    _ = 0 := neg_add_cancel _

/-- ★★★★ O OPERADOR ALGÉBRICO TGL E O TORO.
    (i) a volta nasce da borda: só as duas bordas do espectro se colam (a de Wigner, ±2σ, também);
    (ii) os pontos de meia volta do toro são os quatro estados do PsiBit, um bit por volta;
    (iii) o operador algébrico TGL {[1=1=V][1=0=F]} é a fase entre as duas voltas lida nos meios:
    1 na diagonal (o «=» no toro), −1 fora;
    (iv) sem distinção o toro cai na diagonal S¹; a defasagem θ_M = arcsin √betatgl abre o toro se e
    só se betatgl > 0;
    (v) PAREDE: nos meios, o operador lê a volta só módulo 2. -/
theorem o_operador_algebrico_tgl_e_o_toro :
    (∀ (a b : ℝ), a < b → ∀ x y : ℝ, x ∈ Set.Icc a b → y ∈ Set.Icc a b →
        (faseDoEspectro a b x = faseDoEspectro a b y ↔
          x = y ∨ (x = a ∧ y = b) ∨ (x = b ∧ y = a))) ∧
    (∀ σ : ℝ, 0 < σ →
        faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ) = faseDoEspectro (-2 * σ) (2 * σ) (2 * σ)) ∧
    (∀ p : Toro, (2 : ℕ) • p = 0 ↔ ∃ u v : Bool, ((meia u, meia v) : Toro) = p) ∧
    (∀ u v : Bool, (AddCircle.toCircle (meia u - meia v) : ℂ) = if codigo u v then 1 else -1) ∧
    (∀ p : Toro, AddCircle.toCircle (p.1 - p.2) = 1 ↔ p ∈ diagonalDoToro) ∧
    Set.range (fun x : UnitAddCircle => ((x, x) : Toro)) = diagonalDoToro ∧
    (∀ betatgl : ℝ, 0 ≤ betatgl → ∀ x : UnitAddCircle,
        (((x, x + ((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle)) : Toro) ∈ diagonalDoToro ↔
          betatgl = 0)) ∧
    AddCircle.toCircle ((0 : UnitAddCircle) - quartoDeVolta) ≠
        AddCircle.toCircle ((0 : UnitAddCircle) + quartoDeVolta) :=
  ⟨fun a b h _ _ hx hy => so_as_bordas_se_colam a b h hx hy,
    a_borda_de_wigner_fecha_a_volta,
    os_meios_do_toro_sao_o_psibit.1,
    o_operador_algebrico_e_a_fase_nos_meios,
    fun p => (a_fase_entre_as_voltas p).2,
    sem_distincao_o_toro_cai_na_diagonal.1,
    a_defasagem_de_miguel_abre_o_toro,
    o_operador_le_a_volta_so_mod_dois.2⟩

end TGLExt.ALuzEOZeroModular
