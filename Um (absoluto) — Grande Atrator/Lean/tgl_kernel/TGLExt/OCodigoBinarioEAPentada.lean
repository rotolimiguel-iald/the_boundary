import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import TGLExt.TheMasterFires
import TGLExt.ALuzEOZeroModular

/-!
# O código binário gera a pêntada: o fator de H1 e de H3

Leitura [ONTO], palavras do operador (27/12/2026): «a luz é o próprio código binário, porque o
range comprime em um estado puro e um estado constante (que é o um inscrito); essa distinção
gera a própria identidade, que gera pentada, é o fator H1 e h3».

As definições são as do kernel selado. A **pêntada** é a conclusão do teorema mestre
`emergence_master_full_triad` (v74, `TriadMaster`): de H1 ∧ H2 ∧ H3 seguem (1) o canto de Breuer
`0 < τ(ker) < ⊤`, (2) o Nome pesa 1 (`τ/τ = 1`), (3) o coframe dual `E⁻¹E = 1`, (4) a métrica
soldada lorentziana por congruência e (5) Clausius com o coeficiente de Einstein,
`δQ = κ·δA/(8πG)`. **H1** (MIGUEL) é o certificado `SusyRelativeData` (núcleo não nulo sob um gap
de peso finito); **H2** (CARTAN) é o four-frame invertível; **H3** (EINSTEIN) é o certificado
`HorizonEquilibriumData` (`T = κ/2π`, `δS = δA/4G`, `δQ = T·δS`). O código binário é o de
`ALuzEOZeroModular` (PR 17): o estado do passo `diag(1, w)/(1 + w)`, com o polo constante `½·1`
(o Um inscrito, `w = 1`) e o polo puro `Pz` (`w = 0`, nunca alcançado em passo finito).

1. A DISTINÇÃO GERA A IDENTIDADE. ★★★ `a_distincao_gera_a_identidade`: o polo puro `Pz` e o seu
   complemento, o lock `1 − Pz`, são projetores ortogonais que somam a identidade; o Um inscrito é
   a média deles, `½·1 = ½·Pz + ½·(1 − Pz)`, de traço 1 (ω(I) = 1). ★★★
   `a_paridade_fixa_o_um_inscrito`: a troca dos polos leva `Pz` em `1 − Pz`, e entre os estados de
   leitura `x·Pz + (1 − x)·(1 − Pz)` o único que ela fixa é `x = ½`, o Um inscrito (a Meia-Nat).
2. O POLO PURO É O NÚCLEO DE H1. ★★★ `o_nucleo_do_lock_e_o_polo_puro`: o núcleo do lock é a reta do
   polo puro; ★★★ `o_nucleo_e_onde_a_derivada_se_anula`: é também onde o gerador impresso
   `betatgl·(Pz − 1)` (a derivada no zero do relógio) se anula; ★★ `o_lock_tem_gap_um`: o lock vale
   0 no núcleo e 1 no complemento (gap 1); ★★ `o_peso_do_nucleo`: o núcleo pesa 1. ★★★ `bitSusy`:
   H1 habitado no reticulado dos subespaços de `ℂ²`, com núcleo = polo puro.
3. O SALTO DA DISTINÇÃO É O dS DE H3. A entropia do passo é a entropia de Shannon (nats) das
   ocupações. ★★ `a_polarizacao_e_o_compressor`: a polarização do passo de peso `e^{−2r}` é
   `tanh r` (o range comprimido). ★★★ `a_entropia_dos_polos`: `ln 2` no polo constante, 0 no polo
   puro; ★★ em todo passo finito a entropia é positiva e não passa de `ln 2`; ★★★
   `o_zero_de_entropia_so_no_infinito`: com `0 < betatgl < 1`, positiva em todo passo `k` e zero só
   no limite. ★★★ `horizonteDoBit`: H3 habitado com `δS = ln 2` (o salto entre os polos),
   `δA = 4G·ln 2` e `δQ = (κ/2π)·ln 2`.
4. O FATOR COMUM E A PÊNTADA. ★★★ `o_codigo_binario_e_o_fator_de_H1_e_H3`: a mesma distinção dá as
   duas folhas, o núcleo de H1 (o polo puro, peso 1 = traço de `Pz`) e o `δS` de H3 (a entropia do
   polo constante menos a do polo puro). ★★★★ `a_pentada_nasce_do_codigo_binario`: com o frame
   dos boosts do kernel (`modularFrame`, H2) a pêntada inteira dispara, com `τ(ker) = 1` e
   `δQ = κ·ln 2/(2π)`.
5. O CONE DE LUZ DO BIT. ★★ `o_determinante_do_passo`: `det = p₀·p₁`; ★★★
   `o_intervalo_e_o_determinante`: o intervalo da velocidade do corte é `−4c²·det`; ★★★
   `o_polo_puro_esta_no_cone`: o polo puro tem determinante 0 e intervalo nulo (v = c), o polo
   constante tem `det = ¼`, e todo passo finito é tipo tempo. (Em 3 + 1, o kernel já tem
   `BoostEDissipador.a_forma_de_minkowski_e_o_determinante` e `SpinorToSolder`: a forma de
   Minkowski é o determinante da matriz 2×2 hermitiana.)
6. PAREDE. ★★★ `o_bit_fixa_a_entropia_e_nao_fixa_kappa_nem_G`: o código binário fixa `δS = ln 2`
   em todo habitante, mas `δQ` assume todo valor real quando `κ` varia e `δA` todo valor positivo
   quando `G` varia. A temperatura e a unidade de área seguem INPUT, como dizem a raiz (vi)
   (`state_clock_dichotomy`) e (vii) (`the_form_does_not_fix_the_value`).

★★★★ `o_codigo_binario_gera_a_pentada` junta 1 a 4 num termo.

O que NÃO está aqui: que `κ` e `G` saiam do bit (parede §6); por que quatro (H2 usa o frame dos
boosts do kernel; o código binário dá o determinante, não o QUATRO dos canais de GKLS); que `½·1`
e `Pz` sejam os estados da natureza; quais são as cinco notas da pêntada musical da Lei do
Diminuto (a pêntada do teorema mestre são cinco componentes). `AFronteira` segue [OPEN].
Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCodigoBinarioEAPentada

open Filter Topology Matrix TGLExt.ALuzEOZeroModular
open scoped ENNReal

noncomputable section

/-! ## 1. A distinção gera a identidade -/

/-- O lock: o complemento do polo puro, `1 − Pz` (a outra face do bit). -/
def lock : OAtratorSemEsconderijo.M2 := 1 - OAtratorSemEsconderijo.Pz

/-- ★★★ A DISTINÇÃO GERA A IDENTIDADE: `Pz` e `1 − Pz` são projetores ortogonais que somam a
    identidade; o Um inscrito é a média dos dois, de traço 1; cada polo pesa 1. -/
theorem a_distincao_gera_a_identidade :
    OAtratorSemEsconderijo.Pz + lock = 1 ∧ OAtratorSemEsconderijo.Pz * lock = 0 ∧
      lock * OAtratorSemEsconderijo.Pz = 0 ∧ lock * lock = lock ∧
      OAtratorSemEsconderijo.umAbsoluto =
        (1 / 2 : ℂ) • OAtratorSemEsconderijo.Pz + (1 / 2 : ℂ) • lock ∧
      trace OAtratorSemEsconderijo.umAbsoluto = 1 ∧ trace OAtratorSemEsconderijo.Pz = 1 ∧
      trace lock = 1 := by
  have hP := OAtratorSemEsconderijo.Pz_idem
  have htr := antes_da_paridade_ha_dois_fins 0 le_rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, OAtratorSemEsconderijo.umAbsoluto_traco, htr.2.2.1, htr.2.2.2.1⟩
  · unfold lock
    abel
  · unfold lock
    rw [mul_sub, mul_one, hP, sub_self]
  · unfold lock
    rw [sub_mul, one_mul, hP, sub_self]
  · unfold lock
    rw [sub_mul, one_mul, mul_sub, mul_one, hP]
    abel
  · unfold lock OAtratorSemEsconderijo.umAbsoluto
    module

/-- A troca dos polos (a paridade do bit). -/
def troca : OAtratorSemEsconderijo.M2 := Matrix.of fun i j => if i = j then 0 else 1

/-- ★★ A troca é uma involução e leva o polo puro no lock. -/
theorem a_troca_inverte_os_polos :
    troca * troca = 1 ∧ troca * OAtratorSemEsconderijo.Pz * troca = lock := by
  constructor
  · ext i j
    cases i <;> cases j <;> simp [troca, Matrix.mul_apply, Matrix.one_apply]
  · ext i j
    cases i <;> cases j <;>
      simp [troca, lock, OAtratorSemEsconderijo.Pz, Matrix.mul_apply, Matrix.one_apply]

/-- O estado de leitura de peso `x`: `x·Pz + (1 − x)·(1 − Pz)`. -/
def estadoDeLeitura (x : ℝ) : OAtratorSemEsconderijo.M2 :=
  (x : ℂ) • OAtratorSemEsconderijo.Pz + ((1 - x : ℝ) : ℂ) • lock

theorem estadoDeLeitura_meia : estadoDeLeitura (1 / 2) = OAtratorSemEsconderijo.umAbsoluto := by
  rw [a_distincao_gera_a_identidade.2.2.2.2.1]
  have h1 : ((1 / 2 : ℝ) : ℂ) = 1 / 2 := by norm_num
  have h2 : ((1 - 1 / 2 : ℝ) : ℂ) = 1 / 2 := by norm_num
  unfold estadoDeLeitura
  rw [h1, h2]

theorem entrada_ff (x : ℝ) : estadoDeLeitura x false false = (x : ℂ) := by
  simp [estadoDeLeitura, lock, OAtratorSemEsconderijo.Pz]

theorem entrada_troca_ff (x : ℝ) :
    (troca * estadoDeLeitura x * troca) false false = ((1 - x : ℝ) : ℂ) := by
  simp [estadoDeLeitura, troca, lock, OAtratorSemEsconderijo.Pz, Matrix.mul_apply]

/-- ★★★ A PARIDADE FIXA O UM INSCRITO: entre os estados de leitura, a troca dos polos fixa só o de
    peso `½`, que é `½·1` (a Meia-Nat: `x = 1 − x`). -/
theorem a_paridade_fixa_o_um_inscrito (x : ℝ) :
    troca * estadoDeLeitura x * troca = estadoDeLeitura x ↔ x = 1 / 2 := by
  constructor
  · intro h
    have h1 := congrArg (fun M : OAtratorSemEsconderijo.M2 => M false false) h
    simp only [entrada_troca_ff, entrada_ff] at h1
    have h2 : (1 - x : ℝ) = x := by exact_mod_cast h1
    linarith
  · rintro rfl
    rw [estadoDeLeitura_meia]
    unfold OAtratorSemEsconderijo.umAbsoluto
    rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, a_troca_inverte_os_polos.1]

/-! ## 2. O polo puro é o núcleo de H1 (MIGUEL) -/

/-- O vetor do polo puro. -/
def ePuro : Bool → ℂ := Pi.single false 1

/-- O núcleo: a reta do polo puro. -/
def nucleoDoBit : Submodule ℂ (Bool → ℂ) := Submodule.span ℂ {ePuro}

theorem ePuro_ne_zero : ePuro ≠ 0 := by
  intro h
  have h1 := congrFun h false
  simp [ePuro] at h1

theorem mem_nucleoDoBit_iff (v : Bool → ℂ) : v ∈ nucleoDoBit ↔ v true = 0 := by
  unfold nucleoDoBit
  rw [Submodule.mem_span_singleton]
  constructor
  · rintro ⟨a, rfl⟩
    simp [ePuro]
  · intro h
    refine ⟨v false, ?_⟩
    funext i
    cases i <;> simp [ePuro, h]

theorem Pz_mulVec (v : Bool → ℂ) :
    OAtratorSemEsconderijo.Pz *ᵥ v = fun i => if i = false then v false else 0 := by
  funext i
  cases i <;> simp [OAtratorSemEsconderijo.Pz, Matrix.mulVec, dotProduct]

theorem lock_mulVec (v : Bool → ℂ) : lock *ᵥ v = fun i => if i = false then 0 else v true := by
  unfold lock
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pz_mulVec]
  funext i
  cases i <;> simp

/-- ★★★ O NÚCLEO DO LOCK É O POLO PURO. -/
theorem o_nucleo_do_lock_e_o_polo_puro :
    LinearMap.ker (Matrix.toLin' lock) = nucleoDoBit := by
  ext v
  rw [LinearMap.mem_ker, Matrix.toLin'_apply, lock_mulVec, mem_nucleoDoBit_iff]
  constructor
  · intro h
    simpa using congrFun h true
  · intro h
    funext i
    cases i <;> simp [h]

/-- ★★★ O NÚCLEO É ONDE A DERIVADA SE ANULA: um vetor está na reta do polo puro exatamente quando o
    gerador impresso da leitura `Pz` (a derivada no zero do relógio, `betatgl·(Pz − 1)`) se anula
    nele. -/
theorem o_nucleo_e_onde_a_derivada_se_anula {betatgl : ℝ} (hb : betatgl ≠ 0) (v : Bool → ℂ) :
    v ∈ nucleoDoBit ↔
      OTauEstrelaEAEscalaDaCunha.gerador
        ((Matrix.toLin' OAtratorSemEsconderijo.Pz).restrictScalars ℝ) betatgl v = 0 := by
  rw [(a_derivada_no_zero_se_anula_so_nos_fixos
    ((Matrix.toLin' OAtratorSemEsconderijo.Pz).restrictScalars ℝ) hb v).1, mem_nucleoDoBit_iff]
  change v true = 0 ↔ OAtratorSemEsconderijo.Pz *ᵥ v = v
  rw [Pz_mulVec]
  constructor
  · intro h
    funext i
    cases i <;> simp [h]
  · intro h
    have h1 := congrFun h true
    simpa using h1.symm

/-- ★★ O LOCK TEM GAP UM: vale 0 no núcleo e 1 no complemento, e é um projetor. -/
theorem o_lock_tem_gap_um (v : Bool → ℂ) :
    (v ∈ nucleoDoBit → lock *ᵥ v = 0) ∧ (v false = 0 → lock *ᵥ v = v) ∧ lock * lock = lock := by
  refine ⟨fun h => ?_, fun h => ?_, a_distincao_gera_a_identidade.2.2.2.1⟩
  · rw [mem_nucleoDoBit_iff] at h
    rw [lock_mulVec]
    funext i
    cases i <;> simp [h]
  · rw [lock_mulVec]
    funext i
    cases i <;> simp [h]

/-- ★★ O NÚCLEO PESA 1. -/
theorem o_peso_do_nucleo : dimOrTop ℂ nucleoDoBit = 1 := by
  unfold nucleoDoBit
  rw [dimOrTop_of_finite ℂ inferInstance, finrank_span_singleton ePuro_ne_zero, Nat.cast_one]

/-- O traço-dimensão no reticulado dos subespaços de `ℂ²`, subaditivo. -/
def tracoDoBit : SubadditiveTraceData (Submodule ℂ (Bool → ℂ)) where
  toSemifiniteTraceData := semifiniteDimTrace ℂ (Bool → ℂ)
  subadd := fun p q => dimOrTop_subadd ℂ p q

theorem tracoDoBit_tau (S : Submodule ℂ (Bool → ℂ)) : tracoDoBit.tau S = dimOrTop ℂ S := rfl

/-- ★★★ H1 HABITADO PELO CÓDIGO BINÁRIO: núcleo = gap = reta do polo puro; livre com gap vazio;
    a inscrição (a diferença) é de posto um. -/
def bitSusy : SusyRelativeData (Submodule ℂ (Bool → ℂ)) tracoDoBit where
  ker := nucleoDoBit
  gapD := nucleoDoBit
  gapD0 := ⊥
  diff := nucleoDoBit
  free_gap_finite := by
    rw [tracoDoBit_tau, dimOrTop_of_finite ℂ inferInstance]
    exact ENNReal.natCast_lt_top _
  gap_relative := le_sup_right
  diff_finite := by
    rw [tracoDoBit_tau, o_peso_do_nucleo]
    exact ENNReal.one_lt_top
  ker_le_gap := le_rfl
  ker_ne_bot := by
    intro h
    have h1 : ePuro ∈ nucleoDoBit := Submodule.mem_span_singleton_self ePuro
    rw [h, Submodule.mem_bot] at h1
    exact ePuro_ne_zero h1

theorem o_bit_habita_H1 : Nonempty (SusyRelativeData (Submodule ℂ (Bool → ℂ)) tracoDoBit) :=
  ⟨bitSusy⟩

/-! ## 3. O salto da distinção é o dS de H3 (EINSTEIN) -/

/-- A entropia do passo: entropia de Shannon (nats) das ocupações do estado de Gibbs do passo. -/
def entropiaDoPasso (w : ℝ) : ℝ := Real.binEntropy (ocupacaoDoZero w)

/-- A ocupação do zero é a média do bit: `p₀ = (1 + (p₀ − p₁))/2`. -/
theorem a_ocupacao_e_a_media_do_bit (w : ℝ) (hw : 1 + w ≠ 0) :
    ocupacaoDoZero w = (1 + polarizacao w) / 2 := by
  have h1 := as_ocupacoes_somam_um w hw
  unfold polarizacao
  linarith

/-- ★★ A POLARIZAÇÃO É O COMPRESSOR: no peso `e^{−2r}` (o corte de rapidez `r`) a polarização do
    passo é `tanh r`. -/
theorem a_polarizacao_e_o_compressor (r : ℝ) :
    polarizacao (Real.exp (-(2 * r))) = Real.tanh r := by
  have h := o_compressor_e_a_velocidade_do_corte (c := 1) one_ne_zero r
  unfold comprime corteDaRapidez AConstanteDaLuzEOCorte.velocidadeDoCorte at h
  rw [one_mul, one_mul] at h
  rw [polarizacao_fechada, h]
  ring

/-- ★★★ A ENTROPIA DOS POLOS: `ln 2` no polo constante (o Um inscrito), 0 no polo puro. -/
theorem a_entropia_dos_polos : entropiaDoPasso 1 = Real.log 2 ∧ entropiaDoPasso 0 = 0 := by
  constructor
  · unfold entropiaDoPasso ocupacaoDoZero
    rw [show (1 : ℝ) / (1 + 1) = 2⁻¹ by norm_num, Real.binEntropy_two_inv]
  · unfold entropiaDoPasso ocupacaoDoZero
    rw [show (1 : ℝ) / (1 + 0) = 1 by norm_num, Real.binEntropy_one]

/-- ★★ EM TODO PASSO FINITO A ENTROPIA É POSITIVA e não passa de `ln 2`. -/
theorem em_todo_passo_finito_a_entropia_e_positiva (w : ℝ) (hw : 0 < w) :
    0 < entropiaDoPasso w ∧ entropiaDoPasso w ≤ Real.log 2 := by
  have h1 : 0 < 1 + w := by linarith
  unfold entropiaDoPasso
  refine ⟨Real.binEntropy_pos ?_ ?_, Real.binEntropy_le_log_two⟩
  · unfold ocupacaoDoZero
    exact div_pos one_pos h1
  · unfold ocupacaoDoZero
    rw [div_lt_one h1]
    linarith

/-- ★★★ O ZERO DE ENTROPIA SÓ NO INFINITO: no passo zero a entropia é `ln 2`; em todo passo `k` é
    positiva; e tende a zero quando `k → ∞`. -/
theorem o_zero_de_entropia_so_no_infinito (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    entropiaDoPasso (pesoDoPasso betatgl 0) = Real.log 2 ∧
      (∀ k : ℕ, 0 < entropiaDoPasso (pesoDoPasso betatgl k)) ∧
      Tendsto (fun k => entropiaDoPasso (pesoDoPasso betatgl k)) atTop (𝓝 0) := by
  refine ⟨?_, fun k => ?_, ?_⟩
  · have h0 : pesoDoPasso betatgl 0 = 1 := by simp [pesoDoPasso]
    rw [h0]
    exact a_entropia_dos_polos.1
  · have hp : 0 < pesoDoPasso betatgl k := pow_pos (by linarith) k
    exact (em_todo_passo_finito_a_entropia_e_positiva _ hp).1
  · have hw : Tendsto (fun k => pesoDoPasso betatgl k) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
    have ho : Tendsto (fun k => ocupacaoDoZero (pesoDoPasso betatgl k)) atTop (𝓝 1) := by
      have h := (tendsto_const_nhds (x := (1 : ℝ))).div
        ((tendsto_const_nhds (x := (1 : ℝ))).add hw) (by norm_num : (1 : ℝ) + 0 ≠ 0)
      rw [show (1 : ℝ) / (1 + 0) = 1 by norm_num] at h
      exact h
    have hc := (Real.binEntropy_continuous.tendsto 1).comp ho
    rw [Real.binEntropy_one] at hc
    exact hc

/-- ★★★ H3 HABITADO PELO CÓDIGO BINÁRIO: `δS = ln 2` (o salto entre os polos), `δA = 4G·ln 2`,
    `δQ = (κ/2π)·ln 2`; `κ` e `G > 0` livres. -/
def horizonteDoBit (kappa G : ℝ) (hG : 0 < G) : HorizonEquilibriumData where
  kappa := kappa
  G := G
  G_pos := hG
  dA := 4 * G * Real.log 2
  dS := Real.log 2
  dQ := (kappa / (2 * Real.pi)) * Real.log 2
  area_entropy := by
    have h4 : (4 : ℝ) * G ≠ 0 := mul_ne_zero four_ne_zero hG.ne'
    first
      | exact (mul_div_cancel_left₀ (Real.log 2) h4).symm
      | (field_simp; ring)
      | field_simp
  clausius := rfl

theorem o_bit_habita_H3 (kappa G : ℝ) (hG : 0 < G) : Nonempty HorizonEquilibriumData :=
  ⟨horizonteDoBit kappa G hG⟩

/-! ## 4. O fator comum e a pêntada -/

/-- ★★★ O CÓDIGO BINÁRIO É O FATOR DE H1 E DE H3: o núcleo de H1 é o polo puro (onde o lock se
    anula) e pesa o traço de `Pz`, que é 1; o `δS` de H3 é a entropia do polo constante menos a do
    polo puro; e os dois polos são os do código binário do PR 17. -/
theorem o_codigo_binario_e_o_fator_de_H1_e_H3 (kappa G : ℝ) (hG : 0 < G) :
    bitSusy.ker = LinearMap.ker (Matrix.toLin' lock) ∧
      tracoDoBit.tau bitSusy.ker = 1 ∧ trace OAtratorSemEsconderijo.Pz = 1 ∧
      (horizonteDoBit kappa G hG).dS = entropiaDoPasso 1 - entropiaDoPasso 0 ∧
      estadoDoPasso 1 = OAtratorSemEsconderijo.umAbsoluto ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz := by
  refine ⟨o_nucleo_do_lock_e_o_polo_puro.symm, o_peso_do_nucleo,
    a_distincao_gera_a_identidade.2.2.2.2.2.2.1, ?_, o_polo_constante_e_o_um_inscrito,
    o_polo_puro.1⟩
  rw [a_entropia_dos_polos.1, a_entropia_dos_polos.2, sub_zero]
  rfl

/-- ★★★★ A PÊNTADA NASCE DO CÓDIGO BINÁRIO: com H1 = `bitSusy`, H2 = o frame dos boosts do kernel e
    H3 = `horizonteDoBit`, o teorema mestre dá a pêntada inteira; o canto pesa 1 e
    `δQ = κ·ln 2/(2π)`. -/
theorem a_pentada_nasce_do_codigo_binario (kappa G : ℝ) (hG : 0 < G) :
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDoBit kappa G hG).dQ = (horizonteDoBit kappa G hG).kappa *
        (horizonteDoBit kappa G hG).dA / (8 * Real.pi * (horizonteDoBit kappa G hG).G)) ∧
      tracoDoBit.tau bitSusy.ker = 1 ∧
      (horizonteDoBit kappa G hG).dQ = kappa * Real.log 2 / (2 * Real.pi) := by
  refine ⟨emergence_master_full_triad bitSusy modularFrame modularFrame_det_isUnit
    (horizonteDoBit kappa G hG), o_peso_do_nucleo, ?_⟩
  show kappa / (2 * Real.pi) * Real.log 2 = kappa * Real.log 2 / (2 * Real.pi)
  ring

/-! ## 5. O cone de luz do bit -/

/-- ★★ O DETERMINANTE DO PASSO é o produto das ocupações. -/
theorem o_determinante_do_passo (w : ℝ) :
    (estadoDoPasso w).det = ((ocupacaoDoZero w * ocupacaoDoUm w : ℝ) : ℂ) := by
  unfold estadoDoPasso
  rw [Matrix.det_diagonal, Fintype.prod_bool]
  first
    | (simp; ring)
    | simp
    | (push_cast; ring)

/-- ★★★ O INTERVALO É O DETERMINANTE: o intervalo da velocidade do corte, `−c² + (c·(p₀ − p₁))²`, é
    `−4c²·p₀p₁`. -/
theorem o_intervalo_e_o_determinante (c w : ℝ) (hw : 1 + w ≠ 0) :
    intervalo c (1, c * polarizacao w) = -4 * c ^ 2 * (ocupacaoDoZero w * ocupacaoDoUm w) := by
  have h1 := as_ocupacoes_somam_um w hw
  show -(c * 1) ^ 2 + (c * polarizacao w) ^ 2 = -4 * c ^ 2 * (ocupacaoDoZero w * ocupacaoDoUm w)
  unfold polarizacao
  linear_combination (c ^ 2 * (ocupacaoDoZero w + ocupacaoDoUm w + 1)) * h1

/-- ★★★ O POLO PURO ESTÁ NO CONE: determinante 0 e intervalo nulo (velocidade `c`); o polo
    constante tem determinante `¼`; todo passo finito tem determinante positivo e é tipo tempo. -/
theorem o_polo_puro_esta_no_cone (c : ℝ) (hc : c ≠ 0) :
    (estadoDoPasso 0).det = 0 ∧ intervalo c (1, c * polarizacao 0) = 0 ∧
      (estadoDoPasso 1).det = 1 / 4 ∧
      ∀ w : ℝ, 0 < w → 0 < ocupacaoDoZero w * ocupacaoDoUm w ∧
        intervalo c (1, c * polarizacao w) < 0 := by
  have hu0 : ocupacaoDoUm 0 = 0 := by unfold ocupacaoDoUm; norm_num
  refine ⟨?_, ?_, ?_, fun w hw => ?_⟩
  · rw [o_determinante_do_passo, hu0, mul_zero, Complex.ofReal_zero]
  · rw [o_intervalo_e_o_determinante c 0 (by norm_num), hu0, mul_zero, mul_zero]
  · rw [o_determinante_do_passo]
    unfold ocupacaoDoZero ocupacaoDoUm
    norm_num
  · have h1 : 0 < 1 + w := by linarith
    have hpos : 0 < ocupacaoDoZero w * ocupacaoDoUm w := by
      unfold ocupacaoDoZero ocupacaoDoUm
      exact mul_pos (div_pos one_pos h1) (div_pos hw h1)
    refine ⟨hpos, ?_⟩
    rw [o_intervalo_e_o_determinante c w h1.ne']
    have hc2 : 0 < c ^ 2 := lt_of_le_of_ne (sq_nonneg c) (Ne.symm (pow_ne_zero 2 hc))
    have h4 := mul_pos hc2 hpos
    linarith

/-! ## 6. Parede: o bit fixa a entropia, não a temperatura nem a unidade de área -/

/-- ★★★ O BIT FIXA A ENTROPIA E NÃO FIXA κ NEM G: em todo habitante `δS = ln 2`; `δQ` assume todo
    valor real quando `κ` varia; `δA` assume todo valor positivo quando `G` varia. -/
theorem o_bit_fixa_a_entropia_e_nao_fixa_kappa_nem_G :
    (∀ (kappa G : ℝ) (hG : 0 < G), (horizonteDoBit kappa G hG).dS = Real.log 2) ∧
      (∀ q : ℝ, ∃ kappa : ℝ, (horizonteDoBit kappa 1 one_pos).dQ = q) ∧
      (∀ a : ℝ, 0 < a → ∃ (G : ℝ) (hG : 0 < G), (horizonteDoBit 0 G hG).dA = a) := by
  have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hl' : Real.log 2 ≠ 0 := hl.ne'
  refine ⟨fun _ _ _ => rfl, fun q => ⟨2 * Real.pi * q / Real.log 2, ?_⟩,
    fun a ha => ⟨a / (4 * Real.log 2), div_pos ha (mul_pos four_pos hl), ?_⟩⟩
  · show 2 * Real.pi * q / Real.log 2 / (2 * Real.pi) * Real.log 2 = q
    first
      | (field_simp; ring)
      | field_simp
  · show 4 * (a / (4 * Real.log 2)) * Real.log 2 = a
    first
      | (field_simp; ring)
      | field_simp

/-! ## 7. Num termo -/

/-- ★★★★ O CÓDIGO BINÁRIO GERA A PÊNTADA: (i) a distinção entre o polo puro e o seu complemento
    soma a identidade, e o Um inscrito é a média dos dois, de traço 1; (ii) a paridade fixa só o
    Um inscrito; (iii) o núcleo de H1 é o polo puro, onde a derivada no zero se anula, de peso 1;
    (iv) o `δS` de H3 é o salto de entropia entre os polos, `ln 2`, e a entropia só zera no
    infinito; (v) a pêntada dispara com `τ(ker) = 1` e `δQ = κ·ln 2/(2π)`. -/
theorem o_codigo_binario_gera_a_pentada (betatgl kappa G : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) (hG : 0 < G) :
    (OAtratorSemEsconderijo.Pz + lock = 1 ∧
      OAtratorSemEsconderijo.umAbsoluto =
        (1 / 2 : ℂ) • OAtratorSemEsconderijo.Pz + (1 / 2 : ℂ) • lock ∧
      trace OAtratorSemEsconderijo.umAbsoluto = 1) ∧
    (∀ x : ℝ, troca * estadoDeLeitura x * troca = estadoDeLeitura x ↔ x = 1 / 2) ∧
    (∀ v : Bool → ℂ, v ∈ bitSusy.ker ↔
      OTauEstrelaEAEscalaDaCunha.gerador
        ((Matrix.toLin' OAtratorSemEsconderijo.Pz).restrictScalars ℝ) betatgl v = 0) ∧
    tracoDoBit.tau bitSusy.ker = 1 ∧
    ((horizonteDoBit kappa G hG).dS = entropiaDoPasso 1 - entropiaDoPasso 0 ∧
      (∀ k : ℕ, 0 < entropiaDoPasso (pesoDoPasso betatgl k)) ∧
      Tendsto (fun k => entropiaDoPasso (pesoDoPasso betatgl k)) atTop (𝓝 0)) ∧
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDoBit kappa G hG).dQ = (horizonteDoBit kappa G hG).kappa *
        (horizonteDoBit kappa G hG).dA / (8 * Real.pi * (horizonteDoBit kappa G hG).G)) ∧
    (horizonteDoBit kappa G hG).dQ = kappa * Real.log 2 / (2 * Real.pi) := by
  obtain ⟨hsoma, -, -, -, hmedia, htr, -, -⟩ := a_distincao_gera_a_identidade
  obtain ⟨-, -, -, hdS, -, -⟩ := o_codigo_binario_e_o_fator_de_H1_e_H3 kappa G hG
  obtain ⟨-, hpos, hlim⟩ := o_zero_de_entropia_so_no_infinito betatgl hb0 hb1
  obtain ⟨hpent, hnome, hdQ⟩ := a_pentada_nasce_do_codigo_binario kappa G hG
  exact ⟨⟨hsoma, hmedia, htr⟩, a_paridade_fixa_o_um_inscrito,
    o_nucleo_e_onde_a_derivada_se_anula hb0.ne', hnome, ⟨hdS, hpos, hlim⟩, hpent, hdQ⟩

end

end TGLExt.OCodigoBinarioEAPentada
