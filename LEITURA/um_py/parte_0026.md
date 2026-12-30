<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 26 de 542 · reading edition, part 26 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 30.492 a 31.778 do um.py; bytes [1868997, 1939890) da fonte (o original exato desta faixa: `curl -L -r 1868997-1939889 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0025.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0027.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0026.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 30492  def geometricContrast (t : ℝ) (n : ℕ) : ℝ :=
 30493    logContrast (geometricArgument t n)
 30494  
 30495  theorem contrast_nonnegative {x : ℝ} (hx : 0 ≤ x) (hb : x ≤ 1/12) :
 30496      0 ≤ logContrast x := by
 30497    have h0 := (log_zero_ratio_bounds x hx hb).2
 30498    have h1 := (log_one_ratio_bounds x hx).1
 30499    dsimp [logContrast]
 30500    linarith
 30501  
 30502  theorem contrast_upper {x : ℝ} (hx : 0 ≤ x) (hb : x ≤ 1/12) :
 30503      logContrast x ≤ 6*x := by
 30504    have h := log_ratio_abs_bound x hx hb
 30505    have h0 := (log_zero_ratio_bounds x hx hb).2
 30506    have h1 := (log_one_ratio_bounds x hx).1
 30507    rw [abs_of_nonpos h0, abs_of_nonneg h1] at h
 30508    dsimp [logContrast]
 30509    linarith
 30510  
 30511  theorem contrast_log_ratio {x : ℝ} (hx : 0 ≤ x) (hb : x ≤ 1/12) :
 30512      logContrast x = Real.log ((1+(3/2)*x)/(1-3*x)) := by
 30513    have h0 : 0 < 1-3*x := by linarith
 30514    have h1 : 0 < 1+(3/2)*x := by positivity
 30515    rw [Real.log_div (ne_of_gt h1) (ne_of_gt h0)]
 30516    rfl
 30517  
 30518  theorem contrast_strict_dyadic {x : ℝ} (hx : 0 < x) (hb : x ≤ 1/12) :
 30519      2*logContrast (x/2) < logContrast x := by
 30520    have h0 : 0 < 1-3*x := by linarith
 30521    have hh : 0 < 1-3*(x/2) := by linarith
 30522    have hp : 0 < 1+(3/2)*(x/2) := by positivity
 30523    have hbhalf : x/2 ≤ (1:ℝ)/12 := by linarith
 30524    have hratio :
 30525        ((1+(3/2)*(x/2))/(1-3*(x/2)))^2 <
 30526          (1+(3/2)*x)/(1-3*x) := by
 30527      rw [div_pow]
 30528      apply (div_lt_div_iff₀ (sq_pos_of_pos hh) h0).mpr
 30529      apply sub_pos.mp
 30530      have he :
 30531          (1+(3/2)*x)*(1-3*(x/2))^2 -
 30532            (1+(3/2)*(x/2))^2*(1-3*x) = (27/16)*x^2*(1+3*x) := by ring
 30533      rw [he]
 30534      positivity
 30535    have hl := Real.log_lt_log (sq_pos_of_pos (div_pos hp hh)) hratio
 30536    rw [Real.log_pow] at hl
 30537    rw [contrast_log_ratio (by positivity : 0 ≤ x/2) hbhalf,
 30538      contrast_log_ratio hx.le hb]
 30539    simpa using hl
 30540  
 30541  theorem contrast_dyadic {x : ℝ} (hx : 0 ≤ x) (hb : x ≤ 1/12) :
 30542      2*logContrast (x/2) ≤ logContrast x := by
 30543    by_cases hz : x=0
 30544    · subst x
 30545      norm_num [logContrast,logOneRatio,logZeroRatio]
 30546    · exact (contrast_strict_dyadic (lt_of_le_of_ne hx (Ne.symm hz)) hb).le
 30547  
 30548  theorem geometric_argument_bounds (t : ℝ) (n : ℕ) :
 30549      0 ≤ geometricArgument t n ∧ geometricArgument t n ≤ 1/12 :=
 30550    likelihood_argument_bounds geometricAmplitude t n
 30551  
 30552  theorem geometric_argument_positive {t : ℝ} (ht : t≠0) (n : ℕ) :
 30553      0 < geometricArgument t n :=
 30554    mul_pos (geometric_amplitude_positive n) (regular_parameter_positive t ht)
 30555  
 30556  theorem geometric_argument_succ (t : ℝ) (n : ℕ) :
 30557      geometricArgument t (n+1) = geometricArgument t n/2 := by
 30558    change (1/24)*(1/2 : ℝ)^(n+1)*regularParameter t =
 30559      ((1/24)*(1/2 : ℝ)^n*regularParameter t)/2
 30560    rw [pow_succ]
 30561    ring
 30562  
 30563  theorem geometric_contrast_nonnegative (t : ℝ) (n : ℕ) :
 30564      0 ≤ geometricContrast t n :=
 30565    contrast_nonnegative (geometric_argument_bounds t n).1 (geometric_argument_bounds t n).2
 30566  
 30567  theorem geometric_contrast_summable (t : ℝ) : Summable (geometricContrast t) := by
 30568    apply Summable.of_nonneg_of_le (geometric_contrast_nonnegative t)
 30569      (fun n => ?_) (geometricAmplitude.summable.mul_left (6*regularParameter t))
 30570    have h := contrast_upper (geometric_argument_bounds t n).1 (geometric_argument_bounds t n).2
 30571    simpa only [geometricContrast,geometricArgument,mul_comm,mul_left_comm,mul_assoc] using h
 30572  
 30573  theorem geometric_contrast_succ_le (t : ℝ) (n : ℕ) :
 30574      geometricContrast t (n+1) ≤ geometricContrast t n/2 := by
 30575    have h := contrast_dyadic (geometric_argument_bounds t n).1 (geometric_argument_bounds t n).2
 30576    change logContrast (geometricArgument t (n+1)) ≤ _
 30577    rw [geometric_argument_succ]
 30578    change logContrast (geometricArgument t n/2) ≤ logContrast (geometricArgument t n)/2
 30579    linarith
 30580  
 30581  theorem geometric_contrast_strict_succ {t : ℝ} (ht : t≠0) (n : ℕ) :
 30582      2*geometricContrast t (n+1) < geometricContrast t n := by
 30583    have h := contrast_strict_dyadic (geometric_argument_positive ht n)
 30584      (geometric_argument_bounds t n).2
 30585    simpa only [geometricContrast,geometric_argument_succ] using h
 30586  
 30587  theorem geometric_contrast_shift_bound (t : ℝ) (n k : ℕ) :
 30588      geometricContrast t (n+1+k) ≤ geometricContrast t (n+1)*(1/2 : ℝ)^k := by
 30589    induction k with
 30590    | zero => simp
 30591    | succ k ih =>
 30592      have hh := geometric_contrast_succ_le t (n+1+k)
 30593      have hle := div_le_div_of_nonneg_right ih (by norm_num : (0:ℝ)≤2)
 30594      rw [pow_succ]
 30595      have he : n+1+(k+1)=(n+1+k)+1 := by omega
 30596      rw [he]
 30597      nlinarith
 30598  
 30599  theorem geometric_contrast_tail_summable (t : ℝ) (n : ℕ) :
 30600      Summable (fun k => geometricContrast t (n+1+k)) :=
 30601    (geometric_contrast_summable t).comp_injective (fun _ _ h => Nat.add_left_cancel h)
 30602  
 30603  theorem geometric_contrast_tail_le (t : ℝ) (n : ℕ) :
 30604      (∑' k, geometricContrast t (n+1+k)) ≤ 2*geometricContrast t (n+1) := by
 30605    calc
 30606      (∑' k, geometricContrast t (n+1+k)) ≤
 30607          ∑' k, geometricContrast t (n+1)*(1/2 : ℝ)^k :=
 30608        Summable.tsum_le_tsum (geometric_contrast_shift_bound t n)
 30609          (geometric_contrast_tail_summable t n)
 30610          ((summable_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/2) (by norm_num)).mul_left _)
 30611      _ = 2*geometricContrast t (n+1) := by
 30612        rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/2) (by norm_num)]
 30613        ring
 30614  
 30615  theorem geometric_contrast_dominates_entire_tail {t : ℝ} (ht : t≠0) (n : ℕ) :
 30616      (∑' k, geometricContrast t (n+1+k)) < geometricContrast t n :=
 30617    lt_of_le_of_lt (geometric_contrast_tail_le t n) (geometric_contrast_strict_succ ht n)
 30618  
 30619  theorem existing_global_generator_bound (t : ℝ) :
 30620      ‖likelihoodGenerator geometricAmplitude t‖ ≤ regularParameter t/2 := by
 30621    have h := likelihood_generator_bound geometricAmplitude t
 30622    rw [geometric_amplitude_mass] at h
 30623    convert h using 1
 30624    ring
 30625  
 30626  theorem existing_global_density_normalized (t : ℝ) :
 30627      omegaState thirdThermalReference (likelihoodDensity geometricAmplitude t)=1 :=
 30628    likelihood_density_normalized geometricAmplitude t
 30629  
 30630  theorem existing_global_cocycle_limit (t s : ℝ) :
 30631      Tendsto (likelihoodPrefixCocycle geometricAmplitude t s) atTop
 30632        (𝓝 (likelihoodCocycle geometricAmplitude t s)) :=
 30633    likelihood_prefix_cocycle_limit geometricAmplitude t s
 30634  
 30635  #print axioms logContrast
 30636  #print axioms geometricArgument
 30637  #print axioms geometricContrast
 30638  #print axioms contrast_nonnegative
 30639  #print axioms contrast_upper
 30640  #print axioms contrast_log_ratio
 30641  #print axioms contrast_strict_dyadic
 30642  #print axioms contrast_dyadic
 30643  #print axioms geometric_argument_bounds
 30644  #print axioms geometric_argument_positive
 30645  #print axioms geometric_argument_succ
 30646  #print axioms geometric_contrast_nonnegative
 30647  #print axioms geometric_contrast_summable
 30648  #print axioms geometric_contrast_succ_le
 30649  #print axioms geometric_contrast_strict_succ
 30650  #print axioms geometric_contrast_shift_bound
 30651  #print axioms geometric_contrast_tail_summable
 30652  #print axioms geometric_contrast_tail_le
 30653  #print axioms geometric_contrast_dominates_entire_tail
 30654  #print axioms existing_global_generator_bound
 30655  #print axioms existing_global_density_normalized
 30656  #print axioms existing_global_cocycle_limit
 30657  
 30658  end
 30659  end ChatgptAudit.CocycleRealization
 30660  ''',
 30661      "TGLExt/InfiniteCocycleDecoding.lean":
 30662  r'''-- ---------------------------------------------------------------------
 30663  -- PEDRA DA BANCADA CHATGPT — ENTREGA_055 ESPONTANEA (08/09/2026), transposta em 08/09/2026
 30664  -- Lote 055..056 (6 modulos; origem: ordem direta do operador a bancada para demonstrar no modelo completo).
 30665  --   055 — SELETOR RELATIVO NA TORRE INFINITA: com a preparacao ja existente geometricAmplitude (b_n = 2^-n/24)
 30666  --     e os pesos da torre, a leitura de verossimilhanca do cociclo SEPARA todas as configuracoes infinitas
 30667  --     quando t != 0 (contraste a(x) = log(1+3x/2) - log(1-3x) com 2a(x/2) < a(x): cada a_n domina toda a cauda;
 30668  --     codigo binario injetivo); a leitura coincide com os logaritmos dos pesos efetivos e com o gerador de
 30669  --     verossimilhanca do kernel (existing_global_generator_bound / density_normalized / cocycle_limit);
 30670  --     a densidade existente e o estado preparado. [DERIVED, analitico, NAO Lean]: A = C*(P_n), D = W*(P_n)
 30671  --     recuperados pelo cociclo; [DERIVED + KNOWN]: esperanca D no fator inteiro (Takesaki). D e comutativa,
 30672  --     M e o ambiente: W*(u) = D nao e W*(u) = M. Vale para geometricAmplitude e t != 0, nao para todo perfil.
 30673  --   056 — METRICAS DA TORRE E LIMITES DA RECONSTRUCAO: d_t(x,y) = |g_t(x) - g_t(y)| e metrica (t != 0) e a
 30674  --     escala e livre; Fisher radial F(r) = sum b_n^2/[q_n(1-q_n)] com 1/96 <= F <= 4/357 e F(0) = 1/96 (soma e
 30675  --     cotas Lean; identificacao probabilistica global analitica); entropia relativa/t^4 -> F(0)/2 = 1/192;
 30676  --     NEGATIVOS: a familia de um parametro tem Gram 2x2 de determinante ZERO (nao gera area por renomear
 30677  --     coordenadas); o gerador relativo como Dirac tem distancia de comutadores INFINITA entre configuracoes
 30678  --     distintas (comutador zero com as coordenadas); o gauge relativo exp(isP_n) preserva ambos os estados e o
 30679  --     cociclo (liberdade residual), e seu gerador NAO e central ([P_0, E_01] = E_01 != 0).
 30680  --   Estatuto: [REAL] o compilado; [DERIVED] reconstrucao da algebra diagonal, interpretacao global de Fisher,
 30681  --   4||xi_r||^2 = F(r), arcsin, distancia de Connes; [OPEN] geometria fisica 3+1, area-entropia geometrica,
 30682  --   calor fisico, acao gravitacional, Einstein-Cartan sem hipoteses. Nenhum nome ligado a H3/area/gate.
 30683  -- Auditoria da gerencia (sessao d554e796, 08/09/2026): hashes 10/10 + 13/13; 2/2 auditores da bancada exit 0;
 30684  --   sem revisao cientifica independente na bancada (declarado) — a gerencia leu os enunciados;
 30685  --   recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao; fontes lidas das SUBPASTAS da entrega.
 30686  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 30687  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 30688  -- ---------------------------------------------------------------------
 30689  import TGLExt.GeometricLikelihoodSeparation
 30690  set_option autoImplicit false
 30691  set_option maxHeartbeats 2400000
 30692  namespace ChatgptAudit.CocycleRealization
 30693  open Filter Topology Set TGLExt ChatgptAudit.Response028 ChatgptAudit.Cocycle030
 30694  noncomputable section
 30695  
 30696  def digitTerm (a : ℕ → ℝ) (u : ℕ → Bool) (n : ℕ) : ℝ :=
 30697    if u n then a n else 0
 30698  
 30699  def binaryCode (a : ℕ → ℝ) (u : ℕ → Bool) : ℝ :=
 30700    ∑' n, digitTerm a u n
 30701  
 30702  theorem digit_term_bounds {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30703      (u : ℕ → Bool) (n : ℕ) :
 30704      0 ≤ digitTerm a u n ∧ digitTerm a u n ≤ a n := by
 30705    cases h : u n <;> simp [digitTerm,h,ha n]
 30706  
 30707  theorem digit_summable {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30708      (hs : Summable a) (u : ℕ → Bool) :
 30709      Summable (digitTerm a u) :=
 30710    Summable.of_nonneg_of_le (fun n => (digit_term_bounds ha u n).1)
 30711      (fun n => (digit_term_bounds ha u n).2) hs
 30712  
 30713  theorem digit_tail_summable {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30714      (hs : Summable a) (u : ℕ → Bool) (n : ℕ) :
 30715      Summable (fun k => digitTerm a u (n+1+k)) :=
 30716    (digit_summable ha hs u).comp_injective (fun _ _ h => Nat.add_left_cancel h)
 30717  
 30718  theorem code_prefix_tail {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30719      (hs : Summable a) (u : ℕ → Bool) (n : ℕ) :
 30720      binaryCode a u = (∑ k ∈ Finset.range n, digitTerm a u k) +
 30721        digitTerm a u n + ∑' k, digitTerm a u (n+1+k) := by
 30722    have h := (digit_summable ha hs u).sum_add_tsum_nat_add (n+1)
 30723    rw [Finset.sum_range_succ] at h
 30724    simpa only [binaryCode,Nat.add_comm] using h.symm
 30725  
 30726  theorem digit_tail_bounds {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30727      (hs : Summable a) (u : ℕ → Bool) (n : ℕ) :
 30728      0 ≤ (∑' k, digitTerm a u (n+1+k)) ∧
 30729      (∑' k, digitTerm a u (n+1+k)) ≤ ∑' k, a (n+1+k) := by
 30730    constructor
 30731    · exact tsum_nonneg (fun k => (digit_term_bounds ha u (n+1+k)).1)
 30732    · exact Summable.tsum_le_tsum (fun k => (digit_term_bounds ha u (n+1+k)).2)
 30733        (digit_tail_summable ha hs u n)
 30734        (hs.comp_injective (fun _ _ h => Nat.add_left_cancel h))
 30735  
 30736  theorem first_difference_strict {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30737      (hs : Summable a) (hd : ∀ n, (∑' k, a (n+1+k)) < a n)
 30738      (u v : ℕ → Bool) (n : ℕ)
 30739      (hp : ∀ k, k<n → u k=v k) (hu : u n=false) (hv : v n=true) :
 30740      binaryCode a u < binaryCode a v := by
 30741    have he : (∑ k ∈ Finset.range n, digitTerm a u k) =
 30742        ∑ k ∈ Finset.range n, digitTerm a v k := by
 30743      apply Finset.sum_congr rfl
 30744      intro k hk
 30745      simp only [digitTerm,hp k (Finset.mem_range.mp hk)]
 30746    rw [code_prefix_tail ha hs u n,code_prefix_tail ha hs v n,he]
 30747    have htu := (digit_tail_bounds ha hs u n).2
 30748    have htv := (digit_tail_bounds ha hs v n).1
 30749    have hdn := hd n
 30750    have du : digitTerm a u n=0 := by simp [digitTerm,hu]
 30751    have dv : digitTerm a v n=a n := by simp [digitTerm,hv]
 30752    rw [du,dv,add_zero]
 30753    linarith
 30754  
 30755  theorem binary_code_injective {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 30756      (hs : Summable a) (hd : ∀ n, (∑' k, a (n+1+k)) < a n) :
 30757      Function.Injective (binaryCode a) := by
 30758    intro u v huv
 30759    by_contra hne
 30760    have hex : ∃ n, u n≠v n := by
 30761      by_contra hn
 30762      apply hne
 30763      funext n
 30764      by_contra hnv
 30765      exact hn ⟨n,hnv⟩
 30766    let n := Nat.find hex
 30767    have hn : u n≠v n := Nat.find_spec hex
 30768    have hp : ∀ k, k<n → u k=v k := by
 30769      intro k hk
 30770      exact of_not_not (Nat.find_min hex hk)
 30771    cases hu : u n <;> cases hv : v n
 30772    · exact hn (hu.trans hv.symm)
 30773    · exact (ne_of_lt (first_difference_strict ha hs hd u v n hp hu hv)) huv
 30774    · exact (ne_of_lt (first_difference_strict ha hs hd v u n
 30775        (fun k hk => (hp k hk).symm) hv hu)) huv.symm
 30776    · exact hn (hu.trans hv.symm)
 30777  
 30778  theorem geometric_code_injective {t : ℝ} (ht : t≠0) :
 30779      Function.Injective (binaryCode (geometricContrast t)) :=
 30780    binary_code_injective (geometric_contrast_nonnegative t)
 30781      (geometric_contrast_summable t) (geometric_contrast_dominates_entire_tail ht)
 30782  
 30783  def geometricLogReading (t : ℝ) (u : ℕ → Bool) : ℝ :=
 30784    (∑' n, logOneRatio (geometricArgument t n)) -
 30785      binaryCode (geometricContrast t) u
 30786  
 30787  def geometricSiteReading (t : ℝ) (u : ℕ → Bool) (n : ℕ) : ℝ :=
 30788    if u n then logZeroRatio (geometricArgument t n)
 30789      else logOneRatio (geometricArgument t n)
 30790  
 30791  theorem geometric_log_one_summable (t : ℝ) :
 30792      Summable (fun n => logOneRatio (geometricArgument t n)) := by
 30793    apply Summable.of_nonneg_of_le
 30794      (fun n => (log_one_ratio_bounds _ (geometric_argument_bounds t n).1).1)
 30795      (fun n => ?_) (geometricAmplitude.summable.mul_left (2*regularParameter t))
 30796    have h := (log_one_ratio_bounds _ (geometric_argument_bounds t n).1).2
 30797    simpa only [geometricArgument,mul_comm,mul_left_comm,mul_assoc] using h
 30798  
 30799  theorem geometric_site_reading_eq (t : ℝ) (u : ℕ → Bool) (n : ℕ) :
 30800      geometricSiteReading t u n =
 30801        logOneRatio (geometricArgument t n) - digitTerm (geometricContrast t) u n := by
 30802    cases h : u n <;> simp [geometricSiteReading,digitTerm,h,geometricContrast,logContrast]
 30803  
 30804  theorem geometric_site_reading_summable (t : ℝ) (u : ℕ → Bool) :
 30805      Summable (geometricSiteReading t u) := by
 30806    have h := (geometric_log_one_summable t).sub
 30807      (digit_summable (geometric_contrast_nonnegative t) (geometric_contrast_summable t) u)
 30808    simpa only [← geometric_site_reading_eq] using h
 30809  
 30810  theorem geometric_log_reading_eq_actual_series (t : ℝ) (u : ℕ → Bool) :
 30811      geometricLogReading t u = ∑' n, geometricSiteReading t u n := by
 30812    rw [geometricLogReading,binaryCode,← Summable.tsum_sub
 30813      (geometric_log_one_summable t)
 30814      (digit_summable (geometric_contrast_nonnegative t) (geometric_contrast_summable t) u)]
 30815    exact tsum_congr (fun n => (geometric_site_reading_eq t u n).symm)
 30816  
 30817  theorem geometric_log_reading_injective {t : ℝ} (ht : t≠0) :
 30818      Function.Injective (geometricLogReading t) := by
 30819    intro u v h
 30820    apply geometric_code_injective ht
 30821    dsimp [geometricLogReading] at h
 30822    linarith
 30823  
 30824  #print axioms digitTerm
 30825  #print axioms binaryCode
 30826  #print axioms digit_term_bounds
 30827  #print axioms digit_summable
 30828  #print axioms digit_tail_summable
 30829  #print axioms code_prefix_tail
 30830  #print axioms digit_tail_bounds
 30831  #print axioms first_difference_strict
 30832  #print axioms binary_code_injective
 30833  #print axioms geometric_code_injective
 30834  #print axioms geometricLogReading
 30835  #print axioms geometricSiteReading
 30836  #print axioms geometric_log_one_summable
 30837  #print axioms geometric_site_reading_eq
 30838  #print axioms geometric_site_reading_summable
 30839  #print axioms geometric_log_reading_eq_actual_series
 30840  #print axioms geometric_log_reading_injective
 30841  
 30842  end
 30843  end ChatgptAudit.CocycleRealization
 30844  ''',
 30845      "TGLExt/ExistingTowerRealization.lean":
 30846  r'''-- ---------------------------------------------------------------------
 30847  -- PEDRA DA BANCADA CHATGPT — ENTREGA_055 ESPONTANEA (08/09/2026), transposta em 08/09/2026
 30848  -- Lote 055..056 (6 modulos; origem: ordem direta do operador a bancada para demonstrar no modelo completo).
 30849  --   055 — SELETOR RELATIVO NA TORRE INFINITA: com a preparacao ja existente geometricAmplitude (b_n = 2^-n/24)
 30850  --     e os pesos da torre, a leitura de verossimilhanca do cociclo SEPARA todas as configuracoes infinitas
 30851  --     quando t != 0 (contraste a(x) = log(1+3x/2) - log(1-3x) com 2a(x/2) < a(x): cada a_n domina toda a cauda;
 30852  --     codigo binario injetivo); a leitura coincide com os logaritmos dos pesos efetivos e com o gerador de
 30853  --     verossimilhanca do kernel (existing_global_generator_bound / density_normalized / cocycle_limit);
 30854  --     a densidade existente e o estado preparado. [DERIVED, analitico, NAO Lean]: A = C*(P_n), D = W*(P_n)
 30855  --     recuperados pelo cociclo; [DERIVED + KNOWN]: esperanca D no fator inteiro (Takesaki). D e comutativa,
 30856  --     M e o ambiente: W*(u) = D nao e W*(u) = M. Vale para geometricAmplitude e t != 0, nao para todo perfil.
 30857  --   056 — METRICAS DA TORRE E LIMITES DA RECONSTRUCAO: d_t(x,y) = |g_t(x) - g_t(y)| e metrica (t != 0) e a
 30858  --     escala e livre; Fisher radial F(r) = sum b_n^2/[q_n(1-q_n)] com 1/96 <= F <= 4/357 e F(0) = 1/96 (soma e
 30859  --     cotas Lean; identificacao probabilistica global analitica); entropia relativa/t^4 -> F(0)/2 = 1/192;
 30860  --     NEGATIVOS: a familia de um parametro tem Gram 2x2 de determinante ZERO (nao gera area por renomear
 30861  --     coordenadas); o gerador relativo como Dirac tem distancia de comutadores INFINITA entre configuracoes
 30862  --     distintas (comutador zero com as coordenadas); o gauge relativo exp(isP_n) preserva ambos os estados e o
 30863  --     cociclo (liberdade residual), e seu gerador NAO e central ([P_0, E_01] = E_01 != 0).
 30864  --   Estatuto: [REAL] o compilado; [DERIVED] reconstrucao da algebra diagonal, interpretacao global de Fisher,
 30865  --   4||xi_r||^2 = F(r), arcsin, distancia de Connes; [OPEN] geometria fisica 3+1, area-entropia geometrica,
 30866  --   calor fisico, acao gravitacional, Einstein-Cartan sem hipoteses. Nenhum nome ligado a H3/area/gate.
 30867  -- Auditoria da gerencia (sessao d554e796, 08/09/2026): hashes 10/10 + 13/13; 2/2 auditores da bancada exit 0;
 30868  --   sem revisao cientifica independente na bancada (declarado) — a gerencia leu os enunciados;
 30869  --   recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao; fontes lidas das SUBPASTAS da entrega.
 30870  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 30871  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 30872  -- ---------------------------------------------------------------------
 30873  import TGLExt.InfiniteCocycleDecoding
 30874  import TGLExt.DensityStateUniqueness
 30875  import TGLExt.ExpectationPositive
 30876  set_option autoImplicit false
 30877  set_option maxHeartbeats 2400000
 30878  namespace ChatgptAudit.CocycleRealization
 30879  open Filter Topology Set TGLExt ChatgptAudit.Response028 ChatgptAudit.Cocycle030
 30880    ChatgptAudit.Density033 ChatgptAudit.Thermal025
 30881  noncomputable section
 30882  
 30883  def binarySite (b : Bool) : Fin 2 := if b then 0 else 1
 30884  
 30885  def towerConfiguration (u : ℕ → Bool) : (N : ℕ) → chainIdx N
 30886    | 0 => binarySite (u 0)
 30887    | N+1 => (towerConfiguration u N,binarySite (u (N+1)))
 30888  
 30889  theorem actual_site_log_reading (t : ℝ) (u : ℕ → Bool) (n : ℕ) :
 30890      Real.log (siteW ((amplitudeProfile geometricAmplitude t).w n) (binarySite (u n))) -
 30891        Real.log (siteW (thirdThermalReference.w n) (binarySite (u n))) =
 30892          geometricSiteReading t u n := by
 30893    have h := third_log_coefficients (geometricArgument t n)
 30894      (geometric_argument_bounds t n).1 (geometric_argument_bounds t n).2
 30895    cases hu : u n
 30896    · simpa [binarySite,siteW,geometricSiteReading,hu,amplitudeProfile,
 30897        thirdThermalReference,geometricArgument] using h.2
 30898    · simpa [binarySite,siteW,geometricSiteReading,hu,amplitudeProfile,
 30899        thirdThermalReference,geometricArgument] using h.1
 30900  
 30901  theorem actual_prefix_log_reading (t : ℝ) (u : ℕ → Bool) (N : ℕ) :
 30902      Real.log (towerW (amplitudeProfile geometricAmplitude t) N (towerConfiguration u N)) -
 30903        Real.log (towerW thirdThermalReference N (towerConfiguration u N)) =
 30904          ∑ n ∈ Finset.range (N+1), geometricSiteReading t u n := by
 30905    induction N with
 30906    | zero =>
 30907      simpa only [towerW,towerConfiguration,Nat.zero_add,Finset.sum_range_one] using actual_site_log_reading t u 0
 30908    | succ N ih =>
 30909      change Real.log (towerW (amplitudeProfile geometricAmplitude t) N (towerConfiguration u N) *
 30910          siteW ((amplitudeProfile geometricAmplitude t).w (N+1)) (binarySite (u (N+1)))) -
 30911        Real.log (towerW thirdThermalReference N (towerConfiguration u N) *
 30912          siteW (thirdThermalReference.w (N+1)) (binarySite (u (N+1)))) = _
 30913      rw [Real.log_mul (ne_of_gt (towerW_pos _ _ _))
 30914        (ne_of_gt (siteW_pos ((amplitudeProfile geometricAmplitude t).pos _)
 30915          ((amplitudeProfile geometricAmplitude t).lt_one _) _))]
 30916      rw [Real.log_mul (ne_of_gt (towerW_pos _ _ _))
 30917        (ne_of_gt (siteW_pos (thirdThermalReference.pos _) (thirdThermalReference.lt_one _) _))]
 30918      rw [Finset.sum_range_succ]
 30919      have hs := actual_site_log_reading t u (N+1)
 30920      linarith
 30921  
 30922  theorem actual_prefix_matrix_diagonal (t : ℝ) (u : ℕ → Bool) (N : ℕ) :
 30923      matrixLogRatio (towerW thirdThermalReference N)
 30924        (towerW (amplitudeProfile geometricAmplitude t) N)
 30925        (towerConfiguration u N) (towerConfiguration u N) =
 30926        ((∑ n ∈ Finset.range (N+1), geometricSiteReading t u n : ℝ) : ℂ) := by
 30927    simp only [matrixLogRatio,Matrix.diagonal_apply_eq,actual_prefix_log_reading]
 30928  
 30929  theorem actual_prefix_scalar_limit (t : ℝ) (u : ℕ → Bool) :
 30930      Tendsto (fun N => Real.log (towerW (amplitudeProfile geometricAmplitude t) N
 30931          (towerConfiguration u N)) -
 30932        Real.log (towerW thirdThermalReference N (towerConfiguration u N))) atTop
 30933        (𝓝 (geometricLogReading t u)) := by
 30934    simp only [actual_prefix_log_reading,geometric_log_reading_eq_actual_series]
 30935    exact (geometric_site_reading_summable t u).hasSum.tendsto_sum_nat.comp
 30936      (tendsto_add_atTop_nat 1)
 30937  
 30938  theorem existing_operator_is_same_prefix (t : ℝ) (N : ℕ) :
 30939      likelihoodPrefix geometricAmplitude t N = towerPi thirdThermalReference
 30940        (matrixLogRatio (towerW thirdThermalReference N)
 30941          (towerW (amplitudeProfile geometricAmplitude t) N)) :=
 30942    likelihood_prefix_local geometricAmplitude t N
 30943  
 30944  theorem existing_operator_norm_limit (t : ℝ) :
 30945      Tendsto (likelihoodPrefix geometricAmplitude t) atTop
 30946        (𝓝 (likelihoodGenerator geometricAmplitude t)) :=
 30947    likelihood_prefix_tendsto geometricAmplitude t
 30948  
 30949  theorem existing_density_is_prepared_state (t : ℝ)
 30950      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 30951      (hA : A ∈ theFactorObject thirdThermalReference) :
 30952      amplitudeState geometricAmplitude t A =
 30953        omegaState thirdThermalReference (likelihoodDensity geometricAmplitude t*A) :=
 30954    likelihood_density_state_left geometricAmplitude t A hA
 30955  
 30956  theorem existing_site_projections_commute (n m : ℕ) :
 30957      Commute (siteZeroProjection thirdThermalReference n)
 30958        (siteZeroProjection thirdThermalReference m) :=
 30959    site_zero_commute thirdThermalReference n m
 30960  
 30961  theorem existing_finite_representation_faithful (N : ℕ) :
 30962      Function.Injective (fun a : Matrix (chainIdx N) (chainIdx N) ℂ =>
 30963        towerPi thirdThermalReference a) :=
 30964    towerPi_injective thirdThermalReference N
 30965  
 30966  #print axioms binarySite
 30967  #print axioms towerConfiguration
 30968  #print axioms actual_site_log_reading
 30969  #print axioms actual_prefix_log_reading
 30970  #print axioms actual_prefix_matrix_diagonal
 30971  #print axioms actual_prefix_scalar_limit
 30972  #print axioms existing_operator_is_same_prefix
 30973  #print axioms existing_operator_norm_limit
 30974  #print axioms existing_density_is_prepared_state
 30975  #print axioms existing_site_projections_commute
 30976  #print axioms existing_finite_representation_faithful
 30977  
 30978  end
 30979  end ChatgptAudit.CocycleRealization
 30980  ''',
 30981      "TGLExt/SpectralMetricGeometry.lean":
 30982  r'''-- ---------------------------------------------------------------------
 30983  -- PEDRA DA BANCADA CHATGPT — ENTREGA_056 ESPONTANEA (08/09/2026), transposta em 08/09/2026
 30984  -- Lote 055..056 (6 modulos; origem: ordem direta do operador a bancada para demonstrar no modelo completo).
 30985  --   055 — SELETOR RELATIVO NA TORRE INFINITA: com a preparacao ja existente geometricAmplitude (b_n = 2^-n/24)
 30986  --     e os pesos da torre, a leitura de verossimilhanca do cociclo SEPARA todas as configuracoes infinitas
 30987  --     quando t != 0 (contraste a(x) = log(1+3x/2) - log(1-3x) com 2a(x/2) < a(x): cada a_n domina toda a cauda;
 30988  --     codigo binario injetivo); a leitura coincide com os logaritmos dos pesos efetivos e com o gerador de
 30989  --     verossimilhanca do kernel (existing_global_generator_bound / density_normalized / cocycle_limit);
 30990  --     a densidade existente e o estado preparado. [DERIVED, analitico, NAO Lean]: A = C*(P_n), D = W*(P_n)
 30991  --     recuperados pelo cociclo; [DERIVED + KNOWN]: esperanca D no fator inteiro (Takesaki). D e comutativa,
 30992  --     M e o ambiente: W*(u) = D nao e W*(u) = M. Vale para geometricAmplitude e t != 0, nao para todo perfil.
 30993  --   056 — METRICAS DA TORRE E LIMITES DA RECONSTRUCAO: d_t(x,y) = |g_t(x) - g_t(y)| e metrica (t != 0) e a
 30994  --     escala e livre; Fisher radial F(r) = sum b_n^2/[q_n(1-q_n)] com 1/96 <= F <= 4/357 e F(0) = 1/96 (soma e
 30995  --     cotas Lean; identificacao probabilistica global analitica); entropia relativa/t^4 -> F(0)/2 = 1/192;
 30996  --     NEGATIVOS: a familia de um parametro tem Gram 2x2 de determinante ZERO (nao gera area por renomear
 30997  --     coordenadas); o gerador relativo como Dirac tem distancia de comutadores INFINITA entre configuracoes
 30998  --     distintas (comutador zero com as coordenadas); o gauge relativo exp(isP_n) preserva ambos os estados e o
 30999  --     cociclo (liberdade residual), e seu gerador NAO e central ([P_0, E_01] = E_01 != 0).
 31000  --   Estatuto: [REAL] o compilado; [DERIVED] reconstrucao da algebra diagonal, interpretacao global de Fisher,
 31001  --   4||xi_r||^2 = F(r), arcsin, distancia de Connes; [OPEN] geometria fisica 3+1, area-entropia geometrica,
 31002  --   calor fisico, acao gravitacional, Einstein-Cartan sem hipoteses. Nenhum nome ligado a H3/area/gate.
 31003  -- Auditoria da gerencia (sessao d554e796, 08/09/2026): hashes 10/10 + 13/13; 2/2 auditores da bancada exit 0;
 31004  --   sem revisao cientifica independente na bancada (declarado) — a gerencia leu os enunciados;
 31005  --   recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao; fontes lidas das SUBPASTAS da entrega.
 31006  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 31007  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31008  -- ---------------------------------------------------------------------
 31009  import TGLExt.ExistingTowerRealization
 31010  set_option autoImplicit false
 31011  set_option maxHeartbeats 1800000
 31012  namespace ChatgptAudit.Geometry056
 31013  open ChatgptAudit.CocycleRealization
 31014  noncomputable section
 31015  
 31016  def spectralDistance (t : ℝ) (u v : ℕ → Bool) : ℝ :=
 31017    |geometricLogReading t u-geometricLogReading t v|
 31018  
 31019  theorem spectral_distance_nonnegative (t : ℝ) (u v : ℕ → Bool) :
 31020      0 ≤ spectralDistance t u v := abs_nonneg _
 31021  
 31022  theorem spectral_distance_self (t : ℝ) (u : ℕ → Bool) :
 31023      spectralDistance t u u=0 := by simp [spectralDistance]
 31024  
 31025  theorem spectral_distance_symmetric (t : ℝ) (u v : ℕ → Bool) :
 31026      spectralDistance t u v=spectralDistance t v u := abs_sub_comm _ _
 31027  
 31028  theorem spectral_distance_triangle (t : ℝ) (u v w : ℕ → Bool) :
 31029      spectralDistance t u w  ≤  spectralDistance t u v+spectralDistance t v w :=
 31030    abs_sub_le _ _ _
 31031  
 31032  theorem spectral_distance_zero_iff {t : ℝ} (ht : t≠0) (u v : ℕ → Bool) :
 31033      spectralDistance t u v=0 ↔ u=v := by
 31034    rw [spectralDistance,abs_eq_zero,sub_eq_zero]
 31035    exact (geometric_log_reading_injective ht).eq_iff
 31036  
 31037  theorem spectral_distance_positive {t : ℝ} (ht : t≠0)
 31038      {u v : ℕ → Bool} (h : u≠v) : 0<spectralDistance t u v :=
 31039    lt_of_le_of_ne (spectral_distance_nonnegative t u v)
 31040      (Ne.symm (fun hz => h ((spectral_distance_zero_iff ht u v).mp hz)))
 31041  
 31042  def scaledSpectralDistance (c t : ℝ) (u v : ℕ → Bool) : ℝ :=
 31043    c*spectralDistance t u v
 31044  
 31045  theorem scaled_spectral_distance_triangle {c : ℝ} (hc : 0 ≤ c)
 31046      (t : ℝ) (u v w : ℕ → Bool) :
 31047      scaledSpectralDistance c t u w  ≤ 
 31048        scaledSpectralDistance c t u v+scaledSpectralDistance c t v w := by
 31049    have h := mul_le_mul_of_nonneg_left (spectral_distance_triangle t u v w) hc
 31050    simpa only [scaledSpectralDistance,mul_add] using h
 31051  
 31052  theorem scaled_spectral_distance_zero_iff {c t : ℝ} (hc : 0<c) (ht : t≠0)
 31053      (u v : ℕ → Bool) :
 31054      scaledSpectralDistance c t u v=0 ↔ u=v := by
 31055    rw [scaledSpectralDistance,mul_eq_zero]
 31056    simp only [ne_of_gt hc,false_or,spectral_distance_zero_iff ht]
 31057  
 31058  theorem different_scales_give_different_distances {c d t : ℝ}
 31059      (hcd : c≠d) (ht : t≠0) {u v : ℕ → Bool} (huv : u≠v) :
 31060      scaledSpectralDistance c t u v ≠ scaledSpectralDistance d t u v := by
 31061    intro he
 31062    have hn : spectralDistance t u v≠0 := ne_of_gt (spectral_distance_positive ht huv)
 31063    exact hcd (mul_right_cancel₀ hn he)
 31064  
 31065  def binaryCoordinateTest (c : ℝ) (n : ℕ) (u : ℕ → Bool) : ℝ :=
 31066    if u n then c else 0
 31067  
 31068  theorem coordinate_separates_with_arbitrary_size {u v : ℕ → Bool} (h : u≠v)
 31069      (R : ℝ) :
 31070      ∃ (n : ℕ) (c : ℝ),
 31071        R < |binaryCoordinateTest c n u-binaryCoordinateTest c n v| := by
 31072    have hex : ∃ n, u n≠v n := by
 31073      by_contra hn
 31074      apply h
 31075      funext n
 31076      by_contra hv
 31077      exact hn ⟨n,hv⟩
 31078    obtain ⟨n,hn⟩ := hex
 31079    refine ⟨n,|R|+1,?_⟩
 31080    have hpos : 0 ≤ |R|+1 := by positivity
 31081    have hR := le_abs_self R
 31082    cases hu : u n <;> cases hv : v n
 31083    · exact False.elim (hn (hu.trans hv.symm))
 31084    · simp only [binaryCoordinateTest,hu,hv,Bool.false_eq_true,if_false,if_true,
 31085        zero_sub,abs_neg,abs_of_nonneg hpos]
 31086      linarith
 31087    · simp only [binaryCoordinateTest,hu,hv,Bool.false_eq_true,if_false,if_true,
 31088        sub_zero,abs_of_nonneg hpos]
 31089      linarith
 31090    · exact False.elim (hn (hu.trans hv.symm))
 31091  
 31092  #print axioms spectralDistance
 31093  #print axioms spectral_distance_nonnegative
 31094  #print axioms spectral_distance_self
 31095  #print axioms spectral_distance_symmetric
 31096  #print axioms spectral_distance_triangle
 31097  #print axioms spectral_distance_zero_iff
 31098  #print axioms spectral_distance_positive
 31099  #print axioms scaledSpectralDistance
 31100  #print axioms scaled_spectral_distance_triangle
 31101  #print axioms scaled_spectral_distance_zero_iff
 31102  #print axioms different_scales_give_different_distances
 31103  #print axioms binaryCoordinateTest
 31104  #print axioms coordinate_separates_with_arbitrary_size
 31105  
 31106  end
 31107  end ChatgptAudit.Geometry056
 31108  ''',
 31109      "TGLExt/InfiniteFisherGeometry.lean":
 31110  r'''-- ---------------------------------------------------------------------
 31111  -- PEDRA DA BANCADA CHATGPT — ENTREGA_056 ESPONTANEA (08/09/2026), transposta em 08/09/2026
 31112  -- Lote 055..056 (6 modulos; origem: ordem direta do operador a bancada para demonstrar no modelo completo).
 31113  --   055 — SELETOR RELATIVO NA TORRE INFINITA: com a preparacao ja existente geometricAmplitude (b_n = 2^-n/24)
 31114  --     e os pesos da torre, a leitura de verossimilhanca do cociclo SEPARA todas as configuracoes infinitas
 31115  --     quando t != 0 (contraste a(x) = log(1+3x/2) - log(1-3x) com 2a(x/2) < a(x): cada a_n domina toda a cauda;
 31116  --     codigo binario injetivo); a leitura coincide com os logaritmos dos pesos efetivos e com o gerador de
 31117  --     verossimilhanca do kernel (existing_global_generator_bound / density_normalized / cocycle_limit);
 31118  --     a densidade existente e o estado preparado. [DERIVED, analitico, NAO Lean]: A = C*(P_n), D = W*(P_n)
 31119  --     recuperados pelo cociclo; [DERIVED + KNOWN]: esperanca D no fator inteiro (Takesaki). D e comutativa,
 31120  --     M e o ambiente: W*(u) = D nao e W*(u) = M. Vale para geometricAmplitude e t != 0, nao para todo perfil.
 31121  --   056 — METRICAS DA TORRE E LIMITES DA RECONSTRUCAO: d_t(x,y) = |g_t(x) - g_t(y)| e metrica (t != 0) e a
 31122  --     escala e livre; Fisher radial F(r) = sum b_n^2/[q_n(1-q_n)] com 1/96 <= F <= 4/357 e F(0) = 1/96 (soma e
 31123  --     cotas Lean; identificacao probabilistica global analitica); entropia relativa/t^4 -> F(0)/2 = 1/192;
 31124  --     NEGATIVOS: a familia de um parametro tem Gram 2x2 de determinante ZERO (nao gera area por renomear
 31125  --     coordenadas); o gerador relativo como Dirac tem distancia de comutadores INFINITA entre configuracoes
 31126  --     distintas (comutador zero com as coordenadas); o gauge relativo exp(isP_n) preserva ambos os estados e o
 31127  --     cociclo (liberdade residual), e seu gerador NAO e central ([P_0, E_01] = E_01 != 0).
 31128  --   Estatuto: [REAL] o compilado; [DERIVED] reconstrucao da algebra diagonal, interpretacao global de Fisher,
 31129  --   4||xi_r||^2 = F(r), arcsin, distancia de Connes; [OPEN] geometria fisica 3+1, area-entropia geometrica,
 31130  --   calor fisico, acao gravitacional, Einstein-Cartan sem hipoteses. Nenhum nome ligado a H3/area/gate.
 31131  -- Auditoria da gerencia (sessao d554e796, 08/09/2026): hashes 10/10 + 13/13; 2/2 auditores da bancada exit 0;
 31132  --   sem revisao cientifica independente na bancada (declarado) — a gerencia leu os enunciados;
 31133  --   recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao; fontes lidas das SUBPASTAS da entrega.
 31134  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 31135  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31136  -- ---------------------------------------------------------------------
 31137  import TGLExt.SpectralMetricGeometry
 31138  import TGLExt.DiagonalRelativeEntropy
 31139  import TGLExt.SummableRelativeQuartic
 31140  set_option autoImplicit false
 31141  set_option maxHeartbeats 2400000
 31142  namespace ChatgptAudit.Geometry056
 31143  open Filter Topology Set TGLExt ChatgptAudit.CocycleRealization
 31144    ChatgptAudit.Response028 ChatgptAudit.Micro021
 31145  noncomputable section
 31146  
 31147  def radialWeight (r : ℝ) (n : ℕ) : ℝ :=
 31148    1/3-geometricAmplitude.value n*r
 31149  
 31150  def radialFisherTerm (r : ℝ) (n : ℕ) : ℝ :=
 31151    (geometricAmplitude.value n)^2/(radialWeight r n*(1-radialWeight r n))
 31152  
 31153  def radialFisher (r : ℝ) : ℝ := ∑' n, radialFisherTerm r n
 31154  
 31155  def regularSpeed (t : ℝ) : ℝ := 2*t/(1+t^2)^2
 31156  
 31157  def timeFisher (t : ℝ) : ℝ :=
 31158    (regularSpeed t)^2*radialFisher (regularParameter t)
 31159  
 31160  theorem radial_weight_is_existing (t : ℝ) (n : ℕ) :
 31161      radialWeight (regularParameter t) n=(amplitudeProfile geometricAmplitude t).w n := rfl
 31162  
 31163  theorem geometric_amplitude_sharp_bound (n : ℕ) :
 31164      geometricAmplitude.value n ≤ 1/24 := by
 31165    have hp : (1/2:ℝ)^n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
 31166    change (1/24:ℝ)*(1/2)^n ≤ 1/24
 31167    linarith
 31168  
 31169  theorem radial_weight_bounds {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) (n : ℕ) :
 31170      7/24 ≤ radialWeight r n ∧ radialWeight r n ≤ 1/3 := by
 31171    have h0 := geometricAmplitude.nonnegative n
 31172    have h1 := geometric_amplitude_sharp_bound n
 31173    have hm := mul_le_mul_of_nonneg_left hb h0
 31174    have hn := mul_nonneg h0 hr
 31175    dsimp [radialWeight]
 31176    constructor <;> nlinarith
 31177  
 31178  theorem radial_variance_bounds {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) (n : ℕ) :
 31179      119/576  ≤  radialWeight r n*(1-radialWeight r n) ∧
 31180        radialWeight r n*(1-radialWeight r n) ≤ 2/9 := by
 31181    obtain ⟨h0,h1⟩ := radial_weight_bounds hr hb n
 31182    have hl := mul_nonneg (sub_nonneg.mpr h0)
 31183      (show 0 ≤ 1-radialWeight r n-7/24 by linarith)
 31184    have hu := mul_nonneg (sub_nonneg.mpr h1)
 31185      (show 0 ≤ 1-1/3-radialWeight r n by linarith)
 31186    constructor <;> nlinarith
 31187  
 31188  theorem radial_fisher_term_bounds {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) (n : ℕ) :
 31189      (9/2)*(geometricAmplitude.value n)^2  ≤  radialFisherTerm r n ∧
 31190        radialFisherTerm r n ≤ (576/119)*(geometricAmplitude.value n)^2 := by
 31191    obtain ⟨h0,h1⟩ := radial_variance_bounds hr hb n
 31192    have hp : 0<radialWeight r n*(1-radialWeight r n) := by linarith
 31193    have hsq := sq_nonneg (geometricAmplitude.value n)
 31194    unfold radialFisherTerm
 31195    constructor
 31196    · apply (le_div_iff₀ hp).mpr
 31197      have hh := mul_le_mul_of_nonneg_left h1 hsq
 31198      nlinarith
 31199    · apply (div_le_iff₀ hp).mpr
 31200      have hh := mul_le_mul_of_nonneg_left h0 hsq
 31201      nlinarith
 31202  
 31203  theorem radial_fisher_term_nonnegative {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) (n : ℕ) :
 31204      0 ≤ radialFisherTerm r n := by
 31205    have h := (radial_fisher_term_bounds hr hb n).1
 31206    have hn : 0 ≤ (9/2:ℝ)*(geometricAmplitude.value n)^2 := by positivity
 31207    linarith
 31208  
 31209  theorem radial_fisher_summable {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) :
 31210      Summable (radialFisherTerm r) :=
 31211    Summable.of_nonneg_of_le (radial_fisher_term_nonnegative hr hb)
 31212      (fun n => (radial_fisher_term_bounds hr hb n).2)
 31213      ((amplitude_square_summable geometricAmplitude).mul_left (576/119))
 31214  
 31215  theorem radial_fisher_bounds {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) :
 31216      1/96 ≤ radialFisher r ∧ radialFisher r ≤ 4/357 := by
 31217    have hl := Summable.tsum_le_tsum (fun n => (radial_fisher_term_bounds hr hb n).1)
 31218      ((amplitude_square_summable geometricAmplitude).mul_left (9/2))
 31219      (radial_fisher_summable hr hb)
 31220    have hu := Summable.tsum_le_tsum (fun n => (radial_fisher_term_bounds hr hb n).2)
 31221      (radial_fisher_summable hr hb)
 31222      ((amplitude_square_summable geometricAmplitude).mul_left (576/119))
 31223    rw [tsum_mul_left] at hl hu
 31224    change (9/2)*amplitudeSquareMass geometricAmplitude ≤ radialFisher r at hl
 31225    change radialFisher r ≤ (576/119)*amplitudeSquareMass geometricAmplitude at hu
 31226    rw [geometric_amplitude_square_mass] at hl hu
 31227    constructor <;> linarith
 31228  
 31229  theorem radial_fisher_positive {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) :
 31230      0<radialFisher r := lt_of_lt_of_le (by norm_num) (radial_fisher_bounds hr hb).1
 31231  
 31232  theorem radial_fisher_prefix_limit {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ 1) :
 31233      Tendsto (fun N => ∑ n∈Finset.range (N+1),radialFisherTerm r n)
 31234        atTop (𝓝 (radialFisher r)) :=
 31235    (radial_fisher_summable hr hb).hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
 31236  
 31237  theorem regular_parameter_derivative (t : ℝ) :
 31238      HasDerivAt regularParameter (regularSpeed t) t := by
 31239    have h := ((hasDerivAt_id t).pow 2).div
 31240      ((hasDerivAt_const t (1:ℝ)).add ((hasDerivAt_id t).pow 2))
 31241      (ne_of_gt (show 0<1+t^2 by positivity))
 31242    convert! h using 1
 31243    simp [regularSpeed]
 31244    ring
 31245  
 31246  theorem radial_weight_derivative (r : ℝ) (n : ℕ) :
 31247      HasDerivAt (fun s => radialWeight s n) (-geometricAmplitude.value n) r := by
 31248    convert! (hasDerivAt_const r (1/3:ℝ)).sub
 31249      ((hasDerivAt_id r).const_mul (geometricAmplitude.value n)) using 1
 31250    simp
 31251  
 31252  theorem actual_weight_derivative (t : ℝ) (n : ℕ) :
 31253      HasDerivAt (fun s => (amplitudeProfile geometricAmplitude s).w n)
 31254        (-geometricAmplitude.value n*regularSpeed t) t :=
 31255    (radial_weight_derivative (regularParameter t) n).comp t (regular_parameter_derivative t)
 31256  
 31257  theorem regular_speed_ne_zero {t : ℝ} (ht : t≠0) : regularSpeed t≠0 := by
 31258    unfold regularSpeed
 31259    exact div_ne_zero (mul_ne_zero (by norm_num) ht) (ne_of_gt (by positivity))
 31260  
 31261  theorem time_fisher_positive {t : ℝ} (ht : t≠0) : 0<timeFisher t :=
 31262    mul_pos (sq_pos_of_ne_zero (regular_speed_ne_zero ht))
 31263      (radial_fisher_positive (regular_parameter_nonnegative t) (regular_parameter_lt_one t).le)
 31264  
 31265  theorem time_fisher_zero : timeFisher 0=0 := by
 31266    simp [timeFisher,regularSpeed]
 31267  
 31268  theorem bernoulli_score_mean_zero {q b : ℝ} (hq : 0<q) (h1 : q<1) :
 31269      q*(-b/q)+(1-q)*(b/(1-q))=0 := by
 31270    have hn : 1-q≠0 := ne_of_gt (sub_pos.mpr h1)
 31271    field_simp
 31272    ring
 31273  
 31274  theorem bernoulli_score_variance {q b : ℝ} (hq : 0<q) (h1 : q<1) :
 31275      q*(-b/q)^2+(1-q)*(b/(1-q))^2=b^2/(q*(1-q)) := by
 31276    have hq0 : q≠0 := ne_of_gt hq
 31277    have hn : 1-q≠0 := ne_of_gt (sub_pos.mpr h1)
 31278    field_simp
 31279    ring
 31280  
 31281  theorem fisher_angular_coefficient {q a : ℝ} (hq : 0<q) (h1 : q<1) :
 31282      (2*Real.sqrt (q*(1-q))*a)^2/(q*(1-q))=4*a^2 := by
 31283    have hp : 0<q*(1-q) := mul_pos hq (sub_pos.mpr h1)
 31284    rw [div_eq_iff (ne_of_gt hp)]
 31285    nlinarith [Real.sq_sqrt hp.le]
 31286  
 31287  def oneParameterGram (h u v : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
 31288    !![h*u^2,h*u*v;h*u*v,h*v^2]
 31289  
 31290  theorem one_parameter_has_zero_two_area (h u v : ℝ) :
 31291      Matrix.det (oneParameterGram h u v)=0 := by
 31292    simp [oneParameterGram,Matrix.det_fin_two]
 31293    ring
 31294  
 31295  
 31296  theorem radial_fisher_at_reference : radialFisher 0=1/96 := by
 31297    have ht : ∀ n, radialFisherTerm 0 n=(9/2)*(geometricAmplitude.value n)^2 := by
 31298      intro n
 31299      dsimp [radialFisherTerm,radialWeight]
 31300      ring
 31301    unfold radialFisher
 31302    simp_rw [ht]
 31303    rw [tsum_mul_left]
 31304    change (9/2)*amplitudeSquareMass geometricAmplitude=1/96
 31305    rw [geometric_amplitude_square_mass]
 31306    norm_num
 31307  
 31308  theorem actual_relative_entropy_recovers_fisher :
 31309      Tendsto (fun t : ℝ => amplitudeRelativeEntropy geometricAmplitude t/t^4)
 31310        (𝓝[≠] 0) (𝓝 (radialFisher 0/2)) := by
 31311    have h := ChatgptAudit.Quartic037.amplitude_relative_quartic_limit geometricAmplitude
 31312    rw [geometric_amplitude_square_mass] at h
 31313    rw [radial_fisher_at_reference]
 31314    norm_num at h ⊢
 31315    exact h
 31316  
 31317  #print axioms radialWeight
 31318  #print axioms radialFisherTerm
 31319  #print axioms radialFisher
 31320  #print axioms regularSpeed
 31321  #print axioms timeFisher
 31322  #print axioms radial_weight_is_existing
 31323  #print axioms geometric_amplitude_sharp_bound
 31324  #print axioms radial_weight_bounds
 31325  #print axioms radial_variance_bounds
 31326  #print axioms radial_fisher_term_bounds
 31327  #print axioms radial_fisher_term_nonnegative
 31328  #print axioms radial_fisher_summable
 31329  #print axioms radial_fisher_bounds
 31330  #print axioms radial_fisher_positive
 31331  #print axioms radial_fisher_prefix_limit
 31332  #print axioms regular_parameter_derivative
 31333  #print axioms radial_weight_derivative
 31334  #print axioms actual_weight_derivative
 31335  #print axioms regular_speed_ne_zero
 31336  #print axioms time_fisher_positive
 31337  #print axioms time_fisher_zero
 31338  #print axioms bernoulli_score_mean_zero
 31339  #print axioms bernoulli_score_variance
 31340  #print axioms fisher_angular_coefficient
 31341  #print axioms oneParameterGram
 31342  #print axioms one_parameter_has_zero_two_area
 31343  #print axioms radial_fisher_at_reference
 31344  #print axioms actual_relative_entropy_recovers_fisher
 31345  
 31346  end
 31347  end ChatgptAudit.Geometry056
 31348  ''',
 31349      "TGLExt/RelativeCocycleGeometricObstructions.lean":
 31350  r'''-- ---------------------------------------------------------------------
 31351  -- PEDRA DA BANCADA CHATGPT — ENTREGA_056 ESPONTANEA (08/09/2026), transposta em 08/09/2026
 31352  -- Lote 055..056 (6 modulos; origem: ordem direta do operador a bancada para demonstrar no modelo completo).
 31353  --   055 — SELETOR RELATIVO NA TORRE INFINITA: com a preparacao ja existente geometricAmplitude (b_n = 2^-n/24)
 31354  --     e os pesos da torre, a leitura de verossimilhanca do cociclo SEPARA todas as configuracoes infinitas
 31355  --     quando t != 0 (contraste a(x) = log(1+3x/2) - log(1-3x) com 2a(x/2) < a(x): cada a_n domina toda a cauda;
 31356  --     codigo binario injetivo); a leitura coincide com os logaritmos dos pesos efetivos e com o gerador de
 31357  --     verossimilhanca do kernel (existing_global_generator_bound / density_normalized / cocycle_limit);
 31358  --     a densidade existente e o estado preparado. [DERIVED, analitico, NAO Lean]: A = C*(P_n), D = W*(P_n)
 31359  --     recuperados pelo cociclo; [DERIVED + KNOWN]: esperanca D no fator inteiro (Takesaki). D e comutativa,
 31360  --     M e o ambiente: W*(u) = D nao e W*(u) = M. Vale para geometricAmplitude e t != 0, nao para todo perfil.
 31361  --   056 — METRICAS DA TORRE E LIMITES DA RECONSTRUCAO: d_t(x,y) = |g_t(x) - g_t(y)| e metrica (t != 0) e a
 31362  --     escala e livre; Fisher radial F(r) = sum b_n^2/[q_n(1-q_n)] com 1/96 <= F <= 4/357 e F(0) = 1/96 (soma e
 31363  --     cotas Lean; identificacao probabilistica global analitica); entropia relativa/t^4 -> F(0)/2 = 1/192;
 31364  --     NEGATIVOS: a familia de um parametro tem Gram 2x2 de determinante ZERO (nao gera area por renomear
 31365  --     coordenadas); o gerador relativo como Dirac tem distancia de comutadores INFINITA entre configuracoes
 31366  --     distintas (comutador zero com as coordenadas); o gauge relativo exp(isP_n) preserva ambos os estados e o
 31367  --     cociclo (liberdade residual), e seu gerador NAO e central ([P_0, E_01] = E_01 != 0).
 31368  --   Estatuto: [REAL] o compilado; [DERIVED] reconstrucao da algebra diagonal, interpretacao global de Fisher,
 31369  --   4||xi_r||^2 = F(r), arcsin, distancia de Connes; [OPEN] geometria fisica 3+1, area-entropia geometrica,
 31370  --   calor fisico, acao gravitacional, Einstein-Cartan sem hipoteses. Nenhum nome ligado a H3/area/gate.
 31371  -- Auditoria da gerencia (sessao d554e796, 08/09/2026): hashes 10/10 + 13/13; 2/2 auditores da bancada exit 0;
 31372  --   sem revisao cientifica independente na bancada (declarado) — a gerencia leu os enunciados;
 31373  --   recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao; fontes lidas das SUBPASTAS da entrega.
 31374  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 31375  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31376  -- ---------------------------------------------------------------------
 31377  import TGLExt.SpectralMetricGeometry
 31378  import TGLExt.CentralizerPhaseOrbit
 31379  set_option autoImplicit false
 31380  set_option maxHeartbeats 2400000
 31381  namespace ChatgptAudit.Geometry056
 31382  open Filter Topology Set TGLExt ChatgptAudit.CocycleRealization
 31383    ChatgptAudit.Response028 ChatgptAudit.Cocycle030 ChatgptAudit.Density033
 31384    ChatgptAudit.Angular034 ChatgptAudit.Thermal025
 31385  noncomputable section
 31386  
 31387  theorem site_commutes_existing_term (t : ℝ) (n k : ℕ) :
 31388      Commute (siteZeroProjection thirdThermalReference n)
 31389        (likelihoodTerm geometricAmplitude t k) := by
 31390    unfold likelihoodTerm siteLikelihood
 31391    exact ((site_zero_commute thirdThermalReference n k).smul_right _).add_right
 31392      (((Commute.one_right _).sub_right
 31393        (site_zero_commute thirdThermalReference n k)).smul_right _)
 31394  
 31395  theorem site_commutes_existing_generator (t : ℝ) (n : ℕ) :
 31396      Commute (siteZeroProjection thirdThermalReference n)
 31397        (likelihoodGenerator geometricAmplitude t) :=
 31398    Commute.tsum_right _ (fun k => site_commutes_existing_term t n k)
 31399  
 31400  theorem coordinate_test_has_zero_commutator (t c : ℝ) (n : ℕ) :
 31401      likelihoodGenerator geometricAmplitude t*((c:ℂ) • siteZeroProjection thirdThermalReference n) -
 31402        ((c:ℂ) • siteZeroProjection thirdThermalReference n)*likelihoodGenerator geometricAmplitude t=0 :=
 31403    sub_eq_zero.mpr ((site_commutes_existing_generator t n).symm.smul_right (c:ℂ)).eq
 31404  
 31405  theorem existing_generator_has_unbounded_commutator_distance (t : ℝ)
 31406      {u v : ℕ → Bool} (huv : u≠v) (R : ℝ) :
 31407      ∃ (n : ℕ) (c : ℝ),
 31408        ‖likelihoodGenerator geometricAmplitude t*((c:ℂ) • siteZeroProjection thirdThermalReference n) -
 31409          ((c:ℂ) • siteZeroProjection thirdThermalReference n)*likelihoodGenerator geometricAmplitude t‖ ≤ 1 ∧
 31410        R < |binaryCoordinateTest c n u-binaryCoordinateTest c n v| := by
 31411    obtain ⟨n,c,hc⟩ := coordinate_separates_with_arbitrary_size huv R
 31412    exact ⟨n,c,by rw [coordinate_test_has_zero_commutator]; norm_num,hc⟩
 31413  
 31414  def relativeSiteGauge (n : ℕ) (s : ℝ) :
 31415      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 31416    boundedPhase thirdThermalReference (siteZeroProjection thirdThermalReference n) s
 31417  
 31418  theorem relative_site_gauge_unitary (n : ℕ) (s : ℝ) :
 31419      relativeSiteGauge n s∈unitary _ :=
 31420    bounded_phase_unitary _ _ (site_zero_projection _ n).isSelfAdjoint s
 31421  
 31422  theorem relative_site_gauge_centralizer (n : ℕ) (s : ℝ) :
 31423      relativeSiteGauge n s∈omegaCentralizer thirdThermalReference :=
 31424    bounded_phase_centralizer _ _ (site_zero_mem_centralizer _ n) s
 31425  
 31426  theorem relative_site_gauge_commutes_generator (n : ℕ) (s t : ℝ) :
 31427      Commute (relativeSiteGauge n s) (likelihoodGenerator geometricAmplitude t) :=
 31428    ((site_commutes_existing_generator t n).smul_left ((s:ℂ)*Complex.I)).exp_left
 31429  
 31430  theorem relative_site_gauge_commutes_density (n : ℕ) (s t : ℝ) :
 31431      Commute (relativeSiteGauge n s) (likelihoodDensity geometricAmplitude t) :=
 31432    (relative_site_gauge_commutes_generator n s t).exp_right
 31433  
 31434  theorem relative_site_gauge_commutes_cocycle (n : ℕ) (s t z : ℝ) :
 31435      Commute (relativeSiteGauge n s) (likelihoodCocycle geometricAmplitude t z) :=
 31436    ((relative_site_gauge_commutes_generator n s t).smul_right ((z:ℂ)*Complex.I)).exp_right
 31437  
 31438  theorem unitary_conjugation_fixes_commuting
 31439      (U A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 31440      (hu : U∈unitary _) (h : Commute U A) :
 31441      star U*A*U=A := by
 31442    rw [mul_assoc,h.symm.eq,←mul_assoc,(Unitary.mem_iff.mp hu).1,one_mul]
 31443  
 31444  theorem relative_site_gauge_fixes_cocycle (n : ℕ) (s t z : ℝ) :
 31445      star (relativeSiteGauge n s)*likelihoodCocycle geometricAmplitude t z*
 31446        relativeSiteGauge n s=likelihoodCocycle geometricAmplitude t z :=
 31447    unitary_conjugation_fixes_commuting _ _ (relative_site_gauge_unitary n s)
 31448      (relative_site_gauge_commutes_cocycle n s t z)
 31449  
 31450  theorem relative_site_gauge_fixes_site (n k : ℕ) (s : ℝ) :
 31451      star (relativeSiteGauge n s)*siteZeroProjection thirdThermalReference k*
 31452        relativeSiteGauge n s=siteZeroProjection thirdThermalReference k :=
 31453    unitary_conjugation_fixes_commuting _ _ (relative_site_gauge_unitary n s)
 31454      (((site_zero_commute thirdThermalReference n k).smul_left ((s:ℂ)*Complex.I)).exp_left)
 31455  
 31456  theorem relative_site_gauge_preserves_reference (n : ℕ) (s : ℝ)
 31457      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 31458      (hA : A∈theFactorObject thirdThermalReference) :
 31459      omegaState thirdThermalReference (star (relativeSiteGauge n s)*A*relativeSiteGauge n s)=
 31460        omegaState thirdThermalReference A :=
 31461    centralizer_unitary_preserves_state _ _ (relative_site_gauge_centralizer n s)
 31462      (relative_site_gauge_unitary n s) A hA
 31463  
 31464  theorem relative_site_gauge_preserves_preparation (n : ℕ) (s t : ℝ)
 31465      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 31466      (hA : A∈theFactorObject thirdThermalReference) :
 31467      amplitudeState geometricAmplitude t (star (relativeSiteGauge n s)*A*relativeSiteGauge n s)=
 31468        amplitudeState geometricAmplitude t A := by
 31469    have hU := (relative_site_gauge_centralizer n s).1
 31470    have hH := likelihood_density_mem_factor geometricAmplitude t
 31471    have hs : Commute (likelihoodDensity geometricAmplitude t) (star (relativeSiteGauge n s)) := by
 31472      have h := congrArg star (relative_site_gauge_commutes_density n s t).eq
 31473      change likelihoodDensity geometricAmplitude t*star (relativeSiteGauge n s)=
 31474        star (relativeSiteGauge n s)*likelihoodDensity geometricAmplitude t
 31475      simpa only [star_mul,(likelihood_density_selfadjoint geometricAmplitude t).star_eq] using h
 31476    rw [likelihood_density_state_left _ _ _ (mul_mem (mul_mem (star_mem hU) hA) hU),
 31477      likelihood_density_state_left _ _ A hA]
 31478    have he : likelihoodDensity geometricAmplitude t*
 31479        (star (relativeSiteGauge n s)*A*relativeSiteGauge n s)=
 31480        star (relativeSiteGauge n s)*(likelihoodDensity geometricAmplitude t*A)*relativeSiteGauge n s := by
 31481      calc
 31482        _=(likelihoodDensity geometricAmplitude t*star (relativeSiteGauge n s))*A*
 31483            relativeSiteGauge n s := by noncomm_ring
 31484        _=(star (relativeSiteGauge n s)*likelihoodDensity geometricAmplitude t)*A*
 31485            relativeSiteGauge n s := by rw [hs.eq]
 31486        _=_ := by noncomm_ring
 31487    rw [he]
 31488    exact relative_site_gauge_preserves_reference n s _ (mul_mem hH hA)
 31489  
 31490  def firstOffDiagonal :
 31491      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 31492    towerPi thirdThermalReference (N:=0) (Matrix.single (0:Fin 2) 1 (1:ℂ))
 31493  
 31494  theorem first_off_diagonal_nonzero : firstOffDiagonal≠0 := by
 31495    intro h
 31496    have hz : towerPi thirdThermalReference (N:=0) (0:Matrix (Fin 2) (Fin 2) ℂ)=0 :=
 31497      (towerPiLinear thirdThermalReference 0).map_zero
 31498    have hm := (towerPi_injective thirdThermalReference 0) (h.trans hz.symm)
 31499    have he := congrArg (fun a : Matrix (Fin 2) (Fin 2) ℂ => a 0 1) hm
 31500    norm_num [Matrix.single_apply] at he
 31501  
 31502  theorem first_projection_left_off_diagonal :
 31503      siteZeroProjection thirdThermalReference 0*firstOffDiagonal=firstOffDiagonal := by
 31504    change towerPi thirdThermalReference (N:=0) (Matrix.single (0:Fin 2) 0 (1:ℂ))*
 31505      towerPi thirdThermalReference (N:=0) (Matrix.single (0:Fin 2) 1 (1:ℂ))=_
 31506    rw [←towerPi_mul]
 31507    congr 1
 31508    ext i j
 31509    fin_cases i <;> fin_cases j <;>
 31510      norm_num [Matrix.mul_apply,Fin.sum_univ_two,Matrix.single_apply]
 31511  
 31512  theorem first_projection_right_off_diagonal :
 31513      firstOffDiagonal*siteZeroProjection thirdThermalReference 0=0 := by
 31514    change towerPi thirdThermalReference (N:=0) (Matrix.single (0:Fin 2) 1 (1:ℂ))*
 31515      towerPi thirdThermalReference (N:=0) (Matrix.single (0:Fin 2) 0 (1:ℂ))=_
 31516    rw [←towerPi_mul]
 31517    have hm : (Matrix.single (0:Fin 2) (1:Fin 2) (1:ℂ))*
 31518        (Matrix.single (0:Fin 2) (0:Fin 2) (1:ℂ))=0 := by
 31519      ext i j
 31520      fin_cases i <;> fin_cases j <;>
 31521        norm_num [Matrix.mul_apply,Fin.sum_univ_two,Matrix.single_apply]
 31522    rw [hm]
 31523    exact (towerPiLinear thirdThermalReference 0).map_zero
 31524  
 31525  theorem gauge_generator_changes_quantum_observable :
 31526      siteZeroProjection thirdThermalReference 0*firstOffDiagonal -
 31527        firstOffDiagonal*siteZeroProjection thirdThermalReference 0=firstOffDiagonal := by
 31528    rw [first_projection_left_off_diagonal,first_projection_right_off_diagonal,sub_zero]
 31529  
 31530  theorem gauge_generator_is_not_central :
 31531      ¬Commute (siteZeroProjection thirdThermalReference 0) firstOffDiagonal := by
 31532    intro h
 31533    have he := sub_eq_zero.mpr h.eq
 31534    rw [gauge_generator_changes_quantum_observable] at he
 31535    exact first_off_diagonal_nonzero he
 31536  
 31537  #print axioms site_commutes_existing_term
 31538  #print axioms site_commutes_existing_generator
 31539  #print axioms coordinate_test_has_zero_commutator
 31540  #print axioms existing_generator_has_unbounded_commutator_distance
 31541  #print axioms relativeSiteGauge
 31542  #print axioms relative_site_gauge_unitary
 31543  #print axioms relative_site_gauge_centralizer
 31544  #print axioms relative_site_gauge_commutes_generator
 31545  #print axioms relative_site_gauge_commutes_density
 31546  #print axioms relative_site_gauge_commutes_cocycle
 31547  #print axioms unitary_conjugation_fixes_commuting
 31548  #print axioms relative_site_gauge_fixes_cocycle
 31549  #print axioms relative_site_gauge_fixes_site
 31550  #print axioms relative_site_gauge_preserves_reference
 31551  #print axioms relative_site_gauge_preserves_preparation
 31552  #print axioms firstOffDiagonal
 31553  #print axioms first_off_diagonal_nonzero
 31554  #print axioms first_projection_left_off_diagonal
 31555  #print axioms first_projection_right_off_diagonal
 31556  #print axioms gauge_generator_changes_quantum_observable
 31557  #print axioms gauge_generator_is_not_central
 31558  
 31559  end
 31560  end ChatgptAudit.Geometry056
 31561  ''',
 31562      # ===== v331: PEDRA DA GERENCIA (Claude, 07/09/2026) — A RAIZ DA ARVORE DA PROVA =====
 31563      # Um unico termo, `the_root_of_the_proof_tree`, auditado por #print axioms (trio), enuncia e prova em conjuncao:
 31564      # (i) o TEOREMA MESTRE H1 ∧ H2 ∧ H3 ⟹ pentada (v74); (ii) o LEMA 3 NA TORRE para TODO perfil — a esperanca de
 31565      # Takesaki CONSTRUIDA (046, Cesaro do fluxo modular) e covariante por todo horizonte omega-invariante: a divida
 31566      # importada [KNOWN, Takesaki] esta DESCARREGADA na torre; (iii) unicidade; (iv) fluxo modular; (v) trocas de sitios
 31567      # (045); (vi) a PAREDE de H3 (045): nenhum relogio do estado fecha as duas telas — H3 nao se deriva do estado
 31568      # sozinho, e INPUT com teorema de nao-derivabilidade; (vii) a forma nao fixa o valor (alpha e INPUT do observador).
 31569      # E os horizontes formam GRUPO (composicao e inverso; adT respeita ambos); a esperanca e covariante por toda
 31570      # composicao. Composicao pura de teoremas do kernel; nenhum axioma novo. A pedra v329 «still_conditional» fica
 31571      # SUPERADA AO LADO (the_aperiodic_antecedent_is_now_a_term). PROVADA = teorema em kernel; CONFIRMADA proibido.
 31572      "TGLExt/TheRootOfTheProofTree.lean":
 31573  r'''-- ---------------------------------------------------------------------
 31574  -- PEDRA DA GERENCIA (Claude, sessao d554e796) — 07/09/2026 — v331
 31575  -- A RAIZ DA ARVORE DA PROVA: um unico termo, auditado por `print axioms` (Audit.lean), que
 31576  -- ENUNCIA e PROVA em conjuncao o que a casa chama de «a solucao provada» da
 31577  -- gravitacao quantica da TGL — no sentido da regua (05/09/2026): PROVADA e
 31578  -- teorema em kernel; CONFIRMADA e juizo do observador, e segue proibida.
 31579  --   (i)   o TEOREMA MESTRE (v74): H1 ∧ H2 ∧ H3 ⟹ pentada (canto de Breuer,
 31580  --         Nome = 1, coframe, Lorentz por congruencia, δQ = κδA/(8πG));
 31581  --   (ii)  o LEMA 3 NA TORRE, TODO PERFIL (v308 + ENTREGA_046): a esperanca de
 31582  --         Takesaki CONSTRUIDA (`aperiodicExpectationInput`, media de Cesaro do
 31583  --         fluxo modular) e covariante por TODO horizonte omega-invariante —
 31584  --         a divida importada [KNOWN, Takesaki] esta DESCARREGADA na torre;
 31585  --   (iii) a UNICIDADE: todo habitante do contrato coincide com ela sobre M;
 31586  --   (iv)  o FLUXO MODULAR comuta com a esperanca (v329 + 046);
 31587  --   (v)   as TROCAS DE SITIOS (ENTREGA_045) comutam com a esperanca;
 31588  --   (vi)  a PAREDE de H3 (ENTREGA_045): para todo relogio do estado, alguma das
 31589  --         duas telas de mesmo estado e mesmo Ricci falha na 4a ordem — H3 nao
 31590  --         se deriva do estado sozinho; e INPUT com teorema de nao-derivabilidade;
 31591  --   (vii) a FORMA NAO FIXA O VALOR (v2xx): para todo valor existe r que o
 31592  --         realiza — alpha e INPUT do observador; e por isso beta e falsificavel.
 31593  -- Mais: os horizontes da torre formam GRUPO (composicao e inverso sao horizontes;
 31594  -- `adT` respeita ambos) e a esperanca e covariante por toda composicao.
 31595  -- Composicao PURA de teoremas ja no kernel: nenhum axioma novo, nenhuma hipotese
 31596  -- nova. O que fica de hipotese esta NOMEADO nos antecedentes: H1, H2, H3 e o
 31597  -- horizonte omega-invariante (o juramento constitutivo, tipado `TowerHorizon`).
 31598  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31599  -- ---------------------------------------------------------------------
 31600  import TGLExt.TriadMaster
 31601  import TGLExt.TheDammingByExpansion
 31602  import TGLExt.TheOathOnTheTower
 31603  import TGLExt.TheModularFlowIsAHorizon
 31604  import TGLExt.TheLiftFiresOnThePeriodicTower
 31605  import TGLExt.FiniteSiteHorizons
 31606  import TGLExt.StateClockDichotomy
 31607  import TGLExt.AperiodicTowerLift
 31608  
 31609  set_option autoImplicit false
 31610  set_option maxHeartbeats 400000
 31611  namespace TGLExt
 31612  open ChatgptAudit ChatgptAudit.Aperiodic046 ChatgptAudit.Horizons045 ChatgptAudit.Clock045
 31613  open ChatgptAudit.Response028 ChatgptAudit.Quartic037
 31614  noncomputable section
 31615  variable {P : SiteProfile}
 31616  
 31617  /-! ## A — o grupo dos horizontes da torre -/
 31618  
 31619  /-- [KERNEL] ★ a COMPOSICAO de dois horizontes omega-invariantes e um horizonte:
 31620      `U = h.U * k.U` e unitario, normaliza o fator (nos dois sentidos) e preserva omega. -/
 31621  def TowerHorizon.comp (h k : TowerHorizon P) : TowerHorizon P where
 31622    U := h.U * k.U
 31623    unitary_left := by
 31624      rw [star_mul, mul_assoc, ← mul_assoc (star h.U), h.unitary_left, one_mul, k.unitary_left]
 31625    unitary_right := by
 31626      rw [star_mul, mul_assoc, ← mul_assoc k.U, k.unitary_right, one_mul, h.unitary_right]
 31627    normalizes := by
 31628      intro A hA
 31629      have e : h.U * k.U * A * star (h.U * k.U) = h.U * (k.U * A * star k.U) * star h.U := by
 31630        rw [star_mul]; simp only [mul_assoc]
 31631      rw [e]; exact h.normalizes _ (k.normalizes A hA)
 31632    normalizes_inv := by
 31633      intro A hA
 31634      have e : star (h.U * k.U) * A * (h.U * k.U) = star k.U * (star h.U * A * h.U) * k.U := by
 31635        rw [star_mul]; simp only [mul_assoc]
 31636      rw [e]; exact k.normalizes_inv _ (h.normalizes_inv A hA)
 31637    preserves := by
 31638      intro A hA
 31639      have e : h.U * k.U * A * star (h.U * k.U) = h.U * (k.U * A * star k.U) * star h.U := by
 31640        rw [star_mul]; simp only [mul_assoc]
 31641      rw [e, h.preserves _ (k.normalizes A hA), k.preserves A hA]
 31642  
 31643  -- (o INVERSO `TowerHorizon.inv` (U = star h.U) ja e do kernel — TheOathOnTheTower, v308; reutilizado, nao duplicado.)
 31644  
 31645  /-- [KERNEL] `adT` respeita a composicao: `Ad(h ∘ k) = Ad(h) ∘ Ad(k)`. -/
 31646  theorem adT_comp (h k : TowerHorizon P) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 31647      adT (h.comp k) A = adT h (adT k A) := by
 31648    simp only [adT, TowerHorizon.comp, star_mul, mul_assoc]
 31649  
 31650  /-- [KERNEL] `Ad(h⁻¹) ∘ Ad(h) = id` sobre TODO operador. -/
 31651  theorem adT_inv_adT (h : TowerHorizon P) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 31652      adT h.inv (adT h A) = A := by
 31653    simp only [adT, TowerHorizon.inv, star_star]
 31654    calc star h.U * (h.U * A * star h.U) * h.U
 31655        = (star h.U * h.U) * A * (star h.U * h.U) := by simp only [mul_assoc]
 31656      _ = A := by rw [h.unitary_left, one_mul, mul_one]
 31657  
 31658  /-- [KERNEL] `Ad(h) ∘ Ad(h⁻¹) = id` sobre TODO operador. -/
 31659  theorem adT_adT_inv (h : TowerHorizon P) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 31660      adT h (adT h.inv A) = A := by
 31661    simp only [adT, TowerHorizon.inv, star_star]
 31662    calc h.U * (star h.U * A * h.U) * star h.U
 31663        = (h.U * star h.U) * A * (h.U * star h.U) := by simp only [mul_assoc]
 31664      _ = A := by rw [h.unitary_right, one_mul, mul_one]
 31665  
 31666  /-- [KERNEL] ★★ a esperanca e covariante por TODA composicao de horizontes — o
 31667      levantamento do Lema 3 (`the_lift_on_the_tower`) vale sobre o GRUPO gerado
 31668      (fluxo modular, trocas de sitios, permutacoes finitas e suas composicoes). -/
 31669  theorem expectation_covariant_under_horizon_composition (I : ExpectationInput P)
 31670      (h k : TowerHorizon P) :
 31671      ∀ A ∈ theFactorObject P, adT h (adT k (I.E A)) = I.E (adT h (adT k A)) := by
 31672    intro A hA
 31673    rw [← adT_comp, ← adT_comp]
 31674    exact the_lift_on_the_tower I (h.comp k) A hA
 31675  
 31676  /-- [KERNEL] ★★ a esperanca APERIODICA (046) e covariante pelo inverso de todo horizonte. -/
 31677  theorem aperiodic_expectation_covariant_under_inverse (h : TowerHorizon P) :
 31678      ∀ A ∈ theFactorObject P,
 31679        adT h.inv ((aperiodicExpectationInput P).E A) =
 31680          (aperiodicExpectationInput P).E (adT h.inv A) :=
 31681    the_lift_on_the_tower (aperiodicExpectationInput P) h.inv
 31682  
 31683  /-! ## B — a raiz -/
 31684  
 31685  /-- [KERNEL] ★★★ **A RAIZ DA ARVORE DA PROVA.** Um termo so, sete conjuntos, cada um
 31686      ja teorema no kernel; a raiz NAO acrescenta hipotese nem axioma — ela NOMEIA, num
 31687      unico `print axioms` (Audit.lean), o que esta provado e onde ficam as folhas:
 31688      (i) H1 ∧ H2 ∧ H3 ⟹ pentada; (ii) o Lema 3 na torre para TODO perfil;
 31689      (iii) unicidade; (iv) fluxo modular; (v) trocas de sitios; (vi) a parede de H3;
 31690      (vii) a forma nao fixa o valor. O que a natureza decide nao esta aqui — por
 31691      construcao, nao por omissao. -/
 31692  theorem the_root_of_the_proof_tree :
 31693      -- (i) o TEOREMA MESTRE: H1 ∧ H2 ∧ H3 ⟹ pentada
 31694      (∀ {L : Type} [Lattice L] [BoundedOrder L] {T : SubadditiveTraceData L}
 31695          (S : SusyRelativeData L T) (E : Matrix (Fin 4) (Fin 4) ℝ) (_hE : IsUnit E.det)
 31696          (H : HorizonEquilibriumData),
 31697          (0 < T.tau S.ker ∧ T.tau S.ker < ⊤) ∧
 31698            T.tau S.ker / T.tau S.ker = 1 ∧
 31699            (E⁻¹ * E = 1 ∧ LorentzByCongruence (solderMetric4 E⁻¹)) ∧
 31700            H.dQ = H.kappa * H.dA / (8 * Real.pi * H.G)) ∧
 31701      -- (ii) o LEMA 3 NA TORRE: todo perfil, todo horizonte omega-invariante
 31702      (∀ (P : SiteProfile) (h : TowerHorizon P), ∀ A ∈ theFactorObject P,
 31703          adT h ((aperiodicExpectationInput P).E A) =
 31704            (aperiodicExpectationInput P).E (adT h A)) ∧
 31705      -- (iii) a UNICIDADE do habitante do contrato
 31706      (∀ (P : SiteProfile) (I : ExpectationInput P), ∀ A ∈ theFactorObject P,
 31707          I.E A = (aperiodicExpectationInput P).E A) ∧
 31708      -- (iv) o FLUXO MODULAR comuta com a esperanca
 31709      (∀ (P : SiteProfile) (t : ℝ), ∀ A ∈ theFactorObject P,
 31710          modularConjugation P t ((aperiodicExpectationInput P).E A) =
 31711            (aperiodicExpectationInput P).E (modularConjugation P t A)) ∧
 31712      -- (v) as TROCAS DE SITIOS comutam com a esperanca (perfil estacionario)
 31713      (∀ (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n = p) (i j : ℕ), ∀ A ∈ theFactorObject P,
 31714          adT (swapHorizon P p hp i j) ((aperiodicExpectationInput P).E A) =
 31715            (aperiodicExpectationInput P).E (adT (swapHorizon P p hp i j) A)) ∧
 31716      -- (vi) a PAREDE de H3: nenhum relogio do estado fecha as duas telas
 31717      (∀ (b : SummableAmplitude) (eta : ℝ) (clock : StateClock),
 31718          0 < eta → 0 < amplitudeMass b →
 31719          ¬ FourthOrderMatch b eta 0 clock.time ∨
 31720            ¬ FourthOrderMatch b eta (quarticMatchedRicci b eta / 4) clock.time) ∧
 31721      -- (vii) a FORMA NAO FIXA O VALOR: alpha e INPUT do observador
 31722      (∀ {L m c : ℝ}, L ≠ 0 → m ≠ 0 → c ≠ 0 →
 31723          ∀ a : ℝ, a ≠ 0 → ∃ r : ℝ, r ≠ 0 ∧ alphaIdentity L m c r = a) :=
 31724    ⟨fun S E hE H => emergence_master_full_triad S E hE H,
 31725     fun P h => the_lift_fires_on_the_aperiodic_tower P h,
 31726     fun P I A hA => the_expectation_is_unique I (aperiodicExpectationInput P) A hA,
 31727     fun P t => aperiodic_expectation_commutes_with_modular_flow P t,
 31728     fun P p hp i j => the_lift_fires_on_the_aperiodic_tower P (swapHorizon P p hp i j),
 31729     fun b eta clock heta hB => state_clock_dichotomy b eta clock heta hB,
 31730     fun hL hm hc => the_form_does_not_fix_the_value hL hm hc⟩
 31731  
 31732  /-- [KERNEL] ★ a pedra v329 `the_lift_on_the_aperiodic_tower_is_still_conditional` esta
 31733      SUPERADA AO LADO (nao apagada): o antecedente que ela deixava como hipotese e agora
 31734      termo — para todo perfil existe habitante do contrato. -/
 31735  theorem the_aperiodic_antecedent_is_now_a_term (P : SiteProfile) :
 31736      ∃ I : ExpectationInput P, ∀ h : TowerHorizon P, ∀ A ∈ theFactorObject P,
 31737        adT h (I.E A) = I.E (adT h A) :=
 31738    ⟨aperiodicExpectationInput P, fun h => the_lift_fires_on_the_aperiodic_tower P h⟩
 31739  
 31740  end
 31741  
 31742  end TGLExt
 31743  ''',
 31744      # ===== v331: ENTREGAS 046..054 DA BANCADA CHATGPT (07/09/2026) — 43 pedras =====
 31745      # 046: ESPERANCA APERIODICA para TODO perfil (Cesaro do fluxo modular) — o levantamento do Lema 3 dispara em toda
 31746      # torre; 047: E e linear, CP, normal, contracao GNS; 048: obstrucoes (Borchers transportado; periodo x localizacao);
 31747      # 049-050: subespaco padrao CONTINUO em L^2 (S_c = J T_c, Delta_c = T_c^2 = T_2c, resolvente); 051: balanco optico
 31748      # finito (E >= 0); 052-054: setor horizontal, polarizador covariante (contraexemplo da unicidade da area) e custo
 31749      # modular. [INPUT]: calibracao por Omega. [OPEN]: H3, area fisica/escala, regiao-algebra, BW, reconstrucao geral.
 31750      # Auditoria: hashes 100%; 9/9 auditores; recompilacao independente 43/43 trio; guarda; ORDEM_008 cumprida.
 31751      "TGLExt/AperiodicPhaseAverage.lean":
 31752  r'''-- ---------------------------------------------------------------------
 31753  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 31754  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 31755  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 31756  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 31757  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 31758  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 31759  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 31760  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 31761  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 31762  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 31763  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 31764  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 31765  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 31766  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 31767  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 31768  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 31769  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 31770  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 31771  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 31772  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 31773  --     da area (9/10 vs 1377/1250 no 2o par).
 31774  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 31775  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 31776  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 31777  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 31778  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
````
