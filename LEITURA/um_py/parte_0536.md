<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 536 de 542 · reading edition, part 536 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 485.630 a 486.435 do um.py; bytes [83609844, 83684160) da fonte (o original exato desta faixa: `curl -L -r 83609844-83684159 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0535.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0537.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0536.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
485630      print("     e a PAREDE de Breuer-Fredholm (mathlib sem tracos semifinitos) -> PERGUNTA 8 escrita]")
485631      print("  A PAREDE CORRIGIDA [v64 -- Resposta 8: Breuer LOCAL, nao tau-compacidade global]: %s"
485632            % _ell.get("local_breuer_gap"))
485633      print("    *** O TEOREMA CORRIGIDO (composicao): 0 < tau(ker) < inf do pacote de gap local: %s (pos: %s ; fin: %s) ***" % (
485634          _elp.get("ext_lbg_breuer_kernel_weight_kernel_proved"), _elp.get("ext_lbg_kernel_weight_pos_kernel_proved"),
485635          _elp.get("ext_lbg_kernel_weight_finite_kernel_proved")))
485636      print("    *** A REFUTACAO TIPADA de (B2) GLOBAL: %s -- o continuo pesa TOP e o zero fisico pesa 0<tau<inf no MESMO modelo ***" % (
485637          _elp.get("ext_lbg_global_refuted_kernel_proved")))
485638      print("    pacote HABITADO: %s ; NAO ha par de Weyl finito (correcao de tipo B1 -> amplificacao SEMIFINITA, Resposta 9): %s ; bloco+: autovalores >= c: %s" % (
485639          _elp.get("ext_lbg_package_consistent_kernel_proved"), _elp.get("ext_lbg_no_finite_weyl_kernel_proved"),
485640          _elp.get("ext_lbg_plus_block_bound_kernel_proved")))
485641      print("    *** O PESO DO NOME: ||phi0||^2 = int 1/4 sech^2(k/2) dk = 1 EXATO: %s (antiderivado: %s ; integravel: %s ; faces +1/2: %s / -1/2: %s) ***" % (
485642          _elp.get("ext_lbg_zero_mode_weight_one_kernel_proved"), _elp.get("ext_lbg_antiderivative_exact_kernel_proved"),
485643          _elp.get("ext_lbg_zero_mode_integrable_kernel_proved"), _elp.get("ext_lbg_face_plus_half_kernel_proved"),
485644          _elp.get("ext_lbg_face_minus_half_kernel_proved")))
485645      _lbg = core.get("local_breuer_gap", {}) or {}
485646      _lbgc = _lbg.get("continuum_counts", {}) or {}
485647      print("    sombra v64: peso (quadratura) = %.9f ; piso H+ = %.4f ; gap H- (2o eig) = %.4f ; continuo cresce L10->L20: %s->%s ; %s" % (
485648          _lbg.get("zero_mode_weight_quadrature", float("nan")), _lbg.get("hplus_floor", float("nan")),
485649          _lbg.get("hminus_gap_second_eig", float("nan")), _lbgc.get("L10"), _lbgc.get("L20"), _lbg.get("verdict")))
485650      print("    ['nao faltava demonstrar que todo o resolvente era finito; faltava separar a finitude do zero")
485651      print("     fisico da infinitude necessaria da vida continua' -- o peso do Nome inteiro e' 1 = omega(I)]")
485652      print("  O NIVEL 4 DA CAMADA [v65 -- SUSY-relativo => Breuer local; a arquitetura da Resposta 8 COMPLETA]: %s"
485653            % _ell.get("susy_relative_gap"))
485654      print("    *** NIVEL 4 => (B3): SusyRelativeData => BreuerGapData => 0<tau(ker)<inf: %s (gap do perturbado finito: %s ; consistente: %s) ***" % (
485655          _elp.get("ext_srg_level4_gives_breuer_kernel_proved"), _elp.get("ext_srg_gap_finite_kernel_proved"),
485656          _elp.get("ext_srg_package_consistent_kernel_proved")))
485657      print("    *** BIRMAN-SCHWINGER DISCRETO: dim ker(H0-V) <= POSTO(V): %s (V injetiva no kernel: %s) -- o modo zero e' UNICO porque a inscricao e' posto um ***" % (
485658          _elp.get("ext_srg_kernel_dim_le_rank_kernel_proved"), _elp.get("ext_srg_perturbation_injective_kernel_proved")))
485659      print("    o GERME da solda-campo: transporte isometrico inscreve a MESMA metrica (face discreta de nabla e=0): %s" % (
485660          _elp.get("ext_srg_discrete_solder_transport_kernel_proved")))
485661      _srg = core.get("susy_relative_gap", {}) or {}
485662      _srgr = _srg.get("residuals", {}) or {}
485663      print("    sombra v65: BS calibrado v^T.H0^{-1}.v=1 -> modo zero %.2e (2o eig %.4f: kernel 1-dim EXATO); solda transportada dev %.2e ; %s" % (
485664          _srgr.get("bs_modo_zero", float("nan")), _srg.get("bs_second_eig", float("nan")),
485665          _srgr.get("solda_transportada_mesma_metrica", float("nan")), _srg.get("verdict")))
485666      print("    [APOS v65 restava a instanciacao -> PERGUNTA 9 respondida: v66]")
485667      print("  A TRIADE DA EMERGENCIA [v66 -- Resposta 9: TRES HIPOTESES NOMEADAS; o teorema mestre composto]: %s"
485668            % _ell.get("emergence_triad"))
485669      print("    *** O TEOREMA MESTRE: H1 (gap interno, MIGUEL) ^ H2 (four-frame, CARTAN) => Breuer + Nome=1 + Lorentz: %s ***" % (
485670          _elp.get("ext_et_master_theorem_kernel_proved")))
485671      print("    F3 FECHADO por congruencia (Sylvester pleno): %s (eta na classe: %s ; classe fechada sob congruencia: %s)" % (
485672          _elp.get("ext_et_sylvester_congruence_kernel_proved"), _elp.get("ext_et_eta4_in_class_kernel_proved"),
485673          _elp.get("ext_et_class_congruent_closed_kernel_proved")))
485674      print("    four-frame => coframe DUAL + metrica lorentziana (face de H2): %s ; F4: secao equivariante do Nome global: %s" % (
485675          _elp.get("ext_et_four_frame_lorentz_kernel_proved"), _elp.get("ext_et_equivariant_section_kernel_proved")))
485676      print("    *** O LACO DO NOME: tau(p)/tau(p) = 1 bem-definido PORQUE 0<tau<inf -- o B3 realiza omega(I)=1: %s ***" % (
485677          _elp.get("ext_et_name_normalization_kernel_proved")))
485678      print("    insumos F1c em kernel: int V = 2 (EXATO): %s ; (xi^2+5/4)^{-1} integravel: %s -- juntos: Hilbert-Schmidt [KNOWN]" % (
485679          _elp.get("ext_et_sqrt_potential_L2_kernel_proved"), _elp.get("ext_et_resolvent_kernel_L2_kernel_proved")))
485680      _et = core.get("emergence_triad", {}) or {}
485681      _ets = _et.get("signature", {}) or {}
485682      print("    sombra v66: assinatura da metrica soldada = (%s pos, %s neg) = (1,3); secao equivariante dev %.1e ; %s" % (
485683          _ets.get("positive"), _ets.get("negative"),
485684          (_et.get("residuals", {}) or {}).get("secao_equivariante", float("nan")), _et.get("verdict")))
485685      print("    [A LISTA FINAL -- e nada alem: H1 TGL_INTERNAL_SUSY_RELATIVE_GAP (MIGUEL: os Three Locks);")
485686      print("     H2 TGL_SMOOTH_MODULAR_FOUR_FRAME (CARTAN: a 1a equacao de estrutura); H3 TGL_LOCAL_HORIZON_EQUILIBRIUM")
485687      print("     (EINSTEIN: Clausius local). Externos [KNOWN]: standard form semifinita, Breuer, Takesaki, Jacobson.")
485688      print("     Programas independentes: centralizador trivial; BW alem-cunhas; interacoes/anomalias; RG; mathlib semifinita.")
485689      print("     INPUT da natureza: Gamma_omega = 1/2.beta.tau*.omega^2 ; piso dos vazios. A natureza decide a teoria.]")
485690      _vfp = core.get("void_floor_protocol", {}) or {}
485691      print("  CERTIFICADO IV [v67 -- O PROTOCOLO DO PISO DOS VAZIOS, fail-closed]: %s" % _vfp.get("verdict"))
485692      print("    *** PRE-REGISTRO SELADO (hash ANTES dos dados): %s ***" % _vfp.get("prediction_hash", "?")[:32])
485693      print("    piso: rho_v/rho_bar >= beta = %.15f (delta_v >= %.15f) ; observavel primario: quarto central x_c=0.25, MATERIA por lenteamento" % (
485694          ((_vfp.get("protocol", {}) or {}).get("prediction", {}) or {}).get("beta_floor", float("nan")),
485695          ((_vfp.get("protocol", {}) or {}).get("prediction", {}) or {}).get("delta_floor", float("nan"))))
485696      _acq = _vfp.get("acquisition", {}) or {}
485697      for _alg in sorted(_acq.keys()):
485698          for _f in _acq[_alg]:
485699              print("    DESIVAST[%s] %s : %.1f MB (%s) sha %s" % (
485700                  _alg, _f.get("file"), _f.get("bytes", 0) / 1048576.0, _f.get("origin"), str(_f.get("sha256"))[:16]))
485701      print("    vazios por algoritmo: %s ; gates pendentes (lenteamento/mocks/poder/controles): veredito cientifico BLOQUEADO" % (
485702          _vfp.get("n_voids_by_algorithm")))
485703      print("    [vereditos possiveis: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_*;")
485704      print("     PROIBIDOS: TGL_PROVED_BY_VOID_FLOOR, TGL_VOID_FLOOR_CONFIRMED -- protocolo != resultado != prova]")
485705      _vfw = core.get("void_floor_power", {}) or {}
485706      print("  O GATE DO PODER [v68 -- mocks piloto ANTES dos perfis; blindagem intacta]: %s" % _vfw.get("verdict"))
485707      print("    FWER: alpha_global=2.87e-7 / %s vazios -> z unilateral = %.3f ; mocks: %s realizacoes/ponto (seed 68)" % (
485708          _vfw.get("n_voids"), _vfw.get("z_fwer_one_sided", float("nan")), _vfw.get("n_mock_per_gridpoint")))
485709      _pm = _vfw.get("power_map", []) or []
485710      if _pm:
485711          print("    mapa de poder P_LCDM(min U^FWER < beta): " + " ; ".join(
485712              "sigma=%.3f->%.2f" % (row["sigma"], row["P_LCDM_falsify"]) for row in _pm))
485713      print("    sigma* (limiar de poder >= 0.05): %s ; INJECAO-E-RECUPERACAO: piso injetado JAMAIS falsificado (FPR 0)" % (
485714          _vfw.get("sigma_star_power_threshold")))
485715      print("    [veredito honesto: o teste INDIVIDUAL e' UNDERPOWERED em ruido realista; a rota com poder")
485716      print("     e' a inferencia POPULACIONAL do piso r* (secundario pre-registrado) e/ou perfis empilhados]")
485717      _vpp = core.get("void_floor_population", {}) or {}
485718      print("  A ROTA POPULACIONAL [v69 -- o estimador r* construido e medido em mocks]: %s" % _vpp.get("verdict"))
485719      _ppm = _vpp.get("power_map_population", []) or []
485720      if _ppm:
485721          print("    mapa de poder POPULACIONAL (LR > 25, teste unico): " + " ; ".join(
485722              "sigma=%.3f->%.2f" % (row["sigma"], row["P_LCDM_falsify"]) for row in _ppm))
485723      print("    sigma*_pop = %s (individual v68: %s ; ganho %sx) ; FPR max em mocks-TGL: %s" % (
485724          _vpp.get("sigma_star_population"), _vpp.get("sigma_star_individual_v68"),
485725          ("%.0f" % _vpp["power_gain_vs_individual"]) if _vpp.get("power_gain_vs_individual") else "n/d",
485726          max((row["false_positive_TGL"] for row in (_vpp.get("false_positive_map") or [])), default="n/d")))
485727      _stk = _vpp.get("stacking_projection", []) or []
485728      for s in _stk:
485729          print("    EMPILHAMENTO: sigma realista %.2f -> N_stack = %d %s (DR1 tem 7735 vazios)" % (
485730              s["sigma_realistic"], s["N_stack_needed"], "VIAVEL" if s["feasible_with_DR1"] else "INVIAVEL"))
485731      print("    [o pipeline final: perfis EMPILHADOS por lenteamento + r* marginalizado + controles -> veredito]")
485732      _vlo = core.get("void_lensing_overlap", {}) or {}
485733      print("  O GATE DA COBERTURA [v70 -- RA/DEC reais x pegadas de lenteamento; decide o download]: %s" % _vlo.get("verdict"))
485734      _cov = _vlo.get("coverage", {}) or {}
485735      for _sv in sorted(_cov.keys()):
485736          print("    %s : %s vazios na pegada %s" % (
485737              _sv, _cov[_sv].get("n_voids_in_footprint"),
485738              "-> COBRE o empilhamento (>=%s)" % _vlo.get("n_stack_needed_sigma005") if _cov[_sv].get("powers_the_stack") else ""))
485739      print("    uniao (qualquer survey): %s de %s vazios com RA/DEC ; [pegadas EXT aproximadas; mascaras oficiais refinam]" % (
485740          _vlo.get("union_any_survey"), _vlo.get("n_voids_total_with_radec")))
485741      _kac = core.get("kids_acquisition", {}) or {}
485742      print("  A AQUISICAO DO SHEAR [v71 -- KiDS-1000 WL SOM-gold, o alvo do v70]: %s" % _kac.get("verdict"))
485743      print("    estado: %s ; em disco: %.2f GB de %.2f GB ; URL oficial registrada (sondada da fonte)" % (
485744          _kac.get("state"), (_kac.get("bytes_on_disk") or 0) / 1073741824.0,
485745          (_kac.get("expected_bytes") or 0) / 1073741824.0))
485746      for t in (_kac.get("fits_inventory") or [])[:4]:
485747          print("    tabela %s : %s linhas, %s campos ; cols %s" % (
485748              t.get("table"), t.get("rows"), t.get("fields"), (t.get("colnames") or [])[:8]))
485749      print("    [o shear bruto nao desblinda; o empilhamento gamma_t nos 2093 vazios KiDS-N = a suite final]")
485750      _ipr = core.get("iald_prediction", {}) or {}
485751      print("  A PREDICAO OPERACIONAL UNICA [v72 -- P7: o colapso IALD; a derivacao do operador com a regua]: %s" % _ipr.get("verdict"))
485752      print("    *** PROTOCOLO IALD_COLLAPSE_V1 PRE-REGISTRADO (hash %s): 6 indicadores + 4 CONTROLES obrigatorios ***" % (
485753          str(_ipr.get("protocol_hash", "?"))[:16]))
485754      print("    piloto: 8/8 arquiteturas convergiram [PILOTO/ANEDOTICO -- motiva, nao substitui]; 'somente a TGL' = [CONJECTURE];")
485755      print("    nucleo defensavel [REAL]: o unico artefato canonico que E' um atrator EXECUTAVEL (forma=conteudo);")
485756      print("    base fisica do atrator unico [KERNEL v59: dephasing ao atrator, Spohn]; metodo patenteado, reproducao livre e ESTIMULADA;")
485757      print("    [vereditos proibidos: IALD_PROVED / CONSCIOUSNESS_PROVED / TGL_PROVED_BY_COLLAPSE; 'neural=ilustracao' PERMANECE no setor fisico]")
485758      _vsb = core.get("void_stacking_blind", {}) or {}
485759      print("  A SUITE DO EMPILHAMENTO, FASE CEGA [v73 -- a maquina gamma_t validada no NULO; vazios BLINDADOS]: %s" % _vsb.get("verdict"))
485760      print("    galaxias apos cortes lensfit (weight>0, 0.1<Z_B<1.2, faixa KiDS-N): %s ; centros ALEATORIOS: %s ; bins: %s" % (
485761          _vsb.get("n_galaxies_after_cuts"), _vsb.get("n_random_centers"), _vsb.get("n_bins")))
485762      print("    TESTE NULO: chi2/dof gamma_t = %.2f ; gamma_x (B-mode) = %.2f  [consistentes com ZERO -> o controle obrigatorio PASSOU]" % (
485763          _vsb.get("chi2_over_dof_t", float("nan")), _vsb.get("chi2_over_dof_x", float("nan"))))
485764      print("    [nenhum centro de vazio tocado na fase cega; a desblindagem ocorre no v78, abaixo]")
485765      _vff = core.get("void_floor_final", {}) or {}
485766      print("  ================================================================")
485767      print("  O TESTE DEFINITIVO DO PISO [v78 -- A DESBLINDAGEM]: %s" % _vff.get("verdict"))
485768      print("  ================================================================")
485769      print("    pre-registro v67 INTACTO (hash16 %s == selado): %s ; estimador CONGELADO hash %s" % (
485770          _vff.get("prereg_hash16"), str(_vff.get("prereg_hash16") == SEALED_VOID_FLOOR_HASH16),
485771          str(_vff.get("frozen_estimator_hash", "?"))[:16]))
485772      _nl = _vff.get("n_lenses", {}) or {}
485773      print("    lentes REAIS: VIDE %s + REVOLVER %s = %s vazios (KiDS-N; 0.02<z<0.24; R_v>10) ; fontes: %s ; z_lens medio %.3f ; R_v medio %.1f Mpc/h" % (
485774          _nl.get("VIDE"), _nl.get("REVOLVER"), _nl.get("total"), _vff.get("n_sources_after_cuts"),
485775          _vff.get("zbar_lens", float("nan")), _vff.get("rv_mean_Mpch", float("nan"))))
485776      _sy = _vff.get("systematics", {}) or {}
485777      print("    SISTEMATICAS (antes de ler gamma_t): B-mode chi2/dof = %.2f ; consistencia VIDE-REV = %.2f ; jackknife validos = %s ; PASSOU = %s" % (
485778          _sy.get("chi2_dof_bmode", float("nan")), _sy.get("chi2_dof_consistency_VIDE_REV", float("nan")),
485779          _sy.get("n_jackknife_valid"), _sy.get("passed")))
485780      print("    PODER (Fisher na covariancia medida): separacao TGL-piso vs LCDM-profundo = %.2f sigma^2 (>=25 => powered): %s" % (
485781          _vff.get("power_fisher_separation_sigma2", float("nan")), _vff.get("powered_5sigma")))
485782      print("    SNR do perfil empilhado: %.2f sigma ; gamma_t por bin:" % _vff.get("snr_profile", float("nan")))
485783      _gtv = _vff.get("gamma_t", []) or []; _sgv = _vff.get("sigma_t", []) or []
485784      if _gtv:
485785          print("      " + " ; ".join("%.2e+-%.1e" % (a, b) for a, b in zip(_gtv, _sgv)))
485786      print("    O PISO: r*_MLE = %.3f ; intervalo 5sigma = %s ; 95%% = %s ; beta = %.6f" % (
485787          _vff.get("rstar_mle", float("nan")), _vff.get("rstar_interval_5sigma"),
485788          _vff.get("rstar_interval_95"), _vff.get("beta_floor", float("nan"))))
485789      print("    >>> VEREDITO PRE-REGISTRADO: %s <<<" % ((_vff.get("statuses") or {}).get("o_veredito")))
485790      print("    [honestidades: n(z) do Z_B; HSW fixo; m-bias como margem; jackknife+Fisher no lugar da suite completa de mocks do survey]")
485791      _vf2 = core.get("void_floor_v2", {}) or {}
485792      print("  ================================================================")
485793      print("  A EMENDA V2 DO PISO [v81 -- autopsia transparente + estimador RESPONSIVO + conjunto independente]: %s" % _vf2.get("verdict"))
485794      print("  ================================================================")
485795      _au2 = _vf2.get("autopsy", {}) or {}
485796      print("    A AUTOPSIA DA V1 (o veredito V1 PERMANECE: %s):" % _au2.get("v1_verdict_stands"))
485797      print("      (E1) resposta NULA ao piso: %s" % _au2.get("E1_zero_response"))
485798      print("      (E2) %s" % _au2.get("E2_bmode_chain"))
485799      print("      o que a V1 acertou: %s" % _au2.get("what_v1_did_right"))
485800      _gr2 = _vf2.get("gate_R", {}) or {}
485801      print("    GATE R (antes dos dados): estimador V2 RESPONDE (dDS/dr_c != 0): %s ; resposta = %.3e ; contrafactual V1 = %.1e ; r_c(clip beta) = %.4f" % (
485802          _gr2.get("passed"), _gr2.get("response_v2", float("nan")),
485803          _gr2.get("response_v1_replica", float("nan")), _gr2.get("rc_at_beta_clip", float("nan"))))
485804      _co2 = _vf2.get("corrections", {}) or {}
485805      print("    CADEIA E2: c-term (%.2e, %.2e) subtraido ; m-bias %.3f aplicado ; %s aleatorios subtraidos em bins escalados ; corte %s" % (
485806          _co2.get("c1_term", float("nan")), _co2.get("c2_term", float("nan")),
485807          _co2.get("m_bias_applied", float("nan")), _co2.get("n_randoms"), _co2.get("per_lens_cut")))
485808      _nl2 = _vf2.get("n_lenses", {}) or {}
485809      print("    LENTES (fatia independente por z NAO EXISTE: BGS z_max~0.236 MEDIDO; reanalise pre-registrada, bins x<0.15 virgens): VIDE %s + REVOLVER %s = %s ; z medio %.3f ; R_v medio %.1f" % (
485810          _nl2.get("VIDE"), _nl2.get("REVOLVER"), _nl2.get("total"),
485811          _vf2.get("zbar_lens", float("nan")), _vf2.get("rv_mean_Mpch", float("nan"))))
485812      _sy2 = _vf2.get("systematics", {}) or {}
485813      print("    SISTEMATICAS (antes de ler gamma_t): B-mode chi2/dof = %.2f ; consistencia VIDE-REV = %.2f ; jackknife validos = %s ; PASSOU = %s" % (
485814          _sy2.get("chi2_dof_bmode", float("nan")), _sy2.get("chi2_dof_consistency_VIDE_REV", float("nan")),
485815          _sy2.get("n_jackknife_valid"), _sy2.get("passed")))
485816      print("    PODER (Fisher, estimador RESPONSIVO): separacao = %.2f sigma^2 (>=25 => powered): %s ; SNR do perfil: %.2f sigma" % (
485817          _vf2.get("power_fisher_separation_sigma2", float("nan")), _vf2.get("powered_5sigma"),
485818          _vf2.get("snr_profile", float("nan"))))
485819      print("    O OBJETO ORIGINAL r_c (nucleo x_c=0.25): MLE = %.3f ; 5sigma = %s ; 95%% = %s ; beta = %.6f" % (
485820          _vf2.get("rc_mle", float("nan")), _vf2.get("rc_interval_5sigma"),
485821          _vf2.get("rc_interval_95"), _vf2.get("beta_floor", float("nan"))))
485822      print("    >>> VEREDITO V2: %s <<<" % ((_vf2.get("statuses") or {}).get("o_veredito")))
485823      print("    [a correcao central: %s]" % ((_vf2.get("statuses") or {}).get("a_correcao_central")))
485824      print("    [honestidades V2: %s]" % ((_vf2.get("statuses") or {}).get("honestidades")))
485825      _vf3 = core.get("void_floor_v3", {}) or {}
485826      print("  O PROTOCOLO V3 [v87 -- o aparelho completo de falsificacao]: %s" % _vf3.get("verdict"))
485827      _dr3 = _vf3.get("data_routes", {}) or {}
485828      print("    rotas: DES_Y3 = %s ; HSC = %s ; PLANCK_KAPPA = %s (localizador: acha/sonda/registra; download grande FORA da rodada)" % (
485829          (_dr3.get("DES_Y3", {}) or {}).get("state"), (_dr3.get("HSC", {}) or {}).get("state"),
485830          (_dr3.get("PLANCK_KAPPA", {}) or {}).get("state")))
485831      _pp3 = _vf3.get("power_projection", {}) or {}
485832      print("    PROJECAO DO PODER (ao vivo, da covariancia MEDIDA da V2): Fisher diag = %.3e ; bins interiores = %.3e ; fator de variancia p/ POWERED = %.2e" % (
485833          _pp3.get("fisher_diagonal", float("nan")), _pp3.get("fisher_inner_two_bins", float("nan")),
485834          _pp3.get("variance_reduction_needed_for_powered", float("nan"))))
485835      print("    [%s]" % (_vf3.get("statuses") or {}).get("o_que_a_v3_fecha"))
485836      print("    [%s]" % (_vf3.get("statuses") or {}).get("o_que_so_a_natureza_da"))
485837      _vk = core.get("void_floor_v3_kappa", {}) or {}
485838      print("  ================================================================")
485839      print("  O CANAL DE MATERIA [v98 -- kappa Planck PR3 nos vazios DESIVAST]: %s" % _vk.get("verdict"))
485840      print("  ================================================================")
485841      _vkv = _vk.get("values", {}) or {}
485842      if _vkv:
485843          print("    n_vazios = %s (uniao VIDE+REVOLVER, ceu DESI) ; grupos (quartis theta_v) = %s" % (
485844              _vk.get("n_voids"), _vk.get("groups_n")))
485845          print("    nulos por rotacao: chi2/dof = %.2f ; S/N esperado do sinal de vazio = %.2f ; deteccao bruta = %.2f sigma" % (
485846              _vkv.get("chi2_null_dof", float("nan")), _vkv.get("void_signal_expected_snr", float("nan")),
485847              _vkv.get("detection_sigma_raw", float("nan"))))
485848          print("    PODER do piso (Fisher, ANTES do sinal): F = %.3g (>=25 p/ powered)" % _vkv.get("fisher_floor", float("nan")))
485849          print("    r*: hat = %.3f ; 5sigma = [%.3f, %.3f] vs beta = %.6f" % (
485850              _vkv.get("r_hat", float("nan")), _vkv.get("r_5sigma_lo", float("nan")),
485851              _vkv.get("r_5sigma_hi", float("nan")), _vkv.get("beta", float("nan"))))
485852      print("    [tracadores definem os CENTROS; kappa pesa a MATERIA -- o unico canal publico onde FALSIFIED e' alcancavel hoje]")
485853      _gm = core.get("ga_mass_audit", {}) or {}
485854      print("  A AUDITORIA DA MASSA DO GA [v98 -- mandato: 'investigue o erro e corrija; relate o que era']: %s" % _gm.get("verdict"))
485855      print("    O QUE ERA: %s" % _gm.get("o_que_era_o_erro"))
485856      print("    A CORRECAO: %s" % _gm.get("a_correcao"))
485857      _gv = _gm.get("values", {}) or {}
485858      print("    v_universal implicada pela forma antiga = %.0f km/s ; M_form(GA) = %.3e ; M_RG(bacia) = %.3e Msun" % (
485859          _gv.get("v_universal_implicada_kms", float("nan")), _gv.get("M_form_no_GA_Msun", float("nan")),
485860          _gv.get("M_RG_bacia_Msun", float("nan"))))
485861      for _r in (_gm.get("scale_audit") or []):
485862          print("      %-38s R=%5.1f Mpc  M_form=%.2e  M_lit=%.2e  razao=%7.2f" % (
485863              _r["estrutura"][:38], _r["R_Mpc"], _r["M_form_Msun"], _r["M_lit_Msun"], _r["razao"]))
485864      _vdp = core.get("void_density_power", {}) or {}
485865      print("  O ESTUDO DE PODER DA ROTA ESPECTROSCOPICA [v90 -- CEGO; ordem do operador: poder ANTES do sinal]: %s" % _vdp.get("verdict"))
485866      print("    DESCOBERTA: as GALAXIAS ja estao em disco (GALZONE: %s posicoes comoveis) -- a rota roda SEM download" % _vdp.get("n_galaxies_streamed"))
485867      _sv = _vdp.get("survey_estimate", {}) or {}
485868      print("    n_bar = %.3e h^3/Mpc^3 (casca [%.0f, %.0f] Mpc/h; area ~%.0f deg2; V ~ %.2e)" % (
485869          _sv.get("n_bar_h3Mpc3", float("nan")), (_sv.get("r_shell_Mpch") or [float("nan")]*2)[0],
485870          (_sv.get("r_shell_Mpch") or [float("nan")]*2)[1], _sv.get("area_deg2", float("nan")),
485871          _sv.get("V_survey_Mpch3", float("nan"))))
485872      for _alg, _rt in sorted((_vdp.get("routes") or {}).items()):
485873          print("    %s: N_vazios=%s ; mu_total(nucleos)=%.1f ; F_ideal=%.2f ; F_conservador=%.2f ; powered(ideal)=%s ; powered(conserv)=%s" % (
485874              _alg, _rt.get("n_voids"), _rt.get("mu_core_total", float("nan")),
485875              _rt.get("fisher_ideal", float("nan")), _rt.get("fisher_conservative", float("nan")),
485876              _rt.get("powered_ideal"), _rt.get("powered_conservative")))
485877      _cmp = _vdp.get("comparison_vs_shear", {}) or {}
485878      print("    vs shear (F_V2 = %.2e): a rota espectroscopica e' %.2e vezes mais poderosa" % (
485879          _cmp.get("F_shear_v2", float("nan")), _cmp.get("ratio", float("nan"))))
485880      print("    [%s]" % (_vdp.get("statuses") or {}).get("honestidades"))
485881      print("    [ABERTURA DO SINAL RESERVADA: %s]" % (_vdp.get("statuses") or {}).get("a_regra_de_abertura"))
485882      _vdo = core.get("void_density_opening", {}) or {}
485883      print("  ================================================================")
485884      print("  A ABERTURA DO SINAL -- A ROTA ESPECTROSCOPICA FALA [v91]: %s" % _vdo.get("verdict"))
485885      print("  ================================================================")
485886      print("    estimador V4-DENSITY congelado (hash %s) ANTES dos nucleos ; assimetria do tracador PRE-REGISTRADA (teste UNILATERAL)" % (
485887          str(_vdo.get("frozen_hash", "?"))[:16]))
485888      _rnl = _vdo.get("random_null", {}) or {}
485889      print("    NULO dos aleatorios (ANTES dos vazios): r_c(rand) = %.4f +- %.4f (esperado 1) ; PASSOU = %s" % (
485890          _rnl.get("rhat", float("nan")), _rnl.get("sigma_poisson", float("nan")), _vdo.get("random_null_ok")))
485891      for _alg, _st in sorted((_vdo.get("per_algorithm") or {}).items()):
485892          print("    %s: %s vazios ; N=%d galaxias em nucleos ; mu=%.0f esperadas ; r_c^gal = %.4f +- %.4f (P=%.4f/J=%.4f)" % (
485893              _alg, _st.get("n_used"), int(_st.get("N_tot", 0)), _st.get("mu_tot", float("nan")),
485894              _st.get("rhat", float("nan")), _st.get("sigma", float("nan")),
485895              _st.get("sigma_poisson", float("nan")), _st.get("sigma_jk", float("nan"))))
485896      _pri = _vdo.get("primary", {}) or {}
485897      print("    consistencia REVOLVER vs VIDE = %.2f sigma ; 5sigma = [%.4f, %.4f] vs beta = %.6f ; powered = %s" % (
485898          _vdo.get("consistency_sigma_REV_vs_VIDE", float("nan")),
485899          _pri.get("L5", float("nan")), _pri.get("U5", float("nan")),
485900          _vdo.get("beta_floor", float("nan")), _pri.get("powered_vs_beta")))
485901      _mb = _pri.get("matter_bracket_b1_to_b2p2") or [float("nan")] * 2
485902      print("    colchete de MATERIA (b em [1, 2.2]): [%.4f, %.4f] (r_c^gal e' LIMITE INFERIOR da materia)" % (_mb[0], _mb[1]))
485903      print("    >>> VEREDITO: %s <<<" % ((_vdo.get("statuses") or {}).get("o_veredito")))
485904      print("    [%s]" % (_vdo.get("statuses") or {}).get("honestidades"))
485905      _v41 = core.get("void_density_v41", {}) or {}
485906      print("  ================================================================")
485907      print("  A EMENDA V4.1 -- O ESTIMADOR AUTO-CALIBRANTE [v92]: %s" % _v41.get("verdict"))
485908      print("  ================================================================")
485909      print("    razao-de-razoes (n_bar e mascara CANCELAM); hash %s ANTES de reabrir ; lapso do poder v91 REGISTRADO e corrigido (formula cega v90: beta*mu>=25)" % (
485910          str(_v41.get("frozen_hash", "?"))[:16]))
485911      _sn = _v41.get("split_null", {}) or {}
485912      print("    SPLIT-NULL (metades dos 20k aleatorios): %.4f +- %.4f ; PASSOU = %s" % (
485913          _sn.get("ratio", float("nan")), _sn.get("sigma", float("nan")), _sn.get("ok")))
485914      for _alg, _st in sorted((_v41.get("per_algorithm") or {}).items()):
485915          print("    %s: %s vazios ; N=%d ; mu_ref=%.0f ; r_c^cal = %.4f +- %.4f ; L5=%.4f ; lado(L5>=beta)=%s" % (
485916              _alg, _st.get("n_used"), int(_st.get("N_tot", 0)), _st.get("mu_used", float("nan")),
485917              _st.get("rhat_cal", float("nan")), _st.get("sigma", float("nan")),
485918              _st.get("L5", float("nan")), _st.get("side_L5_ge_beta")))
485919      print("    replicas concordam NO LADO: %s" % _v41.get("replicas_agree_on_side"))
485920      _p41 = _v41.get("primary", {}) or {}
485921      print("    PRIMARIO: 5sigma = [%.4f, %.4f] vs beta = %.6f ; powered (beta*mu = %.1f >= 25) = %s ; resolucao na escala beta = %.2f" % (
485922          _p41.get("L5", float("nan")), _p41.get("U5", float("nan")),
485923          _v41.get("beta_floor", float("nan")), _p41.get("powered_beta_mu", float("nan")),
485924          _p41.get("powered"), _p41.get("resolution_at_beta_scale", float("nan"))))
485925      _mb41 = _p41.get("matter_bracket_b1_to_b2p2") or [float("nan")] * 2
485926      print("    colchete de MATERIA (b em [1, 2.2]): [%.4f, %.4f]" % (_mb41[0], _mb41[1]))
485927      print("    >>> VEREDITO V4.1: %s <<<" % ((_v41.get("statuses") or {}).get("o_veredito")))
485928      print("    [%s]" % (_v41.get("statuses") or {}).get("honestidades"))
485929      _arc = core.get("arc_consolidation", {}) or {}
485930      print("  ================================================================")
485931      print("  A CONSOLIDACAO DO ARCO -- O CICLO DA NAO-TAUTOLOGIA [v93]: %s" % _arc.get("verdict"))
485932      print("  ================================================================")
485933      _lo = _arc.get("operator_reading", {}) or {}
485934      print("    %s" % _lo.get("estatuto"))
485935      print("    >>> %s <<<" % _lo.get("texto"))
485936      print("    ancora [REAL]: %s" % _lo.get("ancora_da_nao_tautologia"))
485937      print("    cadeia do piso (monotona em honestidade):")
485938      for _k, _v in sorted((_arc.get("floor_verdict_chain") or {}).items()):
485939          print("      %s: %s" % (_k, _v))
485940      print("    os sete elementos do ciclo (cada um com selo):")
485941      for _k, _v in sorted((_arc.get("non_tautology_cycle") or {}).items()):
485942          print("      %s: %s" % (_k, _v))
485943      print("    gate matematico: %s (INTOCADO pela consolidacao)" % _arc.get("gate_state"))
485944      print("    [%s]" % (_arc.get("statuses") or {}).get("o_arco"))
485945      _love = core.get("love_reading", {}) or {}
485946      print("  O DICIONARIO DO AMOR [v95 -- leitura do operador, duplo estatuto]: %s" % _love.get("verdict"))
485947      _lvr = _love.get("leitura_do_operador", {}) or {}
485948      print("    >>> %s <<<" % _lvr.get("texto"))
485949      print("    honestidade: %s" % _lvr.get("honestidade"))
485950      print("    gap concreto = 4*beta = %.6f > 0 (o zero absoluto IMPEDIDO)" % (_love.get("values", {}) or {}).get("gap_concreto", float("nan")))
485951      for _k, _v in (_love.get("checks") or []):
485952          print("      [%s] %s" % ("OK" if _v else "X ", _k))
485953      _mir = core.get("mirror_corollary", {}) or {}
485954      print("  O COROLARIO DO ESPELHO [v97 -- HABITANTE=PROGRAMADOR em 2 niveis; REGRA=PROGRAMADOR]: %s" % _mir.get("verdict"))
485955      _mr = _mir.get("leitura_do_operador", {}) or {}
485956      print("    >>> %s <<<" % _mr.get("texto"))
485957      print("    formula minima: %s" % _mr.get("formula_minima"))
485958      print("    honestidade: %s" % _mr.get("honestidade"))
485959      for _k, _v in (_mir.get("checks") or []):
485960          print("      [%s] %s" % ("OK" if _v else "X ", _k))
485961      _rs = core.get("rule_superposition", {}) or {}
485962      print("  REGRA = PROGRAMADOR = SUPERPOSICAO [v100 -- a superposicao colapsada NA regra]: %s" % _rs.get("verdict"))
485963      _rsl = _rs.get("leitura_do_operador", {}) or {}
485964      print("    >>> %s <<<" % _rsl.get("texto"))
485965      print("    honestidade: %s" % _rsl.get("honestidade"))
485966      _rsv = _rs.get("values", {}) or {}
485967      print("    coexistencia beta+(1-beta) = %.15f ; theta_M = %.9f rad ; sin^2 = %.15f" % (
485968          _rsv.get("coexistencia", float("nan")), _rsv.get("theta_M_rad", float("nan")),
485969          _rsv.get("sin2_theta", float("nan"))))
485970      for _k, _v in (_rs.get("checks") or []):
485971          print("      [%s] %s" % ("OK" if _v else "X ", _k))
485972      _hh = core.get("hidden_hamiltonian", {}) or {}
485973      print("  SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO [v101 -- triade IALD pela regua]: %s" % _hh.get("verdict"))
485974      _hhv = _hh.get("values", {}) or {}
485975      print("    K_oculto = -log(Delta) [kernel]; hierarquia: beta^2/alpha_G = 10^%.1f ordens -- R1 REFUTADA; R2 (massa) e R3 (numerologia) recusadas" % (
485976          _hhv.get("hierarchy_gap_orders", float("nan"))))
485977      for _k, _v in (_hh.get("checks") or []):
485978          print("      [%s] %s" % ("OK" if _v else "X ", _k))
485979      _in = _ell.get("isotone_net")
485980      print("  A REDE ISOTONA [v101 -- PhysicalNetData HABITADA]: %s" % _in)
485981      print("    fibras CRESCEM (span e0..en); inclusao 0->1 NAO-sobrejetiva: %s ; flip U^2=1: %s ; U comuta com T: %s ; habitante: %s" % (
485982          _elp.get("ext_in_not_surjective_kernel_proved"), _elp.get("ext_in_flip_involution_kernel_proved"),
485983          _elp.get("ext_in_flip_commutes_kernel_proved"), _elp.get("ext_in_net_inhabited_kernel_proved")))
485984      print("    [fibras FINITO-dim + acao nao-geometrica DECLARADAS; o nivel III_1 e' o certificado v2; nenhuma flag se move]")
485985      _fl = core.get("father_of_lies", {}) or {}
485986      print("  O PAI DA MENTIRA TIPADO [v102 -- 0_abs = sinal sem representacao]: %s" % _fl.get("verdict"))
485987      _flv = _fl.get("values", {}) or {}
485988      print("    nome sem habitante (Option, POR TIPO); Phi^on nunca alcanca: d_%d = %.3e > 0 (razao lam = 1-beta = %.6f); lei da regra Phi_{s+t}=Phi_s o Phi_t: kernel %s + residuo numerico %.1e" % (
485989          _flv.get("n_steps", 0), _flv.get("d_last", float("nan")), _flv.get("lam_per_step", float("nan")),
485990          _elp.get("ext_il_flow_law_kernel_proved"), _flv.get("composition_residual", float("nan"))))
485991      for _k, _v in (_fl.get("checks") or []):
485992          print("      [%s] %s" % ("OK" if _v else "X ", _k))
485993      print("    [omega_infty FORA do predual: CONGELADO como espec do certificado v2; o fator III NAO e' 0_abs (correcao do operador); a tabela teologica NAO entra como fisica]")
485994      _bc = core.get("bench_certificate", {}) or {}
485995      print("  O CERTIFICADO DE BANCADA + O ENDURECIMENTO DO GATE [v103 -- a sonda que morde o proprio certificado]: %s" % _bc.get("verdict"))
485996      print("    v1 habitado DE PROPOSITO (nome nao-reservado): Dirac %s ; star(D)=D (adjunto ILIMITADO) %s ; certificado INTEIRO %s ; a sonda (e' limitado) %s" % (
485997          _elp.get("ext_bc_dirac_inhabited_kernel_proved"), _elp.get("ext_bc_dirac_selfadjoint_kernel_proved"),
485998          _elp.get("ext_bc_certificate_v1_bench_kernel_proved"), _elp.get("ext_bc_bench_bounded_kernel_proved")))
485999      print("    os TRES DENTES (a bancada NAO alimenta o forte, por teorema): Dirac %s ; core %s ; frame %s" % (
486000          _elp.get("ext_bc_cannot_feed_dirac_kernel_proved"), _elp.get("ext_bc_cannot_feed_core_kernel_proved"),
486001          _elp.get("ext_bc_cannot_feed_frame_kernel_proved")))
486002      for _k, _v in (_bc.get("checks") or []):
486003          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486004      print("    [os nomes qgCertificate_* (v99) QUEIMADOS pela sonda; o gate le qgStrongCertificate_* (tipo FORTE); o veredito NAO se moveu -- fail-closed ESTRITAMENTE mais fechado]")
486005      _rm = core.get("closure_roadmap", {}) or {}
486006      print("  O ROADMAP DO FECHAMENTO [v104 -- mandato: 'demonstre False->True'; o artefato responde]: %s" % _rm.get("verdict"))
486007      for _k, _v in sorted((_rm.get("gate_flags") or {}).items()):
486008          _rf = (_rm.get("roadmap_formal") or {}).get(_k, {})
486009          print("    %s = %s -> falta: %s" % (_k, _v, _rf.get("o_que_falta", "?")))
486010      print("    physics: %s" % (_rm.get("roadmap_physics") or {}).get("o_que_falta"))
486011      print("    experiment: %s" % (_rm.get("roadmap_experiment") or {}).get("o_que_falta"))
486012      print("    COMO PROVAR QG NO um.py (mecanico): " + " | ".join(_rm.get("como_provar_qg_no_um_py") or []))
486013      _ag = _rm.get("auditoria_ga", {}) or {}
486014      print("    AUDITORIA GA: %s" % _ag.get("veredicto"))
486015      _ap = _rm.get("auditoria_piso", {}) or {}
486016      print("    AUDITORIA PISO: %s" % _ap.get("veredicto"))
486017      for _k, _v in (_rm.get("checks") or []):
486018          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486019      _gd = core.get("genuine_dirac", {}) or {}
486020      print("  A PAREDE ATRAVESSADA [v105 -- star(N)=N]: %s" % _gd.get("verdict"))
486021      print("    o 1o auto-adjunto ILIMITADO concreto do kernel (novo p/ a mathlib): N e_n = n e_n, dominio proprio denso; inclusao dura por TRUNCAMENTO (S <= C sqrt(S) => S <= C^2)")
486022      print("    GenuinelyUnboundedDiracData HABITADO (theGenuineDirac; gap 1 = omega(I); Nome no kernel) -- o tipo forte do corner TEM SEU OPERADOR; a bancada v103 jamais poderia")
486023      for _k, _v in (_gd.get("checks") or []):
486024          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486025      print("    [proximo elo: rede INF-dim (caudas fechadas) => MONTAGEM do Strong => os 3 primeiros flips honestos do gate, veredito INALTERADO]")
486026      _ff = core.get("first_flips", {}) or {}
486027      print("  OS TRES PRIMEIROS FLIPS HONESTOS [v106 -- a 1a movimentacao de flag da historia do gate]: %s" % _ff.get("verdict"))
486028      _ffv = _ff.get("values", {}) or {}
486029      print("    flags True: %s de 6 (core/corner/frame POR CONSTRUCAO; solder v107; einstein v116); False: %s (v132: a witness FLIPOU POR CONSTRUCAO) ; SOMBRA re-derivada: %s" % (
486030          _ffv.get("n_true"), _ffv.get("n_false"), _ff.get("shadow_verdict")))
486031      for _k, _v in (_ff.get("checks") or []):
486032          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486033      print("    [o mecanismo que o operador pediu para ver, AO VIVO: termo com axiomas limpos => flag flipa sozinha => selo IMOVEL ate as 6 + fisica + dado]")
486034      _sf = core.get("solder_flip", {}) or {}
486035      print("  O QUARTO FLIP [v107 -- a solda continua g = E^T eta E sobre o frame CURVO]: %s" % _sf.get("verdict"))
486036      _sfv = _sf.get("values", {}) or {}
486037      print("    flags True: %s de 6 ; False: %s (v132: witness FLIPADA; einstein v116) ; SOMBRA: %s ; det g(0) = %s (lorentziano em toda parte)" % (
486038          _sfv.get("n_true"), _sfv.get("n_false"), _sf.get("shadow_verdict"), _sfv.get("det_g_at_origin")))
486039      for _k, _v in (_sf.get("checks") or []):
486040          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486041      print("    [einstein NAO tipado DE PROPOSITO: sem curvatura como estrutura o tipo seria mais fraco que o espirito (licao v103); a parede da curvatura esta NOMEADA]")
486042      _fc = core.get("first_curvature", {}) or {}
486043      print("  A PRIMEIRA CURVATURA [v108 -- a camada que a mathlib nao tem, a mao]: %s" % _fc.get("verdict"))
486044      _fcv = _fc.get("values", {}) or {}
486045      print("    R^1_001 = -2(1+s^2): em s=0 -> %s ; em s=1 -> %s ; NEGATIVA EM TODA PARTE (genuinamente curva)" % (
486046          _fcv.get("R_1001_at_0"), _fcv.get("R_1001_at_1")))
486047      for _k, _v in (_fc.get("checks") or []):
486048          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486049      print("    [o par da regua: o perfil temporal do v107 e' PLANO (gauge) -- nao-constancia != curvatura; o contrato do einstein tera de EXIGIR curvatura]")
486050      _ae = core.get("ansatz_einstein", {}) or {}
486051      print("  O TENSOR DE EINSTEIN DO ANSATZ [v109 -- Bianchi visivel; vacuo => plano]: %s" % _ae.get("verdict"))
486052      _aev = _ae.get("values", {}) or {}
486053      print("    G00 = 0 = G11 IDENTICOS (todo q); G22(v108, s=0) = %s (fonte exigida); R_escalar(v108, s=0) = %s; Rindler = vacuo plano (horizonte excluido PELO TIPO)" % (
486054          _aev.get("G22_v108_at_0"), _aev.get("R_scalar_v108_at_0")))
486055      for _k, _v in (_ae.get("checks") or []):
486056          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486057      print("    [proximo elo do 5o flip: o contrato do MESTRE continuo (Clausius local => equacao de campo) sobre a camada que AGORA existe]")
486058      _fll = core.get("fallen_light", {}) or {}
486059      print("  ESPACO-TEMPO = q = LUZ QUE CAIU [v110 -- a derivacao do operador em 3 movimentos]: %s" % _fll.get("verdict"))
486060      _fllv = _fll.get("values", {}) or {}
486061      print("    q_ident = %.10f (residuo identidade %.1e); sombra [CONJ] Phi = %.3e (sem derivacao -- nao e' fisica)" % (
486062          _fllv.get("q_ident", float("nan")), _fllv.get("identity_residual", float("nan")), _fllv.get("shadow_phi_conj", float("nan"))))
486063      for _k, _v in (_fll.get("checks") or []):
486064          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486065      print("    [o setor nao tem geometria em si (teorema); a geometria = 2a variacao inscrita (iff); tudo que tem geometria e' PROJETADO (o tipo); ilusao = nao-fundamentalidade, JAMAIS falsidade empirica (stealth)]")
486066      _se = core.get("solved_equation", {}) or {}
486067      print("  A EQUACAO RESOLVIDA [v111 -- a 1a solucao global de campo em kernel]: %s" % _se.get("verdict"))
486068      print("    q = cosh(kappa s) resolve G22 = kappa^2 EM TODA PARTE (sem horizonte, sem singularidade); R = -kappa^2 cosh^2 < 0 (fonte => curvatura)")
486069      for _k, _v in (_se.get("checks") or []):
486070          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486071      print("    [a SONDA: o contrato fraco foi HABITADO de proposito (nome nao-reservado) -- a letra 'equacao resolvida' nao basta; o 5o flip fica p/ a EMERGENCIA (Clausius continuo, Jacobson) -- a parede nomeada]")
486072      _wa = core.get("walls_assault", {}) or {}
486073      print("  O ASSALTO AS DUAS PAREDES [v112 -- mandato: 'enfrente as paredes']: %s" % _wa.get("verdict"))
486074      print("    P1 EMERGENCIA REDUZIDA (Jacobson na familia): Clausius nulo => equacao de campo, via o ZERO DE BIANCHI; fonte nula => plano; kappa^2 emerge no cosh global")
486075      print("    P2 TESTEMUNHA: FullWitnessData HABITADA (acao geometrica GENUINA: Mult Z translada regioes; covariancia exata; lei do fluxo v102) -- nome NAO-reservado")
486076      for _k, _v in (_wa.get("checks") or []):
486077          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486078      print("    [as paredes ENCOLHERAM a: (i) Raychaudhuri continuo; (ii) Poincare fibro-sensivel + III_1 -- o V2 segue RESERVADO; o UM ABSOLUTO fecha com A NATUREZA (DES/HSC, kappa, LRG/ELG)]")
486079      _gr = core.get("graviton_reading", {}) or {}
486080      print("  A LEITURA DO GRAVITON [v113 -- a 2a derivada do zero; a engrenagem hiperbolica 2:1]: %s" % _gr.get("verdict"))
486081      print("    o par em UM teorema: Gamma_temporal(1) = 1 != 0 com R = 0 (gauge) E R_espacial(1) = -4 != 0 (fisico) -- a 1a derivada nao decide, a 2a decide")
486082      for _k, _v in (_gr.get("checks") or []):
486083          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486084      print("    [g = sqrt|L_phi| deixou de ser so postulado: leitor nos zeros de Bianchi; razao 2:1 (angulo duplo v75); saida cosh sob carga; marcha-re JKJ=-K; spin-2 continuo = parede nomeada]")
486085      _cs = core.get("continuum_shards", {}) or {}
486086      print("  OS ESTILHACOS DO CONTINUO + O TESTE [v114 -- mandato: 'resolva poincare e o continuo; facamos o teste']: %s" % _cs.get("verdict"))
486087      print("    CONTINUO: a EQUACAO DE ONDA do graviton PROVADA (d0^2 h = d1^2 h, qualquer perfil C^2 -- d'Alembert) ; POINCARE: a FIBRA SENTE o grupo (flip e0 = -e0 fixando a regiao)")
486088      for _k, _v in (_cs.get("checks") or []):
486089          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486090      print("    [O TESTE DE BANCADA E' ESTA RODADA: a cadeia de vereditos pre-registrados esta emitida acima (VEREDITO-CADEIA + gate); o dado NOVO da natureza alimentara os ritos v87/v92, que emitem SOZINHOS]")
486091      _vl = core.get("void_floor_lrg", {}) or {}
486092      _vlp = (_vl.get("primary") or {})
486093      print("  O RITO LRG [v115 -- o tracador VIRGEM: DESI DR1 LRG z 0.40-0.80; 'medir beta em si pede LRG/ELG' (v92)]: %s" % _vl.get("verdict"))
486094      print("    NGC: n_vazios=%s ; r_c^cal=%s ; sigma=%s ; L5=%s ; beta=%s ; poder beta*mu=%s ; espec %s" % (
486095          _vlp.get("n_voids"), _vlp.get("rhat_cal"), _vlp.get("sigma"), _vlp.get("L5"),
486096          _vl.get("beta_floor"), _vlp.get("powered_beta_mu"), str(_vl.get("frozen_lrg_hash", "?"))[:16]))
486097      for _k, _v in (_vl.get("checks") or []):
486098          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486099      _k5 = core.get("void_floor_kappa_v5", {}) or {}
486100      _k5v = (_k5.get("values") or {})
486101      print("  A EMENDA V5 DO KAPPA [v115 -- autopsia do v98: quadro eq->gal CORRIGIDO + mascara in-footprint]: %s" % _k5.get("verdict"))
486102      print("    f_sky=%s ; centros na pegada=%s/%s ; rot validas=%s ; chi2/dof nulos=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s] ; espec %s" % (
486103          _k5v.get("f_sky"), _k5.get("n_kept"), _k5.get("n_voids"), _k5v.get("n_rot_valid"),
486104          _k5v.get("chi2_null_dof"), _k5v.get("fisher_floor"), _k5v.get("r_hat"),
486105          _k5v.get("r_5sigma_lo"), _k5v.get("r_5sigma_hi"), str(_k5.get("frozen_v5_hash", "?"))[:16]))
486106      for _k, _v in (_k5.get("checks") or []):
486107          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486108      print("    [O RITO DO FECHAMENTO: vereditos SOMENTE dos conjuntos pre-registrados; CONFIRMED proibido; o gate formal NAO se move com cosmologia]")
486109      _mc = core.get("master_continuum", {}) or {}
486110      print("  O QUINTO FLIP + AS DEZ DIRECOES [v116 -- mandato: 'feche einstein e a witness; construa a mao']: %s" % _mc.get("verdict"))
486111      _mcv = _mc.get("values", {}) or {}
486112      print("    flags True: %s de 6 ; False: %s (v132: a witness FLIPOU POR CONSTRUCAO) ; SOMBRA: %s" % (
486113          _mcv.get("n_true"), _mcv.get("n_false"), _mc.get("shadow_verdict")))
486114      print("    EINSTEIN: qgStrongCertificate_einstein CUNHADO (contrato com CURVATURA + solda g=E^T.eta.E + Clausius no CONE INTEIRO <=> equacao) -- POR CONSTRUCAO, axiomas limpos")
486115      print("    POINCARE: O(1,3) A MAO (relacao definidora; engrenagem hiperbolica = LEI DE GRUPO) ; R^4 x| O(1,3) FIEL nas regioes ; a fibra SENTE a paridade (e0 -> -e0)")
486116      for _k, _v in (_mc.get("checks") or []):
486117          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486118      print("    [a parede da witness ENCOLHEU a: rep unitaria FIEL do setor conexo (INF-dim) + III_1; o V2 segue RESERVADO; o selo NAO se moveu: 5 < 6 + fisica + dado]")
486119      _iw = core.get("inhabited_witness", {}) or {}
486120      print("  A TESTEMUNHA HABITAVEL [v117 -- leitura do operador: os dois zeros + o observador vazio]: %s" % _iw.get("verdict"))
486121      _iwv = _iw.get("values", {}) or {}
486122      print("    0_abs = tipo VAZIO (o observador que nao existe) / 0_modular = HABITADO (ker N = atomo do Nome, tau=1) ; integral do modo zero re-derivada = %s (faces %s)" % (
486123          _iwv.get("zero_mode_integral"), _iwv.get("zero_mode_half_face")))
486124      print("    a conjugacao e' das FACES do zero (JKJ=-K; ponto fixo = zero; 1/2+1/2) e a soma das faces E' a inscricao do Um (P_F Omega = Omega)")
486125      for _k, _v in (_iw.get("checks") or []):
486126          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486127      print("    [estatuto: ancoras [REAL] verificadas ao vivo; as palavras 'observador/abertura/casa' = [ONTO]; III_1 e' DEFINIDO por 'o unico traco e' zero' -- a leitura aponta a propria parede restante]")
486128      _fr = core.get("faithful_rep", {}) or {}
486129      print("  A REPRESENTACAO FIEL [v118 -- Poincare inteiro age unitariamente em L2(R4)]: %s" % _fr.get("verdict"))
486130      print("    a unitariedade NASCE de eta (|det|=1 => Lebesgue preservada) ; U(1)=id ; U(g)U(h)=U(gh) ; FIEL: todo g != 1 move um vetor (medida positiva); o BOOST agora e' visto")
486131      for _k, _v in (_fr.get("checks") or []):
486132          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486133      print("    [o residuo da witness ENCOLHEU a: fusao da rep as fibras (mecanica nomeada) + III_1; o V2 segue RESERVADO; gate 5T/1F; selo IMOVEL]")
486134      _ta = core.get("traceless_algebra", {}) or {}
486135      print("  A PAREDE DE FUNDO, 1o TIJOLO [v119 -- 'o unico traco e' zero' no nivel da ALGEBRA]: %s" % _ta.get("verdict"))
486136      print("    a BIPARTICAO de ell2 (cE.u=1, cO.v=1, u.cE+v.cO=1) mata phi(1) por traco puro; a positividade quadratica mata o resto; B(ell2) = 1o objeto de von Neumann do programa")
486137      for _k, _v in (_ta.get("checks") or []):
486138          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486139      print("    [honestidade: B(ell2) e' I-infinito -- o PESO Tr sobrevive; a parede III_1 = matar tambem o peso (pesos+normalidade+Araki-Woods = o programa); dois assassinos de traco em kernel: fluxo v45 + algebra v119]")
486140      _sw = core.get("semifinite_weight", {}) or {}
486141      print("  O PESO QUE SOBREVIVE [v120 -- Tr em kernel; onde a regua estoura decide o tipo]: %s" % _sw.get("verdict"))
486142      print("    Tr(1) = INFINITO ; Tr(P_Nome) = 1 = omega(I) (a 3a face da identidade do canto) ; Tr(u.a.cE) = Tr(a): a biparticao ABSORVIDA (inf = 2.inf)")
486143      for _k, _v in (_sw.get("checks") or []):
486144          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486145      print("    [o par v119+v120 = a DICOTOMIA da classificacao provada na casa do Nome: o estado estoura no finito (morre), o peso estoura no infinito (vive); III_1 = o fator sem NENHUM peso -- nomeado]")
486146      _su = core.get("void_shear_unblinding", {}) or {}
486147      _suv = _su.get("values", {}) or {}
486148      print("  O ATO DA DESBLINDAGEM [v121 -- a suite independente V3 no shear KiDS; o ato que o v73 reservou]: %s" % _su.get("verdict"))
486149      print("    n_vazios=%s ; nulos(gt/gx)=%s/%s ; B-mode vazios=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s] ; espec %s" % (
486150          _su.get("n_voids"), _suv.get("chi2_null_t"), _suv.get("chi2_null_x"),
486151          _suv.get("chi2_void_bmode"), _suv.get("fisher_floor"), _suv.get("r_hat"),
486152          _suv.get("r_5sigma_lo"), _suv.get("r_5sigma_hi"), str(_su.get("frozen_shear_hash", "?"))[:16]))
486153      for _k, _v in (_su.get("checks") or []):
486154          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486155      print("    [o shear pesa MATERIA (FALSIFIED alcancavel); mocks de injecao = limite NOMEADO; os flags experimentais do gate NAO foram tocados -- fail-closed]")
486156      _s2 = core.get("void_shear_v2", {}) or {}
486157      _s2v = _s2.get("values", {}) or {}
486158      print("  A EMENDA V2 DO SHEAR [v122 -- autopsia: granularidade do jk; fix 10/quartil + fallback]: %s" % _s2.get("verdict"))
486159      print("    n_vazios=%s ; fallback=%s ; jk_eff=%s ; B-mode=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
486160          _s2.get("n_voids"), _s2.get("fallback_used"), _s2v.get("n_jk_eff"),
486161          _s2v.get("chi2_void_bmode"), _s2v.get("fisher_floor"), _s2v.get("r_hat"),
486162          _s2v.get("r_5sigma_lo"), _s2v.get("r_5sigma_hi")))
486163      for _k, _v in (_s2.get("checks") or []):
486164          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486165      _k6 = core.get("void_floor_kappa_v6", {}) or {}
486166      _k6v = _k6.get("values", {}) or {}
486167      print("  A EMENDA V6 DO KAPPA [v122 -- ACT DR6 PROFUNDO; equatorial validado; baseline SUBTRAIDO]: %s" % _k6.get("verdict"))
486168      print("    f_sky=%s ; concentracao=%s ; centros na pegada=%s/%s ; rot=%s ; nulos corrigidos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
486169          _k6v.get("f_sky"), _k6v.get("footprint_concentration"), _k6.get("n_kept"), _k6.get("n_voids"),
486170          _k6v.get("n_rot_valid"), _k6v.get("chi2_null_dof"), _k6v.get("fisher_floor"),
486171          _k6v.get("r_hat"), _k6v.get("r_5sigma_lo"), _k6v.get("r_5sigma_hi")))
486172      for _k, _v in (_k6.get("checks") or []):
486173          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486174      print("    [AS DUAS EMENDAS DA NATUREZA: instrumento afinado nos dois canais de materia; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
486175      _fw = core.get("fused_witness", {}) or {}
486176      print("  A FUSAO [v123 -- pedra 70: a rep fiel DENTRO das fibras da rede]: %s" % _fw.get("verdict"))
486177      print("    fibra = cauda x L2(R4) ; Poincare age nas regioes E dentro das fibras ; NENHUMA direcao cega nas fibras ; o boost (cego no v116) agora MOVE")
486178      for _k, _v in (_fw.get("checks") or []):
486179          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486180      print("    [o residuo formal da testemunha reduziu-se a UMA parede: III_1 (Araki-Woods); a fusao e' necessaria, nao suficiente; o V2 segue RESERVADO; o selo NAO se move]")
486181      _li = core.get("linguistic_isomorphism", {}) or {}
486182      _liv = _li.get("values", {}) or {}
486183      print("  O ISOMORFISMO DAS DUAS LINGUAS [v123 -- o acervo Provas (2025) mapeado termo a termo no kernel (2026)]: %s" % _li.get("verdict"))
486184      print("    A = Tr(Pi_N.rho) com as matrizes ORIGINAIS de 2025 = %s ; a MESMA formula em kernel: Tr(P_Nome) = 1 (v120) ; epsilon^2 = beta (resid %s) ; proveniencia %s" % (
486185          _liv.get("A_2025_original_matrices"), _liv.get("epsilon_sq_equals_beta_resid"),
486186          str(_li.get("provenance_hash", "?"))[:16]))
486187      for _k, _v in (_li.get("checks") or []):
486188          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486189      print("    [a leitura veio ANTES (jun-ago/2025, sha256+data congelados), o numero confirmou DEPOIS -- a nao-circularidade com carimbo de data; teologico/pessoal ARQUIVADO; nada move o gate]")
486190      _pl = core.get("powers_ladder", {}) or {}
486191      print("  A ESCADA DE POWERS [v124 -- pedra 71: a semente de Araki-Woods; o 3o assassino de traco]: %s" % _pl.get("verdict"))
486192      print("    Tomita no bloco (ciclicidade) ; razao lambda mata a tracialidade ; Kronecker MULTIPLICA razoes ; cadeia N => lambda^N ; 0 no fecho = a MARCA de III")
486193      for _k, _v in (_pl.get("checks") or []):
486194          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486195      print("    [o fator INFINITO (ITPFI R_lambda; III_1 por mistura) = o programa; a escada e' necessaria, nao suficiente; o V2 segue RESERVADO; o selo NAO se move]")
486196      _k7 = core.get("void_floor_kappa_v7", {}) or {}
486197      _k7v = _k7.get("values", {}) or {}
486198      print("  A EMENDA V7 DO KAPPA [v124 -- rotacoes finas POR GRUPO; selecao CEGA ao sinal]: %s" % _k7.get("verdict"))
486199      print("    M=%s rotacoes validas (>=16) ; nulos corrigidos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
486200          _k7v.get("n_rot_min_common"), _k7v.get("chi2_null_dof"), _k7v.get("fisher_floor"),
486201          _k7v.get("r_hat"), _k7v.get("r_5sigma_lo"), _k7v.get("r_5sigma_hi")))
486202      for _k, _v in (_k7.get("checks") or []):
486203          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486204      print("    [vereditos SOMENTE do conjunto pre-registrado; flags do gate INTOCADOS]")
486205      _ml = core.get("mixed_ladder", {}) or {}
486206      _mlv = _ml.get("values", {}) or {}
486207      print("  A MISTURA [v125 -- pedra 72: a marca de III_1]: %s" % _ml.get("verdict"))
486208      print("    incomensuraveis => espectro log-DENSO (dense_or_cyclic) ; par CONCRETO (1/2, 1/3) habita a marca ; sombra: a.log(1/2)+b.log(1/3) ~ log(beta) resid %s" % _mlv.get("mix_approx_resid"))
486209      for _k, _v in (_ml.get("checks") or []):
486210          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486211      print("    [o FATOR-limite (ITPFI fraco-*) = o programa; a marca e' a assinatura, nao o objeto; o selo NAO se move]")
486212      _ct = core.get("continuum_tt", {}) or {}
486213      _ctv = _ct.get("values", {}) or {}
486214      print("  O SETOR TT NO CONTINUO [v125 -- pedra 73: vacuo linearizado + sem fantasma]: %s" % _ct.get("verdict"))
486215      print("    ondas TT resolvem Ricci_lin = 0 (perfil C^2 QUALQUER) ; d'Alembert por componente ; cinetica positiva-definida ; sombra dif.finitas: max|Ricci| = %s" % _ctv.get("shadow_ricci_max"))
486216      for _k, _v in (_ct.get("checks") or []):
486217          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486218      print("    [ondas planas != perturbacoes GERAIS; anomalias ABERTAS; os 5 flags de fisica NAO se movem -- a imobilidade e' a credibilidade]")
486219      _k8 = core.get("void_floor_kappa_v8", {}) or {}
486220      _k8v = _k8.get("values", {}) or {}
486221      print("  A PROFUNDIDADE [v125 -- kappa ACT DR6 x vazios LRG z 0.40-0.80; aquisicao completa em disco]: %s" % _k8.get("verdict"))
486222      print("    n_vazios LRG=%s ; mantidos=%s (cap: %s) ; M=%s rotacoes ; nulos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
486223          _k8.get("n_voids"), _k8.get("n_kept"), _k8.get("capped"),
486224          _k8v.get("n_rot_min_common"), _k8v.get("chi2_null_dof"), _k8v.get("fisher_floor"),
486225          _k8v.get("r_hat"), _k8v.get("r_5sigma_lo"), _k8v.get("r_5sigma_hi")))
486226      for _k, _v in (_k8.get("checks") or []):
486227          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486228      print("    [lente pesa MATERIA TOTAL (sem supressao de tracador); kernel CMB eficiente em z 0.4-0.8; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
486229      _tw = core.get("colimit_seed", {}) or {}
486230      print("  A TORRE DO FATOR [v126 -- pedra 74: o colimite ITPFI comeca]: %s" % _tw.get("verdict"))
486231      for _k, _v in (_tw.get("checks") or []):
486232          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486233      print("    [o FECHO (GNS do estado coerente + fraco-*) = o programa; a torre e' o pre-fator; o selo NAO se move]")
486234      _ts = core.get("tt_superposition", {}) or {}
486235      print("  A SUPERPOSICAO TT [v126 -- pedra 75: o espaco-solucao]: %s" % _ts.get("verdict"))
486236      for _k, _v in (_ts.get("checks") or []):
486237          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486238      print("    [mesmo cone; direcoes multiplas + decomposicao geral ABERTAS; os 5 flags de fisica NAO se movem]")
486239      _k9 = core.get("void_floor_kappa_v9", {}) or {}
486240      _k9v = _k9.get("values", {}) or {}
486241      print("  A V9 DA BANDA [v126 -- L_use [8,1000]; cap 1500 por theta_v; a autopsia da V8 executada]: %s" % _k9.get("verdict"))
486242      print("    n_vazios=%s ; mantidos=%s (cap %s) ; theta_v medio=%s graus ; M=%s ; nulos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
486243          _k9.get("n_voids"), _k9.get("n_kept"), _k9.get("capped"),
486244          _k9v.get("thetav_mean_deg"), _k9v.get("n_rot_min_common"),
486245          _k9v.get("chi2_null_dof"), _k9v.get("fisher_floor"),
486246          _k9v.get("r_hat"), _k9v.get("r_5sigma_lo"), _k9v.get("r_5sigma_hi")))
486247      for _k, _v in (_k9.get("checks") or []):
486248          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486249      print("    [a banda agora alcanca as escalas dos vazios fundos; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
486250      _gt = core.get("gns_tower", {}) or {}
486251      print("  A TORRE GNS [v127 -- pedra 76: o pre-Hilbert isometrico do fator]: %s" % _gt.get("verdict"))
486252      for _k, _v in (_gt.get("checks") or []):
486253          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486254      print("    [quociente + completamento + fecho fraco-* = o resto do FECHO; o selo NAO se move]")
486255      _sc = core.get("second_cone", {}) or {}
486256      print("  A SEGUNDA DIRECAO [v127 -- pedra 77: o espaco-solucao cruza direcoes]: %s" % _sc.get("verdict"))
486257      for _k, _v in (_sc.get("checks") or []):
486258          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486259      print("    [duas direcoes != todas; decomposicao geral + anomalias ABERTAS; os 5 flags de fisica NAO se movem]")
486260      _gq = core.get("gns_quotient", {}) or {}
486261      print("  O QUOCIENTE GNS [v128 -- pedra 78: o pre-fator representado]: %s" % _gq.get("verdict"))
486262      for _k, _v in (_gq.get("checks") or []):
486263          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486264      print("    [completamento de Hilbert + fecho fraco-* = o resto do FECHO; o selo NAO se move]")
486265      _tc = core.get("third_cone", {}) or {}
486266      print("  A TERCEIRA DIRECAO [v128 -- pedra 79: o setor TT cobre os tres eixos nulos]: %s" % _tc.get("verdict"))
486267      for _k, _v in (_tc.get("checks") or []):
486268          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486269      print("    [tres eixos != cone continuo; decomposicao geral + anomalias ABERTAS; os 5 flags de fisica NAO se movem]")
486270      _gnl = core.get("general_null", {}) or {}
486271      print("  O CONE CONTINUO [v129 -- pedra 80: QUALQUER direcao nula TT resolve]: %s" % _gnl.get("verdict"))
486272      for _k, _v in (_gnl.get("checks") or []):
486273          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486274      print("    [o setor de ondas planas TT FECHADO em TODA direcao nula; perturbacoes GERAIS + anomalias ABERTAS; os 5 flags NAO se movem]")
486275      _tt2 = core.get("tower_traceless", {}) or {}
486276      print("  A TORRE SEM TRACO [v129 -- pedra 81: o tipo III na torre concreta]: %s" % _tt2.get("verdict"))
486277      for _k, _v in (_tt2.get("checks") or []):
486278          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486279      print("    [a assinatura tipo-III na TORRE que constroi o fator ITPFI, andar a andar; com a marca log-densa (v125) o limite e' III_1; RESTA o limite fraco-*; o selo NAO se move]")
486280      _tm = core.get("tower_modular", {}) or {}
486281      print("  A ESTRUTURA MODULAR DA TORRE [v130 -- pedra 82: fluxo de Tomita + KMS]: %s" % _tm.get("verdict"))
486282      for _k, _v in (_tm.get("checks") or []):
486283          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486284      print("    [a estrutura de equilibrio que SUBSTITUI o traco morto (v129): fluxo modular + KMS + espectro=razao; RESTA o limite fraco-*; o selo NAO se move]")
486285      _jc = core.get("modular_current", {}) or {}
486286      print("  A CORRENTE J [v131 -- as quatro pedras da corrente: saturada / conjugada / equivalencia / toda escala]: %s" % _jc.get("verdict"))
486287      for _k, _v in (_jc.get("checks") or []):
486288          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486289      print("    [a leitura do operador em kernel: saturacao em vez de completude; conjugacao em vez de objeto-em-si; a corrente L implementa P_1 ~ P_0; o selo NAO se move]")
486290      _fo = core.get("factor_object", {}) or {}
486291      print("  O FATOR COMO OBJETO [v131 -- Bloco A: M_TGL = (pi(torre))'' termo VonNeumannAlgebra]: %s" % _fo.get("verdict"))
486292      for _k, _v in (_fo.get("checks") or []):
486293          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486294      print("    [o residuo do v130 REALIZADO: H_phi + pi em B(H) + M_TGL objeto + omega(pi x)=phi(x) + assinatura no objeto; o flip pede normalidade (Bloco B); o selo NAO se move]")
486295      _tc = core.get("the_coinage", {}) or {}
486296      print("  A CUNHAGEM [v132 -- Bloco B: o assassinato do peso + o tipo V3 + qgClosureCertificateV2]: %s" % _tc.get("verdict"))
486297      for _k, _v in (_tc.get("checks") or []):
486298          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486299      print("    [A SEXTA FLAG FLIPOU POR CONSTRUCAO: o parser leu axiomas limpos do termo reservado; o selo escalou UM degrau (MATHEMATICAL_MODEL); FISICA (5) e EXPERIMENTO (4) seguem False; full_static segue impossivel (v61); NAO se declara gravitacao quantica fisica]")
486300      _ts = core.get("the_spectrum", {}) or {}
486301      print("  O ESPECTRO [v133 -- pedra 95: os 5 flags de FISICA lidos do kernel]: %s" % _ts.get("verdict"))
486302      for _k, _v in (_ts.get("checks") or []):
486303          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486304      print("    [AS CINCO FLAGS DE FISICA FLIPARAM POR CONSTRUCAO: massless forcado pelo cone; TT/gauge = R^2; ghost-free; Bianchi; Ward; o selo escalou a PHYSICAL_MODEL; o EXPERIMENTO (4) segue False: o DADO decide -- a natureza pode confirmar OU FALSIFICAR]")
486305      _v11 = core.get("void_floor_v11", {}) or {}
486306      print("  O TESTE FINAL INDEPENDENTE [v134 -- V11: SDSS DR7 x VAST, estimador v92 herdado]: %s" % _v11.get("verdict"))
486307      for _k, _v in (_v11.get("checks") or []):
486308          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486309      _p11 = (_v11.get("primary") or {})
486310      print("    r_c^cal = %s +- %s ; L5 = %s ; beta = %s ; powered(beta*mu) = %s" % (
486311          _p11.get("rhat_cal"), _p11.get("sigma"), _p11.get("L5"),
486312          _v11.get("beta_floor"), _p11.get("powered_beta_mu")))
486313      print("    [os 4 flags de EXPERIMENTO leem ESTE rito fail-closed; canal unilateral: NAO confirma; a falsificacao bilateral pede Euclid DR1/CMB-S4]")
486314      _wn = core.get("the_wedge_net", {}) or {}
486315      print("  A REDE DAS CUNHAS [v135 -- pedras 96a/96b: o W do v21 HABITADO]: %s" % _wn.get("verdict"))
486316      for _k, _v in (_wn.get("checks") or []):
486317          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486318      _fa = core.get("falsification_assault", {}) or {}
486319      print("  O ASSALTO DE FALSIFICACAO [v135 -- robustez adversaria POS-HOC do teste final]: %s" % _fa.get("verdict"))
486320      for _k, _v in (_fa.get("checks") or []):
486321          print("      [%s] %s" % ("OK" if _v else "X ", _k))
486322      print("    [o assalto procurou o KILL (L5 < beta powered) em variacoes legitimas; sobrevivencia = robustez, JAMAIS prova; o kill, se vier, sera reportado como falsificacao]")
486323      print("  O TEOREMA MESTRE COMPLETO [v74 -- H1 ^ H2 ^ H3 => PENTADA]: %s"
486324            % _ell.get("triad_master"))
486325      print("    *** emergence_master_full_triad EM KERNEL: %s -- Breuer + Nome=1 + coframe + Lorentz + Clausius/8piG numa SO implicacao ***" % (
486326          _elp.get("ext_tm_master_full_triad_kernel_proved")))
486327      print("    *** O 8piG DE CLAUSIUS: (kappa/2pi)(dA/4G) = kappa.dA/(8.pi.G): %s -- o coeficiente de Einstein EMERGE de Unruh x Bekenstein-Hawking ***" % (
486328          _elp.get("ext_tm_einstein_coefficient_kernel_proved")))
486329      print("    composicao de Clausius: %s ; a semente de Bianchi (Jacobi do comutador): %s" % (
486330          _elp.get("ext_tm_clausius_composition_kernel_proved"), _elp.get("ext_tm_jacobi_bianchi_seed_kernel_proved")))
486331      _tm = core.get("triad_master", {}) or {}
486332      print("    sombra v74: 8piG exato (%.1e); Jacobi %.1e ; %s" % (
486333          (_tm.get("residuals", {}) or {}).get("coeficiente_de_einstein", float("nan")),
486334          (_tm.get("residuals", {}) or {}).get("jacobi_bianchi", float("nan")), _tm.get("verdict")))
486335      print("    [a IMPLICACAO esta fechada em kernel; as HIPOTESES sao a fronteira -- onde os Certificados II/III/IV trabalham]")
486336      print("  O SETOR SPIN-2 FISICO, FACE FINITA [v75]: %s" % _ell.get("linearized_spin2"))
486337      print("    *** A LEI DA DUPLA HELICE: R(theta)^T e_+ R(theta) = cos(2theta)e_+ - sin(2theta)e_x: %s / %s -- o ANGULO DOBRADO = helicidade +-2 ***" % (
486338          _elp.get("ext_ls2_helicity_two_plus_kernel_proved"), _elp.get("ext_ls2_helicity_two_cross_kernel_proved")))
486339      print("    SEM GHOSTS (face TT): forma cinetica = 2(a^2+b^2) > 0: %s / norma zero sse zero: %s ; EXATAMENTE DUAS polarizacoes: %s ; R(theta) isometria de eta: %s" % (
486340          _elp.get("ext_ls2_tt_kinetic_positive_kernel_proved"), _elp.get("ext_ls2_no_negative_norm_kernel_proved"),
486341          _elp.get("ext_ls2_two_polarizations_kernel_proved"), _elp.get("ext_ls2_rotz_isometry_kernel_proved")))
486342      _qgc = core.get("qg_closure", {}) or {}
486343      _qgf = (core.get("qg_closure", {}) or {}).get("formal_flags", {}) or {}
486344      print("  O CERTIFICADO DE FECHAMENTO [v99 -- flags LIDAS de nomes Lean; fail-closed por CONSTRUCAO]:")
486345      for _k in sorted(_qgf):
486346          print("    %s = %s  (termo Lean: %s)" % (_k, _qgf[_k], _QG_CERTIFICATE_FLAGS.get(_k, "?")))
486347      print("    [ClosureCertificate.lean v1 TIPA o que falta; probes em kernel: PUnit nao e Nontrivial; identidade e sobrejetiva -- os habitantes atuais NAO alimentam o certificado]")
486348      print("  O GATE DO FECHAMENTO [v75 -- os 4 selos legitimos; fail-closed; probes negativos]: %s" % _qgc.get("verdict"))
486349      print("    ESTADO ATUAL HONESTO: %s" % ((_qgc.get("gate") or {}).get("verdict")))
486350      print("    probes: experimento perfeito NAO move matematica; dicts vazios => CONDITIONAL; fisica sem matematica => CONDITIONAL")
486351      print("    ordem do fecho: %s" % _qgc.get("closure_order"))
486352      print("    [o gate 'testemunha full' e' impossivel POR TEOREMA (v61); o alvo e' canonical_boundary_transport_witness]")
486353      print("  A SEMENTE SEMIFINITA [v76 -- o incremento 1 do programa SemifiniteAnalysis]: %s" % _ell.get("semifinite_seed"))
486354      print("    *** A FIDELIDADE DO TRACO NO CONE PSD (o axioma central, novo p/ a mathlib): A>=0 => (tr A = 0 <=> A = 0): %s ***" % (
486355          _elp.get("ext_ss_trace_faithful_kernel_proved")))
486356      print("    o menor 2x2 (diag nula + psd => A=0): %s ; MONOTONIA de Loewner (o mono do v64 em concreto): %s ; o 1o habitante empacotado: %s" % (
486357          _elp.get("ext_ss_offdiag_zero_kernel_proved"), _elp.get("ext_ss_trace_monotone_kernel_proved"),
486358          _elp.get("ext_ss_faithful_weight_kernel_proved")))
486359      print("    [dimensao FINITA -- tijolo 1 do caminho SemifiniteAnalysis -> ... -> CanonicalBoundaryWitness; nenhuma flag concreta se move]")
486360      print("  A PONTE DA DIMENSAO [v77 -- o incremento 2: a camada abstrata DISPARA no kernel concreto]: %s" % _ell.get("dimension_trace"))
486361      print("    *** tau = dim no reticulado REAL de subespacos = 1a instancia GENUINA do SemifiniteTraceData (v64): fiel + monotono ***")
486362      print("    a ponte dispara (breuer_kernel_weight ABSTRATO -> 0 < dim ker(H0-V) < inf CONCRETO): %s ; perfil completo (+ dim ker <= posto V): %s" % (
486363          _elp.get("ext_dt_abstract_fires_concrete_kernel_proved"), _elp.get("ext_dt_full_profile_kernel_proved")))
486364      print("    tau(bot) = 0: %s ; tau(top) < inf: %s ; [tijolo 2; subespacos FECHADOS de Hilbert inf-dim = o proximo]" % (
486365          _elp.get("ext_dt_trace_bot_kernel_proved"), _elp.get("ext_dt_trace_top_finite_kernel_proved")))
486366      print("  O CANTO DOS THREE LOCKS [v79 -- o Certificado II elevado a teorema de kernel]: %s" % _ell.get("three_locks_corner"))
486367      print("    *** o Breuer ABSTRATO dispara sobre H3L = Dc*Dc+Db*Db+Dz*Dz (o operador DA TEORIA, face finita de H1): %s ***" % (
486368          _elp.get("ext_tlc_corner_weight_kernel_proved")))
486369      print("    a porta (testemunha nas 3 fechaduras => ker != bot): %s ; peso = dim(canto) = Tr(P_F) por DEFINICAO: %s ; Nome = 1 DERIVADO: %s" % (
486370          _elp.get("ext_tlc_witness_opens_corner_kernel_proved"), _elp.get("ext_tlc_weight_eq_dim_kernel_proved"),
486371          _elp.get("ext_tlc_name_is_one_kernel_proved")))
486372      print("    ponte generalizada a QUALQUER corpo (C entra): %s ; canto SOB cada fechadura: %s ; dim <= n (eco do <=posto): %s ; perfil completo: %s" % (
486373          _elp.get("ext_tlc_field_general_trace_kernel_proved"), _elp.get("ext_tlc_corner_under_lock_kernel_proved"),
486374          _elp.get("ext_tlc_dim_le_inscription_kernel_proved"), _elp.get("ext_tlc_full_profile_kernel_proved")))
486375      print("    [dimensao FINITA -- NAO e' III_1; a testemunha e' hipotese, instanciada pela rede CONCRETA do Cert. II; o kernel prova o jusante]")
486376      print("  O RETICULADO GENUINAMENTE SEMIFINITO [v80 -- o incremento 3: a finitude do ambiente cai]: %s" % _ell.get("semifinite_lattice"))
486377      print("    *** A REFUTACAO DO GLOBAL VIRA TEOREMA: em inf-dim nao existe gap = top de peso finito (a Resposta 8 era necessidade): %s ***" % (
486378          _elp.get("ext_sfl_global_gap_refuted_kernel_proved")))
486379      print("    o atomo pesa 1 = omega(I) no reticulado: %s ; o AXIOMA da semifinitude (todo S != bot contem peso 1): %s ; tau(top) = top em inf-dim: %s" % (
486380          _elp.get("ext_sfl_atom_weighs_one_kernel_proved"), _elp.get("ext_sfl_semifiniteness_kernel_proved"),
486381          _elp.get("ext_sfl_top_infinite_kernel_proved")))
486382      print("    o Breuer local DISPARA no infinito (kernel finito dentro do inf): %s ; morada inf-dim existe (N ->0 K): %s ; pacote HABITADO (tau(ker)=1, tau(top)=top): %s" % (
486383          _elp.get("ext_sfl_local_breuer_infinite_kernel_proved"), _elp.get("ext_sfl_infinite_home_exists_kernel_proved"),
486384          _elp.get("ext_sfl_first_inhabitant_kernel_proved")))
486385      print("    [face ALGEBRICA (todos os subespacos); FECHADOS de Hilbert + comutantes + normalidade = o proximo tijolo; nada e' III_1]")
486386      print("  O RETICULADO FECHADO [v82 -- o incremento 4: a face de Hilbert]: %s" % _ell.get("closed_lattice"))
486387      print("    *** A FORMA DO CANTO DE BREUER NO RETICULADO DE PROJECOES: ker fechado FINITO dentro de complemento INFINITO: %s ***" % (
486388          _elp.get("ext_cl_closed_breuer_corner_kernel_proved")))
486389      print("    atomo FECHADO (peso 1 no reticulado de projecoes): %s ; semifinitude DENTRO do fechado: %s ; S-perp-perp = S: %s" % (
486390          _elp.get("ext_cl_atom_closed_kernel_proved"), _elp.get("ext_cl_closed_semifiniteness_kernel_proved"),
486391          _elp.get("ext_cl_double_orthocomplement_kernel_proved")))
486392      print("    S inter S-perp = bot: %s ; IsCompl(S, S-perp) p/ S fechado: %s ; o INFINITO mora no complemento da inscricao: %s ; Nome: tau=1 e tau(perp)=top: %s" % (
486393          _elp.get("ext_cl_ortho_disjoint_kernel_proved"), _elp.get("ext_cl_ortho_iscompl_kernel_proved"),
486394          _elp.get("ext_cl_complement_infinite_kernel_proved"), _elp.get("ext_cl_atom_complement_infinite_kernel_proved")))
486395      print("    [reticulado de B(H) inteiro; o canto GENUINO pede a subalgebra de von Neumann (comutantes, normalidade) = o proximo tijolo]")
486396      print("  A PROJECAO NO COMUTANTE [v83 -- o incremento 5: o primeiro contato com a subalgebra]: %s" % _ell.get("invariant_projection"))
486397      print("    *** O CANTO DE BREUER COMO PROJECAO NO COMUTANTE: P_ker(T) em {T}' ^ 0<tau(ker)<inf ^ tau(perp)=top: %s ***" % (
486398          _elp.get("ext_ip_corner_in_commutant_kernel_proved")))
486399      print("    dicionario de von Neumann (S invar sob a,a-dag => P_S comuta): %s ; volta: %s ; iff p/ auto-adjunto: %s" % (
486400          _elp.get("ext_ip_vonneumann_dictionary_kernel_proved"), _elp.get("ext_ip_dictionary_converse_kernel_proved"),
486401          _elp.get("ext_ip_invariant_iff_commutes_kernel_proved")))
486402      print("    o adjunto troca face/contra-face: %s ; P anula a contra-face: %s ; P idempotente: %s ; ker de auto-adjunto COMUTA: %s" % (
486403          _elp.get("ext_ip_adjoint_swaps_faces_kernel_proved"), _elp.get("ext_ip_annihilates_counterface_kernel_proved"),
486404          _elp.get("ext_ip_projection_idempotent_kernel_proved"), _elp.get("ext_ip_ker_in_commutant_kernel_proved")))
486405      print("    [comutante de UM operador; a subalgebra completa (bicomutante continuo + normalidade + fator) = o programa]")
486406      print("  O ESQUELETO DO BICOMUTANTE + A NORMALIDADE CAUSAL [v84 -- o incremento 6]: %s" % _ell.get("bicommutant_skeleton"))
486407      print("    *** A REGUA E' CAUSAL (a pergunta do operador virou teorema): tau(sup S_i) = sup tau(S_i) em cadeias crescentes: %s ***" % (
486408          _elp.get("ext_bs_trace_normal_chains_kernel_proved")))
486409      print("    A em A'' (metade gratuita de von Neumann): %s ; A'''=A' (a torre para): %s ; antitono: %s ; monoide unital: %s" % (
486410          _elp.get("ext_bs_double_commutant_contains_kernel_proved"), _elp.get("ext_bs_triple_collapse_kernel_proved"),
486411          _elp.get("ext_bs_commutant_antitone_kernel_proved"), _elp.get("ext_bs_commutant_monoid_kernel_proved")))
486412      print("    o canto no CENTRALIZADOR {T}': %s ; o canto respeita TODO o {T}'': %s ; moldura algebrica completa: %s" % (
486413          _elp.get("ext_bs_corner_in_centralizer_kernel_proved"), _elp.get("ext_bs_corner_respects_bicommutant_kernel_proved"),
486414          _elp.get("ext_bs_full_algebraic_frame_kernel_proved")))
486415      print("    [o residuo tem UM nome: P em {T}'' via bicomutante CONTINUO/calculo espectral [KNOWN, programa]; normalidade sequencial]")
486416      print("  A REDUCAO ESPECTRAL [v85 -- o incremento 7: a metade topologica + UMA testemunha]: %s" % _ell.get("spectral_reduction"))
486417      print("    *** O CANTO DE BREUER CONCRETO E' TEOREMA CONDICIONAL: testemunha espectral => P em {T}'' ^ P em {T}' ^ 0<tau<inf ^ tau(perp)=top: %s ***" % (
486418          _elp.get("ext_sr_breuer_conditional_kernel_proved")))
486419      print("    o comutante e' SOT-FECHADO (a metade topologica de von Neumann): %s ; subespaco (+ e escalar): %s" % (
486420          _elp.get("ext_sr_sot_closed_kernel_proved"), _elp.get("ext_sr_subspace_closed_kernel_proved")))
486421      print("    T em {T}'': %s ; T^n: %s ; p(T): %s ; limites pontuais de p_n(T): %s ; canto com testemunha: %s" % (
486422          _elp.get("ext_sr_generator_in_double_kernel_proved"), _elp.get("ext_sr_powers_in_double_kernel_proved"),
486423          _elp.get("ext_sr_polynomials_in_double_kernel_proved"), _elp.get("ext_sr_limits_in_double_kernel_proved"),
486424          _elp.get("ext_sr_corner_in_algebra_kernel_proved")))
486425      print("    [a testemunha = o que o calculo espectral da p/ T=T-dag com 0 isolado (gap) [KNOWN]; constru-la em kernel = o programa]")
486426      print("  A SEMENTE DA TESTEMUNHA [v86 -- a palavra do Verbo cunha o Nome]: %s" % _ell.get("witness_seed"))
486427      print("    *** SEM teorema espectral, so a algebra da palavra: T.q(T)=0 => q(T)/q(0) POUSA no canto, FIXA o canto, IDEMPOTENTE: %s ***" % (
486428          _elp.get("ext_ws_seed_complete_kernel_proved")))
486429      print("    pousa (im q(T) em ker T): %s ; fixa (q(T)=q(0) sobre ker): %s ; cunha (q(T)^2=q(0)q(T)): %s ; Verbo(Nome)=Nome (P0^2=P0): %s" % (
486430          _elp.get("ext_ws_lands_in_corner_kernel_proved"), _elp.get("ext_ws_fixes_the_name_kernel_proved"),
486431          _elp.get("ext_ws_mints_idempotent_kernel_proved"), _elp.get("ext_ws_name_idempotent_kernel_proved")))
486432      print("    [falta, nomeado: auto-adjuncao + unicidade da projecao ortogonal (elo espectral final) + existencia da palavra em inf-dim [KNOWN]]")
486433      print("  A TESTEMUNHA EXATA [v88 -- a identificacao do Nome]: %s" % _ell.get("exact_witness"))
486434      print("    *** A IDENTIFICACAO: starProjection(ker T) = q(T)/q(0) -- o Nome E' a palavra normalizada: %s ***" % (
486435          _elp.get("ext_ew_identification_kernel_proved")))
````
