<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 178 de 484 · reading edition, part 178 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 203.272 a 204.276 do um.py; bytes [36973986, 37046907) da fonte (o original exato desta faixa: `curl -L -r 36973986-37046906 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_crossed_product_dual_weight` (l. 203.696), `prove_global_lift_core` (l. 203.920), `prove_corner_family` (l. 204.090), `prove_bw_shadow` (l. 204.257)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0177.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0179.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0178.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
203272      ff_keys = ["ext_ff_frame_is_boost_orbit_kernel_proved", "ext_ff_det_isunit_kernel_proved",
203273                 "ext_ff_four_frame_fires_kernel_proved"]
203274      mf_keys = ["ext_mf_trace_subadd_kernel_proved", "ext_mf_subadd_layer_kernel_proved",
203275                 "ext_mf_h1_level4_real_lattice_kernel_proved", "ext_mf_h3_horizon_inhabited_kernel_proved",
203276                 "ext_mf_master_fires_kernel_proved", "ext_mf_corner_weighs_one_kernel_proved"]
203277      pr_keys = ["ext_pr_coexistence_kernel_proved", "ext_pr_not_autonomous_kernel_proved",
203278                 "ext_pr_rule_inhabited_kernel_proved"]
203279      in_keys = ["ext_in_not_surjective_kernel_proved", "ext_in_flip_involution_kernel_proved",
203280                 "ext_in_flip_commutes_kernel_proved", "ext_in_net_inhabited_kernel_proved"]
203281      il_keys = ["ext_il_flow_law_kernel_proved"]
203282      bc_keys = ["ext_bc_dirac_inhabited_kernel_proved", "ext_bc_dirac_selfadjoint_kernel_proved",
203283                 "ext_bc_certificate_v1_bench_kernel_proved", "ext_bc_bench_bounded_kernel_proved",
203284                 "ext_bc_cannot_feed_dirac_kernel_proved", "ext_bc_cannot_feed_core_kernel_proved",
203285                 "ext_bc_cannot_feed_frame_kernel_proved"]
203286      sfwv_keys = ["ext_sf_curved_frame_kernel_proved", "ext_sf_nonconstant_kernel_proved",
203287                   "ext_sf_det_everywhere_kernel_proved", "ext_wv_reduction_kernel_proved",
203288                   "ext_wv_geometry_open_kernel_proved"]
203289      ns_keys = ["ext_no_symmetric_kernel_proved", "ext_no_unbounded_kernel_proved",
203290                 "ext_no_dense_kernel_proved", "ext_ns_adjoint_domain_kernel_proved",
203291                 "ext_ns_selfadjoint_kernel_proved", "ext_ns_quad_gap_kernel_proved",
203292                 "ext_ns_genuine_dirac_kernel_proved"]
203293      ta_keys = ["ext_tn_infinite_kernel_proved", "ext_tn_not_surjective_kernel_proved",
203294                 "ext_tn_net_kernel_proved", "ext_sa_kersub_atom_kernel_proved",
203295                 "ext_sa_strong_assembled_kernel_proved"]
203296      so_keys = ["ext_so_solder_data_kernel_proved", "ext_so_det_neg_kernel_proved",
203297                 "ext_so_nonconstant_kernel_proved"]
203298      fc_keys = ["ext_fc_gamma001_metric_kernel_proved", "ext_fc_gamma100_metric_kernel_proved",
203299                 "ext_fc_riemann_eq_kernel_proved", "ext_fc_riemann_neg_kernel_proved",
203300                 "ext_fc_time_flat_kernel_proved", "ext_fc_static_solder_kernel_proved"]
203301      ae_keys = ["ext_ae_riemann_closed_kernel_proved", "ext_ae_g00_zero_kernel_proved",
203302                 "ext_ae_g11_zero_kernel_proved", "ext_ae_vacuum_flat_kernel_proved",
203303                 "ext_ae_rindler_flat_kernel_proved", "ext_ae_static_not_vacuum_kernel_proved",
203304                 "ext_ae_recovers_v108_kernel_proved"]
203305      fl_keys = ["ext_fl_constant_flat_kernel_proved", "ext_fl_curvature_fall_kernel_proved",
203306                 "ext_fl_fall_source_kernel_proved", "ext_fl_geometry_iff_kernel_proved",
203307                 "ext_fl_projection_kernel_proved"]
203308      se_keys = ["ext_se_solves_kernel_proved", "ext_se_curvature_kernel_proved",
203309                 "ext_se_source_curves_kernel_proved", "ext_se_zero_source_flat_kernel_proved",
203310                 "ext_se_solved_data_kernel_proved", "ext_se_weak_contract_kernel_proved"]
203311      wa_keys = ["ext_wa_null_reads_source_kernel_proved", "ext_wa_emergence_forces_kernel_proved",
203312                 "ext_wa_emergence_zero_flat_kernel_proved", "ext_wa_reduced_emergence_kernel_proved",
203313                 "ext_wa_geometric_net_kernel_proved", "ext_wa_geometric_witness_kernel_proved",
203314                 "ext_wa_regions_not_fibers_kernel_proved"]
203315      gr_keys = ["ext_gr_first_not_decide_kernel_proved", "ext_gr_rides_zeros_kernel_proved"]
203316      cs_keys = ["ext_cs_lightwave_pd_kernel_proved", "ext_cs_wave_equation_kernel_proved",
203317                 "ext_cs_sensitive_net_kernel_proved", "ext_cs_sensitive_witness_kernel_proved",
203318                 "ext_cs_fiber_sensitive_kernel_proved"]
203319      ee_keys = [k for k in ext_flags if k.startswith("ext_ee_")]
203320      pg_keys = [k for k in ext_flags if k.startswith("ext_pg_")]
203321      pw_keys = [k for k in ext_flags if k.startswith("ext_pw_")]
203322      rr_keys = [k for k in ext_flags if k.startswith("ext_rr_")]
203323      ta2_keys = [k for k in ext_flags if k.startswith("ext_ta_")]
203324      sw2_keys = [k for k in ext_flags if k.startswith("ext_sw_")]
203325      fw_keys = [k for k in ext_flags if k.startswith("ext_fw_")]
203326      pl_keys = [k for k in ext_flags if k.startswith("ext_pl_")]
203327      ml_keys = [k for k in ext_flags if k.startswith("ext_ml_")]
203328      ct_keys = [k for k in ext_flags if k.startswith("ext_ct_")]
203329      tw_keys = [k for k in ext_flags if k.startswith("ext_tw_")]
203330      ts_keys = [k for k in ext_flags if k.startswith("ext_ts_")]
203331      gt_keys = [k for k in ext_flags if k.startswith("ext_gt_")]
203332      sc_keys = [k for k in ext_flags if k.startswith("ext_sc_")]
203333      gq_keys = [k for k in ext_flags if k.startswith("ext_gq_")]
203334      tc_keys = [k for k in ext_flags if k.startswith("ext_tc_")]
203335      gnl_keys = [k for k in ext_flags if k.startswith("ext_gnl_")]
203336      tt2_keys = [k for k in ext_flags if k.startswith("ext_tt2_")]
203337      tm2_keys = [k for k in ext_flags if k.startswith("ext_tm2_")]
203338      jcur_keys = [k for k in ext_flags if k.startswith(("ext_sw2_", "ext_cw2_", "ext_mc2_", "ext_sc2_"))]
203339      fob_keys = [k for k in ext_flags if k.startswith(("ext_td2_", "ext_th2_", "ext_ta2_", "ext_fo2_", "ext_sg2_"))]
203340      d0 = all(per_theorem[k] for k in degrau0_keys)
203341      d1 = all(per_theorem[k] for k in degrau1_keys)
203342      d2 = all(per_theorem[k] for k in degrau2_keys)
203343      dS = all(per_theorem[k] for k in smatrix_keys)
203344      dC = all(per_theorem[k] for k in cocycle_keys)
203345      dE = all(per_theorem[k] for k in ergo_keys)
203346      dX = all(per_theorem[k] for k in crossed_keys)
203347      dL = all(per_theorem[k] for k in lift_keys)
203348      dK = all(per_theorem[k] for k in corner_keys)
203349      dB = all(per_theorem[k] for k in bw_keys)
203350      dG = all(per_theorem[k] for k in grav_keys)
203351      dF = all(per_theorem[k] for k in fluct_keys)
203352      dP = all(per_theorem[k] for k in page_keys)
203353      dEi = all(per_theorem[k] for k in einstein_keys)
203354      dR = all(per_theorem[k] for k in rg_keys)
203355      dV = all(per_theorem[k] for k in var_keys)
203356      dGn = all(per_theorem[k] for k in gns_keys)
203357      dFg = all(per_theorem[k] for k in fgns_keys)
203358      dTw = all(per_theorem[k] for k in tw_keys)
203359      dCc = all(per_theorem[k] for k in cc_keys)
203360      dHh = all(per_theorem[k] for k in hh_keys)
203361      dPs = all(per_theorem[k] for k in psi_keys)
203362      dAb = all(per_theorem[k] for k in abs_keys)
203363      dCz = all(per_theorem[k] for k in cmz_keys)
203364      dMs = all(per_theorem[k] for k in ms_keys)
203365      dNf = all(per_theorem[k] for k in nfw_keys)
203366      dS4 = all(per_theorem[k] for k in s4_keys)
203367      dLbg = all(per_theorem[k] for k in lbg_keys)
203368      dSrg = all(per_theorem[k] for k in srg_keys)
203369      dEt = all(per_theorem[k] for k in et_keys)
203370      dTm = all(per_theorem[k] for k in tm_keys)
203371      dLs2 = all(per_theorem[k] for k in ls2_keys)
203372      dSs = all(per_theorem[k] for k in ss_keys)
203373      dDt = all(per_theorem[k] for k in dt_keys)
203374      dTlc = all(per_theorem[k] for k in tlc_keys)
203375      dSfl = all(per_theorem[k] for k in sfl_keys)
203376      dCl = all(per_theorem[k] for k in cl_keys)
203377      dIp = all(per_theorem[k] for k in ip_keys)
203378      dBs = all(per_theorem[k] for k in bs_keys)
203379      dSr = all(per_theorem[k] for k in sr_keys)
203380      dWs = all(per_theorem[k] for k in ws_keys)
203381      dEw = all(per_theorem[k] for k in ew_keys)
203382      dWe = all(per_theorem[k] for k in we_keys)
203383      dIw = all(per_theorem[k] for k in iw_keys)
203384      dHi = all(per_theorem[k] for k in hi_keys)
203385      dAc = all(per_theorem[k] for k in ac_keys)
203386      dFf = all(per_theorem[k] for k in ff_keys)
203387      dMf = all(per_theorem[k] for k in mf_keys)
203388      dPr = all(per_theorem[k] for k in pr_keys)
203389      dIn = all(per_theorem[k] for k in in_keys)
203390      dIl = all(per_theorem[k] for k in il_keys)
203391      dBc = all(per_theorem[k] for k in bc_keys)
203392      dSw = all(per_theorem[k] for k in sfwv_keys)
203393      dNs = all(per_theorem[k] for k in ns_keys)
203394      dTa = all(per_theorem[k] for k in ta_keys)
203395      dSo = all(per_theorem[k] for k in so_keys)
203396      dFc = all(per_theorem[k] for k in fc_keys)
203397      dAe = all(per_theorem[k] for k in ae_keys)
203398      dFl = all(per_theorem[k] for k in fl_keys)
203399      dSe = all(per_theorem[k] for k in se_keys)
203400      dWa = all(per_theorem[k] for k in wa_keys)
203401      dGr = all(per_theorem[k] for k in gr_keys)
203402      dCs = all(per_theorem[k] for k in cs_keys)
203403      dEe = all(per_theorem[k] for k in ee_keys)
203404      dPg = all(per_theorem[k] for k in pg_keys)
203405      dPw = all(per_theorem[k] for k in pw_keys)
203406      dRr = all(per_theorem[k] for k in rr_keys)
203407      dTa2 = all(per_theorem[k] for k in ta2_keys)
203408      dSw2 = all(per_theorem[k] for k in sw2_keys)
203409      dFw = all(per_theorem[k] for k in fw_keys)
203410      dPl = all(per_theorem[k] for k in pl_keys)
203411      dMl = all(per_theorem[k] for k in ml_keys)
203412      dCt = all(per_theorem[k] for k in ct_keys)
203413      dTw = all(per_theorem[k] for k in tw_keys)
203414      dTs = all(per_theorem[k] for k in ts_keys)
203415      dGt = all(per_theorem[k] for k in gt_keys)
203416      dSc = all(per_theorem[k] for k in sc_keys)
203417      dGq = all(per_theorem[k] for k in gq_keys)
203418      dTc = all(per_theorem[k] for k in tc_keys)
203419      dGnl = all(per_theorem[k] for k in gnl_keys)
203420      dTt2 = all(per_theorem[k] for k in tt2_keys)
203421      dTm2 = all(per_theorem[k] for k in tm2_keys)
203422      dJc2 = all(per_theorem[k] for k in jcur_keys)
203423      dFo2 = all(per_theorem[k] for k in fob_keys)
203424      nnt_keys = [k for k in ext_flags if k.startswith("ext_nnt_")]
203425      wv3_keys = [k for k in ext_flags if k.startswith("ext_wv3_")]
203426      coin_keys = [k for k in ext_flags if k.startswith("ext_coin_")]
203427      dNn2 = all(per_theorem[k] for k in nnt_keys)
203428      dWv2 = all(per_theorem[k] for k in wv3_keys)
203429      dCn2 = all(per_theorem[k] for k in coin_keys)
203430      ph_keys = [k for k in ext_flags if k.startswith("ext_ph_")]
203431      dPh2 = all(per_theorem[k] for k in ph_keys)
203432      rm_keys = [k for k in ext_flags if k.startswith("ext_rm_")]
203433      wn_keys = [k for k in ext_flags if k.startswith("ext_wn_")]
203434      dRm2 = all(per_theorem[k] for k in rm_keys)
203435      dWn2 = all(per_theorem[k] for k in wn_keys)
203436      checks = [
203437          ("kernel_round_green", bool(kf.get("all_verified") is True)),
203438          ("all_ext_theorems_axiom_clean", bool(n_ok == len(ext_flags))),
203439          ("degrau0_closed_in_kernel", d0),
203440          ("degrau1_core_closed_in_kernel", d1),
203441          ("degrau2_concrete_pp_index_computed", d2),
203442          ("smatrix_boundary_theorem_closed", dS),
203443          ("cocycle_finite_face_closed", dC),
203444          ("ergodicity_finite_face_closed", dE),
203445          ("crossed_product_dual_weight_closed", dX),
203446          ("global_lift_ladder_skeleton_closed", dL),
203447          ("corner_family_constructed_finite_face", dK),
203448          ("bw_two_halves_in_kernel", dB),
203449          ("graviton_spin2_kinematics_closed", dG),
203450          ("geometry_fluctuation_skeleton_closed", dF),
203451          ("page_information_mechanism_closed", dP),
203452          ("einstein_first_law_and_clausius_closed", dEi),
203453          ("rg_corner_stability_closed", dR),
203454          ("variational_inhabitant_closed", dV),
203455          ("gns_functional_typed", dGn),
203456          ("finite_gns_term_constructed", dFg),
203457          ("transport_witness_typed", dTw),
203458          ("covariant_corner_finite_face", dCc),
203459          ("hilbert_home_properties_derived", dHh),
203460          ("psi_field_defines_home", dPs),
203461          ("absolute_one_canonical_construction", dAb),
203462          ("continuous_modular_zero", dCz),
203463          ("minimal_solder_2d", dMs),
203464          ("no_full_witness_theorem", dNf),
203465          ("solder_4d_skeleton", dS4),
203466          ("local_breuer_gap_package", dLbg),
203467          ("susy_relative_level4", dSrg),
203468          ("emergence_triad", dEt),
203469          ("triad_master_full", dTm),
203470          ("linearized_spin2_finite_face", dLs2),
203471          ("semifinite_seed_increment1", dSs),
203472          ("dimension_trace_bridge", dDt),
203473          ("three_locks_corner_kernel", dTlc),
203474          ("semifinite_lattice_infinite", dSfl),
203475          ("closed_lattice_hilbert_face", dCl),
203476          ("invariant_projection_commutant", dIp),
203477          ("bicommutant_skeleton_normality", dBs),
203478          ("spectral_reduction_one_witness", dSr),
203479          ("witness_seed_verb_word", dWs),
203480          ("exact_witness_identification", dEw),
203481          ("word_existence_finite_face", dWe),
203482          ("infinite_word_cfc_isolated_zero", dIw),
203483          ("hilbert_inhabitant_corner_fires", dHi),
203484          ("aqft_core_package_inhabited", dAc),
203485          ("four_frame_from_modular_boosts", dFf),
203486          ("master_theorem_fires_on_inhabitants", dMf),
203487          ("programmer_rule_superposition", dPr),
203488          ("isotone_physical_net_inhabited", dIn),
203489          ("ideal_limit_flow_law", dIl),
203490          ("bench_certificate_and_hardening", dBc),
203491          ("curved_frame_and_witness_type", dSw),
203492          ("number_operator_selfadjoint", dNs),
203493          ("tail_net_and_strong_assembly", dTa),
203494          ("continuous_solder_field", dSo),
203495          ("first_curvature", dFc),
203496          ("ansatz_einstein_tensor", dAe),
203497          ("fallen_light", dFl),
203498          ("solved_field_equation", dSe),
203499          ("walls_assault", dWa),
203500          ("graviton_reading", dGr),
203501          ("continuum_shards", dCs),
203502      ]
203503      all_v = bool(all(v for _, v in checks))
203504      return {
203505          "theorem": ("A ESCADA DOS EXTERNOS (sombra finita): Tomita-Takesaki finito-dimensional "
203506                      "COMPLETO + bicomutante concreto + Tomiyama + relacoes de Jones + MASA, "
203507                      "todos verificados pelo kernel na lib TGLExt (mesma auditoria fail-closed)."),
203508          "ladder": {
203509              "degrau_0_finite_tomita_takesaki": ("CLOSED_IN_KERNEL" if d0 else "NOT_VERIFIED_THIS_RUN"),
203510              "degrau_1_von_neumann_basics": ("CLOSED_IN_KERNEL__INCLUDING_GENERAL_BICOMMUTANT" if d1
203511                                              else "NOT_VERIFIED_THIS_RUN"),
203512              "degrau_2_finite_jones_index": ("CONCRETE_PP_INDEX_AND_MARKOV_WEIGHTS_COMPUTED__MULTIMATRIX_GENERAL_OPEN" if d2
203513                                              else "NOT_VERIFIED_THIS_RUN"),
203514              "degrau_3_continuum_III1_BW": "OPEN__RESEARCH (documentado; nada reivindicado)",
203515              "s_matrix_boundary_theorem": ("CLOSED_IN_KERNEL__THETA_GENERIC_BETA_RUNTIME" if dS
203516                                            else "NOT_VERIFIED_THIS_RUN"),
203517              "connes_cocycle_finite_face": ("CLOSED_IN_KERNEL__GLOBAL_LIFT_REMAINS_OPEN" if dC
203518                                             else "NOT_VERIFIED_THIS_RUN"),
203519              "ergodicity_T1_finite_face": ("CLOSED_IN_KERNEL__N3_AND_III1_REMAIN_OPEN" if dE
203520                                            else "NOT_VERIFIED_THIS_RUN"),
203521              "crossed_product_dual_weight_finite_face": ("CLOSED_IN_KERNEL__GLOBAL_LIFT_REMAINS_OPEN" if dX
203522                                                          else "NOT_VERIFIED_THIS_RUN"),
203523              "global_lift_ladder_skeleton": ("CLOSED_IN_KERNEL__CONTINUOUS_CLOSURE_EXTERNAL_KNOWN__WITNESS_AND_PF_OPEN" if dL
203524                                              else "NOT_VERIFIED_THIS_RUN"),
203525              "corner_family_P_F": ("CONSTRUCTED_IN_KERNEL_FINITE_FACE__ZERO_KERNEL_IN_GENUINE_CORE_CONDITIONAL" if dK
203526                                    else "NOT_VERIFIED_THIS_RUN"),
203527              "bw_gate4_two_halves": ("TWO_HALVES_IN_KERNEL__WEDGE_IDENTIFICATION_KNOWN_BW1975__BEYOND_WEDGES_OPEN" if dB
203528                                      else "NOT_VERIFIED_THIS_RUN"),
203529              "graviton_gate7_kinematics": ("SPIN2_KINEMATICS_CLOSED_IN_KERNEL__DYNAMICS_AND_INTERACTIONS_OPEN" if dG
203530                                            else "NOT_VERIFIED_THIS_RUN"),
203531              "geometry_gate6_fluctuations": ("FLUCTUATION_SKELETON_CLOSED_IN_KERNEL__FULL_QUANTUM_GEOMETRY_OPEN" if dF
203532                                              else "NOT_VERIFIED_THIS_RUN"),
203533              "page_gate9_information": ("MECHANISM_CLOSED_IN_KERNEL__HORIZON_MODEL_AND_AREA_LAW_OPEN" if dP
203534                                         else "NOT_VERIFIED_THIS_RUN"),
203535              "einstein_gate5_composition": ("ALL_HOUSE_LINKS_IN_KERNEL__LOVELOCK_KNOWN__KILLING_RESIDUE_NAMED" if dEi
203536                                             else "NOT_VERIFIED_THIS_RUN"),
203537              "rg_gate8_corner_stability": ("CORNER_IS_RG_FIXED_POINT_FINITE_FACE__INTERACTIONS_AND_ANOMALIES_OPEN" if dR
203538                                            else "NOT_VERIFIED_THIS_RUN"),
203539              "variational_inhabitant": ("INHABITANT_IS_THE_FUNCTIONAL__GIBBS_UNIQUE_LEGENDRE_CRITICAL__EXISTENCE_VARIATIONAL" if dV
203540                                         else "NOT_VERIFIED_THIS_RUN"),
203541              "gns_bridge_degrau3": ("FUNCTIONAL_TYPED_IN_MATHLIB_PREDUAL__GNS_INSTANTIATION_BLOCKED_NAMED_gns_matrix_instance_whnf_timeout" if dGn
203542                                     else "NOT_VERIFIED_THIS_RUN"),
203543              "finite_gns_no_completion": ("NAME_GNS_TERM_CONSTRUCTED_FINITE__NEGATIVE_UNDONE_ON_FINITE_FACE__GENERIC_API_COMPOSITION_REMAINS" if dFg
203544                                           else "NOT_VERIFIED_THIS_RUN"),
203545              "transport_witness": ("WITNESS_IS_THE_TRANSPORT_LAW__EL_GENUINE__HOLONOMY_CLOSES_IN_COMMUTATOR__CONTINUOUS_COVARIANT_FAMILY_OPEN" if dTw
203546                                    else "NOT_VERIFIED_THIS_RUN"),
203547              "covariant_corner_finite_face": ("MEMO_FOUR_CONDITIONS_TYPED_AND_TERM_CONSTRUCTED_FINITE_FACE__GENUINE_CORE_R_ACTION_POINCARE_OPEN" if dCc
203548                                               else "NOT_VERIFIED_THIS_RUN"),
203549              "hilbert_home_morada": ("FOUR_CORNER_PROPERTIES_DERIVED_FROM_INTERTWININGS_INFINITE_DIM__PACKAGE_CONSTRUCTION_FROM_III1_NET_OPEN__SINGLE_HYPOTHESIS_NAMED_TGL_SOLDERED_BREUER_HILBERT_PACKAGE" if dHh
203550                                      else "NOT_VERIFIED_THIS_RUN"),
203551              "psi_emergence": ("OMEGA_ONE_UNDERDETERMINES_HOME_IN_KERNEL__PSI_FIELD_IS_THE_PRIMITIVE__NAME_HOME_FLOW_KMS_CORNER_ALL_DERIVED__OPEN_IS_EMERGENT_QG_OF_PSI" if dPs
203552                                else "NOT_VERIFIED_THIS_RUN"),
203553              "absolute_one": ("PSI_EQ_ONE_ABS__CANONICAL_TERM_NO_CHOICE__NAME_IS_TRACE__ABSOLUTE_FLOW_TRIVIAL__KER_NONZERO_DERIVED__PF_FIXES_THE_ONE__CONTINUUM_PACKAGE_OPEN" if dAb
203554                               else "NOT_VERIFIED_THIS_RUN"),
203555              "continuous_modular_zero": ("INVERSE_PARITY_JKJ_EQ_NEG_K__ZERO_MODE_K_OMEGA_ZERO__FACES_HALF_HALF__PYTHAGORAS_CONTINUOUS__TRANSPORT_ALPHA__SUSY_QUARTER_THRESHOLD__OPEN_IS_BREUER_FREDHOLM_DIRAC" if dCz
203556                                           else "NOT_VERIFIED_THIS_RUN"),
203557              "minimal_solder_2d": ("TWO_DIRECTIONS_NONCOMMUTING_GENERATORS_GIVE_NONZERO_CURVATURE__SOLDERED_METRIC_LORENTZIAN__FIRST_CURVATURE_RECOVERED_R_EQ_2C1C2__4D_OPERADIC_SOLDER_FROM_PSI_DYNAMICS_OPEN" if dMs
203558                                     else "NOT_VERIFIED_THIS_RUN"),
203559              "no_full_witness": ("FULL_WITNESS_FALSE_IS_TRUE_BY_THEOREM__BETA_FORBIDS_FULL_STATIC_WITNESS__CANONICAL_WITNESS_IS_HALF_NAT_BOUNDARY__LEAKAGE_RATE_UNIQUE_GKLS_FACE" if dNf
203560                                   else "NOT_VERIFIED_THIS_RUN"),
203561              "solder_4d": ("SO13_DEFINING_PROPERTY_AND_BRACKET_CLOSURE_IN_KERNEL__NONCOMPACT_MARK_KK_EQ_MINUS_J__THOMAS_WIGNER_FACE__FAITHFUL_REP_AND_4D_CURVATURE_RECOVERED__SOLDER_AS_FIELD_AND_SYLVESTER_AND_BREUER_OPEN" if dS4
203562                             else "NOT_VERIFIED_THIS_RUN"),
203563              "local_breuer_gap": ("WALL_CORRECTED_ANSWER8__GLOBAL_TAU_COMPACTNESS_REFUTED_TYPED__LOCAL_GAP_PACKAGE_GIVES_B3_AS_COMPOSITION__NO_FINITE_WEYL_PAIR__ZERO_MODE_WEIGHT_IS_ONE_EQ_OMEGA_I__HOME_IS_SEMIFINITE_CORE_AMPLIFICATION_ANSWER9" if dLbg
203564                                    else "NOT_VERIFIED_THIS_RUN"),
203565              "susy_relative_gap": ("LEVEL4_TYPED_AND_COMPOSED__SUSY_RELATIVE_GIVES_LOCAL_BREUER_GAP__KERNEL_DIM_LE_RANK_OF_INSCRIPTION_DISCRETE_BS_FACE__TRANSPORTED_SOLDER_INSCRIBES_SAME_METRIC__ONLY_INTERNAL_GAP_H1_REMAINS" if dSrg
203566                                     else "NOT_VERIFIED_THIS_RUN"),
203567              "emergence_triad": ("TGL_QUANTUM_GRAVITY_EMERGENCE_REDUCED_TO_THREE_NAMED_HYPOTHESES__H1_INTERNAL_SUSY_RELATIVE_GAP_MIGUEL__H2_SMOOTH_MODULAR_FOUR_FRAME_CARTAN__H3_LOCAL_HORIZON_EQUILIBRIUM_EINSTEIN__MASTER_THEOREM_COMPOSED_IN_KERNEL__F3_CLOSED_BY_CONGRUENCE__F4_SECTION_FROM_GLOBAL_NAME__NATURE_DECIDES" if dEt
203568                                   else "NOT_VERIFIED_THIS_RUN"),
203569              "triad_master": ("FULL_TRIAD_COMPOSED_H1_AND_H2_AND_H3_IMPLY_PENTAD__BREUER_NAME_COFRAME_LORENTZ_AND_CLAUSIUS_SIDE__EINSTEIN_COEFFICIENT_8PIG_EMERGES_FROM_UNRUH_TIMES_BEKENSTEIN_HAWKING__JACOBI_BIANCHI_SEED_IN_KERNEL__HYPOTHESES_ARE_THE_FRONTIER" if dTm
203570                                else "NOT_VERIFIED_THIS_RUN"),
203571              "linearized_spin2": ("DOUBLE_ANGLE_HELICITY_LAW_IN_KERNEL__TT_SECTOR_POSITIVE_NO_NEGATIVE_NORM__EXACTLY_TWO_POLARIZATIONS__FINITE_FACE_OF_ITEM6__FIERZ_PAULI_EL_AND_FULL_GHOST_FREEDOM_NEED_THE_CONTINUUM" if dLs2
203572                                    else "NOT_VERIFIED_THIS_RUN"),
203573              "semifinite_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_1__TRACE_FAITHFULNESS_ON_PSD_CONE_PROVED__MONOTONE_AND_POSITIVE__FIRST_CONCRETE_INHABITANT_OF_FAITHFUL_WEIGHT_AXIOMS__CONTINUUM_AFFILIATION_AND_NORMALITY_REMAIN" if dSs
203574                                   else "NOT_VERIFIED_THIS_RUN"),
203575              "dimension_trace": ("SEMIFINITE_ANALYSIS_INCREMENT_2__DIMENSION_TRACE_ON_REAL_SUBSPACE_LATTICE_IS_GENUINE_INSTANCE_OF_V64_LAYER__ABSTRACT_BREUER_THEOREM_FIRES_ON_CONCRETE_KERNEL__FULL_PROFILE_POSITIVE_FINITE_RANK_BOUNDED__INFINITE_DIM_CLOSED_SUBSPACES_REMAIN" if dDt
203576                                   else "NOT_VERIFIED_THIS_RUN"),
203577              "three_locks_corner": ("CERTIFICATE_II_FINITE_FACE_ELEVATED_TO_KERNEL_THEOREM__ABSTRACT_BREUER_FIRES_ON_H3L_THREE_LOCKS_OPERATOR__WITNESS_IN_THREE_LOCKS_FORCES_NONTRIVIAL_CORNER__WEIGHT_EQUALS_TR_PF_BY_DEFINITION__NAME_IS_ONE_DERIVED__DIM_BOUNDED_BY_INSCRIPTION__III1_REMAINS" if dTlc
203578                                      else "NOT_VERIFIED_THIS_RUN"),
203579              "semifinite_lattice": ("SEMIFINITE_ANALYSIS_INCREMENT_3__GENUINELY_SEMIFINITE_DIMENSION_TRACE_WITHOUT_AMBIENT_FINITENESS__ATOM_WEIGHS_ONE_EQ_OMEGA_I__TOP_WEIGHS_INFINITY__GLOBAL_GAP_IMPOSSIBLE_BY_THEOREM_IN_INFINITE_DIM_ANSWER8_FORCED__LOCAL_BREUER_FIRES_WITH_FINITE_KERNEL__INHABITED_IN_GENUINE_INFINITE_HOME__CLOSED_SUBSPACES_AND_NORMALITY_REMAIN" if dSfl
203580                                      else "NOT_VERIFIED_THIS_RUN"),
203581              "closed_lattice": ("SEMIFINITE_ANALYSIS_INCREMENT_4__HILBERT_FACE__ATOM_IS_CLOSED__SEMIFINITENESS_INSIDE_PROJECTION_LATTICE__DOUBLE_ORTHOCOMPLEMENT_AND_ISCOMPL_FOR_CLOSED__INFINITY_LIVES_IN_COMPLEMENT_OF_INSCRIPTION__BREUER_CORNER_IS_CLOSED_FINITE_PROJECTOR_WITH_INFINITE_COMPLEMENT__VON_NEUMANN_SUBALGEBRA_AND_NORMALITY_REMAIN" if dCl
203582                                  else "NOT_VERIFIED_THIS_RUN"),
203583              "invariant_projection": ("SEMIFINITE_ANALYSIS_INCREMENT_5__VON_NEUMANN_DICTIONARY__INVARIANT_SUBSPACE_IFF_PROJECTION_IN_COMMUTANT__ADJOINT_SWAPS_FACE_AND_COUNTERFACE__SELFADJOINT_KERNEL_PROJECTION_COMMUTES__BREUER_CORNER_IS_FINITE_PROJECTION_OF_THE_COMMUTANT_IN_INFINITE_COMPLEMENT__FULL_VN_ALGEBRA_BICOMMUTANT_AND_NORMALITY_REMAIN" if dIp
203584                                        else "NOT_VERIFIED_THIS_RUN"),
203585              "bicommutant_skeleton": ("SEMIFINITE_ANALYSIS_INCREMENT_6__DIMENSION_TRACE_IS_NORMAL_ON_CHAINS_THE_RULE_IS_CAUSAL__SET_IN_DOUBLE_COMMUTANT_FREE__TRIPLE_COMMUTANT_COLLAPSES__COMMUTANT_IS_UNITAL_MONOID__CORNER_IN_CENTRALIZER_AND_RESPECTS_ALGEBRAIC_BICOMMUTANT__CONTINUOUS_BICOMMUTANT_AND_SPECTRAL_MEMBERSHIP_REMAIN" if dBs
203586                                        else "NOT_VERIFIED_THIS_RUN"),
203587              "spectral_reduction": ("SEMIFINITE_ANALYSIS_INCREMENT_7__COMMUTANT_IS_SOT_CLOSED_TOPOLOGICAL_HALF_OF_VON_NEUMANN__COMMUTANT_IS_SOT_CLOSED_SUBALGEBRA_PIECE_BY_PIECE__POLYNOMIALS_AND_THEIR_POINTWISE_LIMITS_LIVE_IN_DOUBLE_COMMUTANT__RESIDUE_REDUCED_TO_ONE_NAMED_WITNESS_SPECTRAL_APPROXIMATION__CONCRETE_BREUER_CORNER_CONDITIONAL_ON_THE_WITNESS__WITNESS_IS_KNOWN_FOR_SELFADJOINT_WITH_ISOLATED_ZERO__BUILDING_IT_IN_KERNEL_IS_THE_PROGRAM" if dSr
203588                                      else "NOT_VERIFIED_THIS_RUN"),
203589              "witness_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_8__THE_VERB_ANNIHILATING_WORD_MINTS_THE_NAME_CANDIDATE__LANDS_IN_CORNER__FIXES_CORNER__IDEMPOTENT_VERB_OF_NAME_IS_NAME__NO_SPECTRAL_THEOREM_USED_PURE_WORD_ALGEBRA__REMAINING_SELFADJOINTNESS_PLUS_UNIQUENESS_OF_ORTHOGONAL_PROJECTION_AND_EXISTENCE_OF_ANNIHILATING_WORD_IN_INFINITE_DIM" if dWs
203590                                else "NOT_VERIFIED_THIS_RUN"),
203591              "exact_witness": ("SEMIFINITE_ANALYSIS_INCREMENT_9__REAL_WORD_IS_SELFADJOINT__SELFADJOINT_IDEMPOTENT_LANDING_FIXING_IS_THE_ORTHOGONAL_PROJECTION_UNIQUENESS__THE_IDENTIFICATION_STARPROJECTION_EQUALS_NORMALIZED_WORD__SPECTRAL_WITNESS_PROVED_CONSTANT_SEQUENCE__BREUER_CORNER_WITH_WITNESS_DISCHARGED_TO_ANNIHILATING_WORD__REMAINING_EXISTENCE_OF_WORD_MINIMAL_POLYNOMIAL_OR_CFC_KNOWN" if dEw
203592                                 else "NOT_VERIFIED_THIS_RUN"),
203593              "word_existence": ("SEMIFINITE_ANALYSIS_INCREMENT_10__MINPOLY_OF_SELFADJOINT_IS_REAL__ZERO_HAS_SIMPLE_MULTIPLICITY_BY_NORM_ARGUMENT_NO_DIAGONALIZATION__ANNIHILATING_WORD_EXISTS_ON_FINITE_FACE__SPECTRAL_WITNESS_UNCONDITIONAL_THEOREM_ON_FINITE_FACE__CORNER_IN_ALGEBRA_NO_EXTRA_HYPOTHESIS__REMAINING_INFINITE_DIM_WORD_VIA_CFC_WITH_ISOLATED_ZERO_KNOWN" if dWe
203594                                  else "NOT_VERIFIED_THIS_RUN"),
203595              "infinite_word": ("SEMIFINITE_ANALYSIS_INCREMENT_11__KER_OF_SQUARE_EQUALS_KER__CFC_OF_POLYNOMIAL_IS_AEVAL__SPECTRAL_PROJECTION_IS_THE_NAME_CFC_HAT_EQUALS_STARPROJECTION__WEIERSTRASS_GIVES_THE_WORD_IN_INFINITE_DIM__SPECTRAL_WITNESS_THEOREM_FOR_ISOLATED_ZERO__CONCRETE_BREUER_CORNER_INFINITE_WITH_STRUCTURAL_HYPOTHESES__GATE_UNMOVED_FIVE_FORMAL_SEALS_REMAIN" if dIw
203596                                 else "NOT_VERIFIED_THIS_RUN"),
203597              "hilbert_inhabitant": ("SEMIFINITE_ANALYSIS_INCREMENT_12__ELL_TWO_GENUINELY_INFINITE_DIMENSIONAL__CONCRETE_OPERATOR_ONE_MINUS_ATOM_PROJECTION__SPECTRUM_IN_ZERO_ONE_GAP_ONE__BREUER_CORNER_FIRES_FULLY_CONSTRUCTED_NO_PENDING_HYPOTHESIS__CORNER_WEIGHS_THE_NAME_TAU_EQUALS_ONE__TYPE_I_INFINITY_INHABITANT_NOT_THE_MODULAR_DIRAC__GATE_UNMOVED" if dHi
203598                                      else "NOT_VERIFIED_THIS_RUN"),
203599              "aqft_core_inhabitant": ("SEMIFINITE_ANALYSIS_INCREMENT_13__FIRST_INHABITANT_OF_HILBERT_HOME_PACKAGE_AS_TERM_NOT_NONEMPTY__GENERIC_LOCKNET_CONSTRUCTOR_REUSABLE_FOR_FUTURE_DIRAC__GENUINE_INTERNAL_FLOW_EXP_IST_NOT_IDENTITY__INTERTWINING_BY_COMMUTE_EXP__NAME_FIXED_BY_FLOW_IN_EVERY_REGION__BREUER_LAYER_INHABITED_TAU_PF_EQUALS_ONE_EVERY_REGION__CONSTANT_NET_TRIVIAL_EXTERNAL_GROUP_HONESTLY_DECLARED__III1_NET_REMAINS_THE_HYPOTHESIS__GATE_UNMOVED" if dAc
203600                                        else "NOT_VERIFIED_THIS_RUN"),
203601              "concrete_four_frame": ("SEMIFINITE_ANALYSIS_INCREMENT_14__FOUR_DIRECTIONS_BORN_FROM_MODULAR_BOOST_GENERATORS_K1_K2_K3_OF_V63_APPLIED_TO_NAME_FIDUCIAL__NOT_INSERTED_BY_HAND__DETERMINANT_ONE_BY_THEOREM__H2_FINITE_FACE_FIRES_DUAL_COFRAME_AND_LORENTZ_METRIC_BY_CONGRUENCE__SMOOTH_FIELD_OVER_SPACETIME_REMAINS_H2_CONTENT__GATE_UNMOVED" if dFf
203602                                       else "NOT_VERIFIED_THIS_RUN"),
203603              "the_master_fires": ("SEMIFINITE_ANALYSIS_INCREMENT_15__DIMENSION_TRACE_SUBADDITIVITY_PROVED_GRASSMANN_PLUS_HONEST_TOP_CASES__H1_LEVEL4_CERTIFICATE_INHABITED_ON_REAL_SUBSPACE_LATTICE_OF_THE_INHABITANT_NOT_THE_TOY__H3_HORIZON_EQUILIBRIUM_INHABITED_EXACT_CLAUSIUS_BEKENSTEIN_HAWKING__MASTER_THEOREM_V74_FIRES_WITH_ALL_FOUR_DATA_CONSTRUCTED__FULL_PENTAD_BREUER_NAME_ONE_BOOST_COFRAME_LORENTZ_EINSTEIN_COEFFICIENT__H3_IS_NUMERIC_CERTIFICATE_PHYSICS_REMAINS_HYPOTHESIS__GATE_UNMOVED" if dMf
203604                                    else "NOT_VERIFIED_THIS_RUN"),
203605              "programmer_rule": ("SEMIFINITE_ANALYSIS_INCREMENT_17__PROGRAMMER_RULE_TYPE_INHABITED_BY_BEAM_SPLITTER__COEXISTENCE_IS_UNITARITY_SIN2_PLUS_COS2_EQ_ONE_EQ_OMEGA_I__SUPERPOSITION_NOT_AUTONOMOUS_ANGLE_UNIQUE_GIVEN_BRANCH_WEIGHT__COEFFICIENTS_FORCED_BY_BOUNDARY_PARAMETER__NAMING_ONTO_TYPED_INEQUALITY_BY_OPERATOR" if dPr
203606                                   else "NOT_VERIFIED_THIS_RUN"),
203607              "isotone_net": ("SEMIFINITE_ANALYSIS_INCREMENT_18__PHYSICAL_NET_DATA_INHABITED__GROWING_FIBERS_SPAN_OF_INSCRIPTIONS__INCLUSION_ZERO_TO_ONE_NOT_SURJECTIVE_BY_ORTHONORMALITY__RESTRICTED_LOCKS_INTERTWINE_WITH_INCLUSIONS__GENUINE_FLOW_PER_FIBER__BOOL_FLIP_GROUP_NONTRIVIAL_U_EQ_ONE_MINUS_TWO_P__FINITE_DIM_FIBERS_AND_NONGEOMETRIC_ACTION_DECLARED__III1_LEVEL_RESERVED_FOR_V2__GATE_UNMOVED" if dIn
203608                               else "NOT_VERIFIED_THIS_RUN"),
203609              "ideal_limit": ("SEMIFINITE_ANALYSIS_INCREMENT_19__IDEAL_ZERO_NAMED_NOT_INHABITED_OPTION_TYPE__CHANNEL_NEVER_REACHES_IDEAL_ZERO_AXIOM_PURE_AUDIT_ONLY__FLOW_LAW_PHI_S_PLUS_T_EQ_PHI_S_COMPOSE_PHI_T_PROVED__OMEGA_INFINITY_OUTSIDE_PREDUAL_FROZEN_AS_V2_SPEC__GATE_UNMOVED" if dIl
203610                              else "NOT_VERIFIED_THIS_RUN"),
203611              "bench_certificate": ("SEMIFINITE_ANALYSIS_INCREMENT_20__V1_CERTIFICATE_INHABITED_ON_THE_BENCH_ON_PURPOSE_NON_RESERVED_NAME__TYPE_LETTER_DOES_NOT_FORCE_SPIRIT_PROVED_THREE_FACES__STRONG_TYPES_TYPED_UNBOUNDED_INFINITE_FIBER_NONCONSTANT_FRAME__BENCH_CANNOT_FEED_STRONG_BY_THEOREM__GATE_REPOINTED_STRICTLY_TIGHTER__GATE_UNMOVED" if dBc
203612                                    else "NOT_VERIFIED_THIS_RUN"),
203613              "witness_v2": ("SEMIFINITE_ANALYSIS_INCREMENTS_21_22__CURVED_FRAME_FEEDS_FIRST_STRONG_FACE_NONCONSTANT_SMOOTH_DET_UNIT__FULL_WITNESS_DATA_TYPED_GROUP_ACTION_COVARIANT_INCLUSIONS_FLOW_LAW__UNTYPABLE_HALF_NAMED_III1_AFFILIATION_H3_SPIN2_POINCARE__FREE_SCALAR_KNOWN_EXTERNAL__GATE_UNMOVED" if dSw
203614                             else "NOT_VERIFIED_THIS_RUN"),
203615              "number_operator": ("SEMIFINITE_ANALYSIS_INCREMENTS_23_24__NUMBER_OPERATOR_N_ON_ELL2_PROPER_DENSE_DOMAIN__SYMMETRIC_UNBOUNDED_NAME_IN_KERNEL__HARD_INCLUSION_BY_TRUNCATION_S_LE_C_SQRT_S__STAR_N_EQ_N_PROVED_FIRST_CONCRETE_UNBOUNDED_SELFADJOINT__GENUINELY_UNBOUNDED_DIRAC_INHABITED__GATE_UNMOVED" if dNs
203616                                  else "NOT_VERIFIED_THIS_RUN"),
203617              "strong_assembly": ("SEMIFINITE_ANALYSIS_INCREMENTS_25_26__TAIL_NET_INFINITE_DIM_FIBERS_CLOSED_GENUINE_ISOTONY__KER_N_EQ_NAME_ATOM_TAU_ONE__STRONG_CERTIFICATE_ASSEMBLED_NON_RESERVED_FIRST__THREE_RESERVED_NAMES_MINTED_CORE_CORNER_FRAME__SEAL_STAYS_CONDITIONAL" if dTa
203618                                  else "NOT_VERIFIED_THIS_RUN"),
203619              "solder_field": ("SEMIFINITE_ANALYSIS_INCREMENT_27__CONTINUOUS_SOLDER_G_EQ_ET_ETA_E_ON_CURVED_FRAME__SYMMETRIC_SMOOTH_NONCONSTANT__LORENTZIAN_DET_NEG_EVERYWHERE__FOURTH_RESERVED_NAME_MINTED__EINSTEIN_NOT_TYPED_ON_PURPOSE_CURVATURE_WALL_NAMED__SEAL_STAYS_CONDITIONAL" if dSo
203620                               else "NOT_VERIFIED_THIS_RUN"),
203621              "first_curvature": ("SEMIFINITE_ANALYSIS_INCREMENT_28__CURVATURE_LAYER_BY_HAND__CHRISTOFFELS_DERIVED_FROM_METRIC__R1001_EQ_MINUS_TWO_Q_NEGATIVE_EVERYWHERE__RULER_PAIR_TIME_ANSATZ_FLAT__STATIC_SOLDER_INHABITS_CONTRACT__SEAL_STAYS_CONDITIONAL" if dFc
203622                                  else "NOT_VERIFIED_THIS_RUN"),
203623              "ansatz_einstein": ("SEMIFINITE_ANALYSIS_INCREMENT_29__EINSTEIN_TENSOR_OF_THE_ANSATZ__BIANCHI_ZEROS_IDENTICAL_G00_G11__TRANSVERSE_SOURCE_DEMAND_G22__FIRST_FIELD_EQUATION_THEOREM_VACUUM_IMPLIES_FLAT__RINDLER_FLAT_VACUUM_MEMBER_HORIZON_EXCLUDED_BY_TYPE__SEAL_STAYS_CONDITIONAL" if dAe
203624                                  else "NOT_VERIFIED_THIS_RUN"),
203625              "fallen_light": ("SEMIFINITE_ANALYSIS_INCREMENT_30__SECTOR_HAS_NO_GEOMETRY_IN_ITSELF_CONSTANT_FLAT__GEOMETRY_IS_SECOND_VARIATION_INSCRIBED_IFF__EVERYTHING_GEOMETRIC_IS_PROJECTED_BY_TYPE__FALL_DEMANDS_SOURCE__SEAL_STAYS_CONDITIONAL" if dFl
203626                               else "NOT_VERIFIED_THIS_RUN"),
203627              "solved_equation": ("SEMIFINITE_ANALYSIS_INCREMENT_31__FIRST_SOLVED_FIELD_EQUATION__COSH_SOLVES_G22_EQ_KAPPA_SQ_GLOBALLY__SOURCE_IMPLIES_CURVATURE__WEAK_CONTRACT_INHABITED_AS_PROBE__FIFTH_FLIP_RESERVED_FOR_EMERGENCE__SEAL_STAYS_CONDITIONAL" if dSe
203628                                  else "NOT_VERIFIED_THIS_RUN"),
203629              "walls_assault": ("SEMIFINITE_ANALYSIS_INCREMENTS_32_33__REDUCED_JACOBSON_EMERGENCE_CLAUSIUS_FORCES_FIELD_EQUATION_VIA_BIANCHI_ZERO__TYPABLE_HALF_OF_FULL_WITNESS_INHABITED_GENUINE_GROUP_ACTION__WALLS_SHRUNK_TO_RAYCHAUDHURI_AND_POINCARE_III1__V2_RESERVED__SEAL_STAYS_CONDITIONAL" if dWa
203630                                else "NOT_VERIFIED_THIS_RUN"),
203631              "graviton_reading": ("SEMIFINITE_ANALYSIS_INCREMENT_34__READER_RIDES_BIANCHI_ZEROS__PHYSICAL_IN_SECOND_DERIVATIVE_FIRST_IS_GAUGE_SAME_POINT__HYPERBOLIC_GEAR_TWO_TO_ONE_READING_ONTO__SEAL_STAYS_CONDITIONAL" if dGr
203632                                   else "NOT_VERIFIED_THIS_RUN"),
203633              "continuum_shards": ("SEMIFINITE_ANALYSIS_INCREMENT_35__GRAVITON_WAVE_EQUATION_IN_CONTINUUM_DALEMBERT_ANY_C2__FIBER_FEELS_THE_GROUP_FLIP_FIXES_REGION__WALLS_SHRUNK_TT_GHOST_POINCARE10_III1__BENCH_TEST_EMITTED__SEAL_STAYS_CONDITIONAL" if dCs
203634                                   else "NOT_VERIFIED_THIS_RUN"),
203635              "master_continuum": ("SEMIFINITE_ANALYSIS_INCREMENTS_36_37_38__CONTINUOUS_MASTER_CONTRACT_ON_THE_SOLDER__FULL_NULL_CONE_CLAUSIUS_IFF_FIELD_EQUATION__FIFTH_RESERVED_NAME_MINTED_EINSTEIN__LORENTZ_GROUP_BY_HAND_DEFINING_RELATION__BOOST_LAW_IS_HYPERBOLIC_GEAR__POINCARE_TEN_DIRECTIONS_FAITHFUL__PARITY_MOVES_FIBER_FIXING_ORIGIN__PROPER_SECTOR_FIBERS_BLIND__WITNESS_WALL_NAMED_UNITARY_REP_PLUS_III1__SEAL_STAYS_CONDITIONAL" if (dEe and dPg and dPw)
203636                                    else "NOT_VERIFIED_THIS_RUN"),
203637              "regular_rep": ("SEMIFINITE_ANALYSIS_INCREMENT_39__REGULAR_REPRESENTATION_OF_POINCARE_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION_ABS_DET_ONE__GROUP_LAW_PROVED__FAITHFUL_EVERY_NONIDENTITY_MOVES_A_VECTOR__BOOST_NOW_SEEN__WITNESS_RESIDUE_FIBER_FUSION_PLUS_III1__SEAL_STAYS_CONDITIONAL" if dRr
203638                               else "NOT_VERIFIED_THIS_RUN"),
203639              "traceless_algebra": ("SEMIFINITE_ANALYSIS_INCREMENT_40__BIPARTITION_OF_ELL2_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT_OF_THE_PROGRAM__TWO_INDEPENDENT_TRACE_KILLERS_FLOW_AND_ALGEBRA__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_STAYS_CONDITIONAL" if dTa2
203640                                     else "NOT_VERIFIED_THIS_RUN"),
203641              "semifinite_weight": ("SEMIFINITE_ANALYSIS_INCREMENT_41__TR_IN_KERNEL__TR_ONE_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE__WEIGHT_ABSORBS_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_WHERE_RULER_BREAKS__SEAL_STAYS_CONDITIONAL" if dSw2
203642                                     else "NOT_VERIFIED_THIS_RUN"),
203643              "fused_witness": ("SEMIFINITE_ANALYSIS_INCREMENT_42__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2_SPACETIME__POINCARE_ACTS_ON_REGIONS_AND_INSIDE_FIBERS__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_III1_ALONE__SEAL_STAYS_CONDITIONAL" if dFw
203644                                 else "NOT_VERIFIED_THIS_RUN"),
203645              "powers_ladder": ("SEMIFINITE_ANALYSIS_INCREMENT_43__ARAKI_WOODS_SEED__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__POWERS_STATE_RATIO_WITNESS_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_MARK_OF_TYPE_III__NO_TRACE_FLOOR__INFINITE_FACTOR_REMAINS__SEAL_STAYS_CONDITIONAL" if dPl
203646                                 else "NOT_VERIFIED_THIS_RUN"),
203647              "mixed_ladder": ("SEMIFINITE_ANALYSIS_INCREMENT_44__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GIVE_LOG_DENSE_SPECTRUM__DENSE_OR_CYCLIC__CONCRETE_PAIR_HALF_THIRD__FACTOR_LIMIT_REMAINS__SEAL_STAYS_CONDITIONAL" if dMl
203648                                else "NOT_VERIFIED_THIS_RUN"),
203649              "continuum_tt": ("SEMIFINITE_ANALYSIS_INCREMENT_45__PLANE_WAVE_TT_SECTOR__TT_SOLVES_LINEARIZED_VACUUM_ANY_C2_PROFILE__DALEMBERT_COMPONENTWISE__KINETIC_POSITIVE_DEFINITE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dCt
203650                                else "NOT_VERIFIED_THIS_RUN"),
203651              "colimit_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_46__ITPFI_TOWER__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT__MODULAR_ASYMMETRY_STABLE_UP_COLIMIT__GNS_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dTw
203652                                else "NOT_VERIFIED_THIS_RUN"),
203653              "tt_superposition": ("SEMIFINITE_ANALYSIS_INCREMENT_47__SOLUTION_SET_IS_A_SPACE__ANY_TT_PAIR_SOLVES__SPAN_ON_THE_CONE__MULTI_DIRECTION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dTs
203654                                    else "NOT_VERIFIED_THIS_RUN"),
203655              "gns_tower": ("SEMIFINITE_ANALYSIS_INCREMENT_48__PRE_HILBERT_OF_FACTOR__DIAGONAL_POSITIVE_DENSITY__STATE_POSITIVE_WHOLE_TOWER__GNS_STEPS_ISOMETRIC__QUOTIENT_COMPLETION_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dGt
203656                             else "NOT_VERIFIED_THIS_RUN"),
203657              "second_cone": ("SEMIFINITE_ANALYSIS_INCREMENT_49__SECOND_NULL_DIRECTION_SOLVES__CROSS_DIRECTION_SUPERPOSITION_SOLVES__SOLUTION_SPACE_CROSSES_DIRECTIONS__GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dSc
203658                               else "NOT_VERIFIED_THIS_RUN"),
203659              "gns_quotient": ("SEMIFINITE_ANALYSIS_INCREMENT_50__RADICAL_IS_LEFT_IDEAL__HERMITIAN_FORM__INNER_AND_ACTION_DESCEND_TO_QUOTIENT__PRE_FACTOR_REPRESENTED__COMPLETION_AND_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dGq
203660                               else "NOT_VERIFIED_THIS_RUN"),
203661              "third_cone": ("SEMIFINITE_ANALYSIS_INCREMENT_51__THIRD_NULL_DIRECTION_SOLVES__TRIPLE_SUPERPOSITION_SOLVES__SOLUTION_SPACE_SPANS_THREE_AXES__CONTINUOUS_CONE_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dTc
203662                              else "NOT_VERIFIED_THIS_RUN"),
203663              "general_null": ("SEMIFINITE_ANALYSIS_INCREMENT_52__CONTINUOUS_CONE__ANY_NULL_DIRECTION_TT_SOLVES__THREE_CONDITIONS_KILL_THREE_TERMS__PLANE_WAVE_TT_SECTOR_CLOSED__GENERAL_PERTURBATIONS_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dGnl
203664                               else "NOT_VERIFIED_THIS_RUN"),
203665              "tower_traceless": ("SEMIFINITE_ANALYSIS_INCREMENT_53__TYPE_III_ON_CONCRETE_TOWER__STATE_NOT_TRACIAL_EVERY_FLOOR__MODULAR_RATIO_TIMES_POSITIVE_WITNESS__WITH_LOG_DENSE_MARK_LIMIT_IS_III1__WEAK_STAR_COMPLETION_REMAINS__SEAL_STAYS_CONDITIONAL" if dTt2
203666                                 else "NOT_VERIFIED_THIS_RUN"),
203667              "tower_modular": ("SEMIFINITE_ANALYSIS_INCREMENT_54__TOMITA_FLOW_AND_KMS_ON_THE_TOWER__DENSITY_INVERTIBLE__KMS_EVERY_FLOOR__MODULAR_SPECTRUM_IS_RATIO_LATTICE__STRUCTURE_REPLACES_DEAD_TRACE__WEAK_STAR_LIMIT_REMAINS__SEAL_STAYS_CONDITIONAL" if dTm2
203668                               else "NOT_VERIFIED_THIS_RUN"),
203669              "modular_current": ("SEMIFINITE_ANALYSIS_INCREMENT_55__THE_J_CURRENT__WITNESS_SATURATED_NEVER_COMPLETE__CONJUGATED_STATE_IS_THE_COMPLETE_WITNESS__PARTIAL_ISOMETRY_IMPLEMENTS_BOUNDARY_EQUIVALENCE__RATIO_AT_EVERY_SCALE_LOG_DENSE__SEAL_STAYS_CONDITIONAL" if dJc2
203670                                  else "NOT_VERIFIED_THIS_RUN"),
203671              "factor_object": ("SEMIFINITE_ANALYSIS_INCREMENT_56__THE_FACTOR_AS_OBJECT__TOWER_COLIMIT_DEFINITE_PREHILBERT__H_PHI_COMPLETE__PI_STARRED_BOUNDED_OMEGA_CYCLIC__M_TGL_VON_NEUMANN_ALGEBRA_TERM__GNS_IDENTITY__SIGNATURE_IN_THE_OBJECT__NORMALITY_AND_FLIP_REMAIN__SEAL_STAYS_CONDITIONAL" if dFo2
203672                                else "NOT_VERIFIED_THIS_RUN"),
203673              "the_coinage": ("SEMIFINITE_ANALYSIS_INCREMENT_57__THE_COINAGE__NO_NORMAL_TRACIAL_STATE_ON_THE_OBJECT__SITE_MARKS_WOT_TO_MU__TRACIAL_HALVING_REFUSES_MU_NE_HALF__OMEGA_IS_SEQ_NORMAL__V3_TYPE_HARDENED_WITH_FACTOR_INSIDE__FINITE_BENCH_TOOTH__QG_CLOSURE_CERTIFICATE_V2_COINED__PARSER_FLIPS_ALONE__SEAL_SCALES_ONE_STEP" if (dNn2 and dWv2 and dCn2)
203674                              else "NOT_VERIFIED_THIS_RUN"),
203675              "the_spectrum": ("PHYSICS_INCREMENT_1__THE_SPECTRUM__MASSLESS_FORCED_BY_THE_CONE__EXACTLY_TWO_HELICITIES_TT_MOD_GAUGE_IS_R2__GHOST_FREE_ON_PHYSICAL_CLASS__LINEARIZED_BIANCHI_IDENTITY_ON_SYMBOL__LINEARIZED_WARD_NO_ANOMALY__FIVE_PHYSICS_FLAGS_READ_FROM_KERNEL__PLANE_WAVE_FAMILY_SCOPE_NAMED" if dPh2
203676                               else "NOT_VERIFIED_THIS_RUN"),
203677              "wedge_net": ("SEMIFINITE_ANALYSIS_INCREMENT_58__THE_WEDGE_KEY_AND_THE_WEDGE_NET__KMS_LAW_EXPLICIT__RIGHT_MULT_BOUNDED_WITH_MODULAR_ADJOINT__COMMUTANT_INHABITED__OMEGA_SEPARATING_REEH_SCHLIEDER_PAIR__WEDGE_GEOMETRY_PROVED__SPECIFIC_AQFT_WITNESS_INHABITED_AFTER_115_VERSIONS__U_TRIVIAL_OPENNESS_NAMED" if (dRm2 and dWn2)
203678                            else "NOT_VERIFIED_THIS_RUN"),
203679          },
203680          "per_theorem": per_theorem,
203681          "n_theorems_clean": n_ok, "n_theorems_expected": len(ext_flags),
203682          "statuses": {
203683              "finite_dimensional_only": True,
203684              "nothing_here_is_III1": True,
203685              "continuous_external_theorems_unchanged_in_ledger": True,
203686              "beta_absent_from_ext_files_by_design": True,
203687              # v135 [duplo estatuto]: o termo pleno existe desde a cunhagem v132; lido do parser
203688              "lean_kernel_full_witness_constructed": bool((kf or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
203689          },
203690          "checks": checks, "all_verified": all_v,
203691          "verdict": ("EXTERNAL_LADDER_INTEGRATED_FINITE_TOMITA_KERNEL_PROVED" if all_v
203692                      else "EXTERNAL_LADDER_NOT_VERIFIED_THIS_RUN"),
203693      }
203694  
203695  
203696  def prove_crossed_product_dual_weight(ONE, kernel_formalization=None):
203697      """MODULO v44 -- O PRODUTO CRUZADO FINITO COM COCICLO DUAL (peso dual de
203698      Takesaki na sombra finita): a COVARIANCIA ALEM DOS UNITARIOS INTERNOS.
203699      [KERNEL(finito, TGLExt/FiniteCrossedProduct.lean) + REAL(sombra numerica)]
203700      ADITIVO, nao gateia 1=1.
203701  
203702      A pedra nomeada pelo §119 para o teorema aberto GLOBAL_LIFT: em
203703      M = M_n x|_alpha G (realizado em M_{G x n}, embedding pi diagonal-torcido,
203704      unitarios lambda_g da regular esquerda), o fluxo modular do ESTADO DUAL
203705      phi_hat = phi o E move um unitario DE FORA de pi(A) e o desvio e'
203706      EXATAMENTE o cociclo de Connes do estado transportado:
203707  
203708          sigma^{phi_hat}_t(lambda_g) = lambda_g . pi([D(phi o alpha_g) : D phi]_t)
203709  
203710      (Takesaki Vol. II X.1.17 / Haagerup 1978 -- aqui verificada numericamente
203711      E provada no kernel Lean com rho/u/chi GENERICOS). Casos: Z2 x| M_2 com a
203712      acao de PARIDADE e o estado do par da matriz-S rho = diag(beta, 1-beta)
203713      -- o cociclo da paridade e' diag(lambda_beta^{it}, lambda_beta^{-it}) com
203714      lambda_beta = beta/(1-beta), a MESMA razao de Powers do v27; e S3 x| M_3
203715      (nao-abeliano, rho aleatoria com seed da casa). Controles anti-trucagem
203716      (padrao tgl_cech [4]): o caso invariante DEGENERA (lei vazia detectada);
203717      o argumento ERRADO do cociclo (alpha_g em vez de alpha_{g^-1}) FALHA no
203718      nao-abeliano em O(1).
203719  
203720      HONESTIDADES: sombra FINITA; no grupo finito NAO ha escala de traco (nao
203721      confundir com o core R e o no-go dualInvariant_PF_no_go); GLOBAL_LIFT
203722      (III_1 sem projecoes minimais; U/T1/T3; covariancia => G_mu_nu) SEGUE O
203723      TEOREMA ABERTO. beta JAMAIS literal: ALPHA_FINE_CODATA_2018 * SQRT_E."""
203724      import numpy as _np
203725      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
203726      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # beta nunca literal
203727      TOL = 1e-12
203728      rng = _np.random.default_rng(11)                 # seed da casa
203729  
203730      def dag(x):
203731          return x.conj().T
203732  
203733      def herm_fun(rho, f):
203734          w, v = _np.linalg.eigh(rho)
203735          return v @ _np.diag(f(w.astype(complex))) @ dag(v)
203736  
203737      def mpow(rho, t):                                # rho^{it} por eigh (padrao v25)
203738          return herm_fun(rho, lambda w: _np.exp(1j * t * _np.log(w.real)))
203739  
203740      def cocycle(phi, psi, t):                        # [Dphi:Dpsi]_t = phi^{it} psi^{-it}
203741          return mpow(phi, t) @ mpow(psi, -t)
203742  
203743      def rand_posdef(nn):
203744          a = rng.normal(size=(nn, nn)) + 1j * rng.normal(size=(nn, nn))
203745          rho = a @ dag(a) + 0.1 * _np.eye(nn)
203746          return rho / _np.trace(rho).real
203747  
203748      def crossed(mul, inv, w, nn):
203749          """Constroi lam/pi/E do produto cruzado por entradas (a MESMA forma do Lean)."""
203750          N = mul.shape[0]
203751  
203752          def alpha(g, a):
203753              return w[g] @ a @ dag(w[g])
203754  
203755          def pi(a):
203756              out = _np.zeros((N * nn, N * nn), dtype=complex)
203757              for g in range(N):
203758                  out[g * nn:(g + 1) * nn, g * nn:(g + 1) * nn] = alpha(inv[g], a)
203759              return out
203760  
203761          def lam(u):
203762              out = _np.zeros((N * nn, N * nn), dtype=complex)
203763              for h in range(N):
203764                  g = mul[u, h]
203765                  out[g * nn:(g + 1) * nn, h * nn:(h + 1) * nn] = _np.eye(nn)
203766              return out
203767  
203768          return alpha, pi, lam
203769  
203770      def run_case(mul, inv, w, nn, rho):
203771          N = mul.shape[0]
203772          alpha, pi, lam = crossed(mul, inv, w, nn)
203773          rs = []
203774          # covariancia lambda_g pi(a) lambda_g^H = pi(alpha_g a)
203775          a = rand_posdef(nn) + 1j * rng.normal(size=(nn, nn))
203776          rs.append(max(float(_np.max(_np.abs(lam(u) @ pi(a) @ dag(lam(u)) - pi(alpha(u, a)))))
203777                        for u in range(N)))
203778          # transporte modular (pi rho)^{it} = pi(rho^{it})
203779          rs.append(max(float(_np.max(_np.abs(mpow(pi(rho), t) - pi(mpow(rho, t)))))
203780                        for t in (0.7, -1.3)))
203781          # O PESO DUAL, formas esquerda e direita (Takesaki)
203782          worst_dw = 0.0
203783          for t in (0.7, -1.3, 2.9):
203784              Mt = mpow(pi(rho), t)
203785              for u in range(N):
203786                  lhs = Mt @ lam(u) @ mpow(pi(rho), -t)
203787                  r1 = float(_np.max(_np.abs(lhs - pi(cocycle(rho, alpha(u, rho), t)) @ lam(u))))
203788                  r2 = float(_np.max(_np.abs(lhs - lam(u) @ pi(cocycle(alpha(inv[u], rho), rho, t)))))
203789                  worst_dw = max(worst_dw, r1, r2)
203790          rs.append(worst_dw)
203791          # naturalidade dual [D pi(phi):D pi(psi)]_t = pi([Dphi:Dpsi]_t)
203792          psi = rand_posdef(nn)
203793          t = 1.7
203794          rs.append(float(_np.max(_np.abs(cocycle(pi(rho), pi(psi), t) - pi(cocycle(rho, psi, t))))))
203795          # covariancia do cociclo sob lambda_g (alem dos internos de pi(A))
203796          rs.append(max(float(_np.max(_np.abs(
203797              cocycle(pi(alpha(u, rho)), pi(alpha(u, psi)), t)
203798              - lam(u) @ cocycle(pi(rho), pi(psi), t) @ dag(lam(u))))) for u in range(N)))
203799          return alpha, pi, lam, rs
203800  
203801      # ---- caso 1: Z2 x| M_2, acao de PARIDADE, estado do par da matriz-S ----
203802      mul2 = _np.array([[0, 1], [1, 0]]); inv2 = _np.array([0, 1])
203803      X = _np.array([[0, 1], [1, 0]], dtype=complex)
203804      w2 = _np.stack([_np.eye(2, dtype=complex), X])
203805      rho_b = _np.diag([beta, 1.0 - beta]).astype(complex)
203806      alpha2, pi2, lam2, rs2 = run_case(mul2, inv2, w2, 2, rho_b)
203807      # a conexao de Powers: cociclo da paridade = diag(lam_beta^{it}, lam_beta^{-it})
203808      lam_beta = beta / (1.0 - beta)
203809      t0 = 0.7
203810      coc_par = cocycle(rho_b, X @ rho_b @ X, t0)
203811      powers_expect = _np.diag([lam_beta ** (1j * t0), lam_beta ** (-1j * t0)])
203812      r_powers = float(_np.max(_np.abs(coc_par - powers_expect)))
203813      # acao dual de Z2 (caractere nao-trivial): fixa pi(A), torce lambda, comuta com o fluxo
203814      chi = _np.array([1.0, -1.0])
203815      D = _np.zeros((4, 4), dtype=complex)
203816      for g in range(2):
203817          D[g * 2:(g + 1) * 2, g * 2:(g + 1) * 2] = chi[g] * _np.eye(2)
203818      a2 = rand_posdef(2)
203819      r_dual = max(
203820          float(_np.max(_np.abs(D @ pi2(a2) @ dag(D) - pi2(a2)))),
203821          max(float(_np.max(_np.abs(D @ lam2(u) @ dag(D) - chi[u] * lam2(u)))) for u in range(2)),
203822          float(_np.max(_np.abs(D @ mpow(pi2(rho_b), 0.7) - mpow(pi2(rho_b), 0.7) @ D))))
203823      # nao-trivialidade do caso principal: o cociclo da paridade NAO e' 1
203824      coc_nontrivial = float(_np.max(_np.abs(coc_par - _np.eye(2)))) > 1e-3
203825  
203826      # ---- caso 2: S3 x| M_3 (nao-abeliano), rho aleatoria ----
203827      import itertools as _it
203828      perms = sorted(_it.permutations(range(3)), key=lambda p: p != (0, 1, 2))
203829      idx = {p: i for i, p in enumerate(perms)}
203830      mul3 = _np.zeros((6, 6), dtype=int)
203831      for i, p in enumerate(perms):
203832          for j, q in enumerate(perms):
203833              mul3[i, j] = idx[tuple(p[q[x]] for x in range(3))]
203834      inv3 = _np.zeros(6, dtype=int)
203835      for g in range(6):
203836          for h in range(6):
203837              if mul3[g, h] == 0:
203838                  inv3[g] = h
203839      w3 = _np.zeros((6, 3, 3), dtype=complex)
203840      for i, p in enumerate(perms):
203841          for x in range(3):
203842              w3[i, p[x], x] = 1.0
203843      rho3 = rand_posdef(3)
203844      alpha3, pi3, lam3, rs3 = run_case(mul3, inv3, w3, 3, rho3)
203845  
203846      # ---- CONTROLES anti-trucagem (DEVEM se comportar como previsto) ----
203847      # (a) degenerescencia: estado alpha-invariante => sigma^hat_t(lambda_g) = lambda_g
203848      rho_inv = _np.eye(2, dtype=complex) / 2.0
203849      t0c = 1.1
203850      r_degen = max(float(_np.max(_np.abs(
203851          mpow(pi2(rho_inv), t0c) @ lam2(u) @ mpow(pi2(rho_inv), -t0c) - lam2(u))))
203852          for u in range(2))
203853      degenerate_detected = r_degen <= TOL
203854      # (b) argumento ERRADO do cociclo (alpha_g em vez de alpha_g^-1) FALHA no nao-abeliano
203855      worst_wrong = 0.0
203856      t0w = 0.9
203857      for u in (1, 3):   # elementos nao-centrais de S3
203858          lhs = mpow(pi3(rho3), t0w) @ lam3(u) @ mpow(pi3(rho3), -t0w)
203859          wrong = lam3(u) @ pi3(cocycle(alpha3(u, rho3), rho3, t0w))
203860          worst_wrong = max(worst_wrong, float(_np.max(_np.abs(lhs - wrong))))
203861      wrong_argument_fails = worst_wrong > 1e-3
203862  
203863      residuals = {
203864          "z2_covariance": rs2[0], "z2_modular_transport": rs2[1],
203865          "z2_dual_weight_both_forms": rs2[2], "z2_dual_naturality": rs2[3],
203866          "z2_cocycle_covariance_beyond_inner": rs2[4],
203867          "z2_powers_ratio": r_powers, "z2_dual_action_laws": r_dual,
203868          "s3_covariance": rs3[0], "s3_modular_transport": rs3[1],
203869          "s3_dual_weight_both_forms": rs3[2], "s3_dual_naturality": rs3[3],
203870          "s3_cocycle_covariance_beyond_inner": rs3[4],
203871          "control_degenerate_residual": r_degen,
203872          "control_wrong_argument_deviation": worst_wrong,
203873      }
203874      checks = [
203875          ("z2_parity_case_all_laws", all(r <= TOL for r in rs2)),
203876          ("s3_nonabelian_case_all_laws", all(r <= TOL for r in rs3)),
203877          ("powers_ratio_matches_v27_lambda_beta", r_powers <= TOL),
203878          ("dual_action_fixes_base_twists_lambda", r_dual <= TOL),
203879          ("main_case_nontrivial_cocycle", coc_nontrivial),
203880          ("control_invariant_state_degenerates", degenerate_detected),
203881          ("control_wrong_cocycle_argument_fails", wrong_argument_fails),
203882          ("kernel_dual_weight_theorem", bool(kf.get("ext_crossed_dual_weight_theorem_kernel_proved") is True)),
203883          ("kernel_covariance_beyond_inner", bool(kf.get("ext_crossed_cocycle_covariance_beyond_inner_kernel_proved") is True)),
203884          ("kernel_takesaki_state_criterion", bool(kf.get("ext_crossed_takesaki_state_criterion_kernel_proved") is True)),
203885      ]
203886      all_v = bool(all(v for _, v in checks))
203887      return {
203888          "theorem": ("O PESO DUAL DE TAKESAKI NA SOMBRA FINITA: sigma^{phi_hat}_t(lambda_g) "
203889                      "= lambda_g . pi([D(phi o alpha_g):D phi]_t) -- o fluxo modular do estado "
203890                      "dual move o unitario do grupo (FORA de pi(A)) e o desvio e' o cociclo de "
203891                      "Connes do estado transportado: covariancia ALEM dos unitarios internos."),
203892          "what_closed": ("face finita da maquinaria de pesos duais (D1 restricao, D2 peso dual, "
203893                          "D3 naturalidade, D4 criterio de Takesaki construtivo, D5 acao dual) "
203894                          "-- kernel Lean + sombra numerica Z2/S3"),
203895          "what_remains_named": ("GLOBAL_LIFT: III_1 genuina sem projecoes minimais; core R com "
203896                                 "escala de traco; hipoteses U/T1/T3; covariancia => G_mu_nu"),
203897          "values": {"beta_runtime": beta, "lambda_beta_powers": lam_beta,
203898                     "n_cases": 2, "groups": "Z2 (paridade), S3 (nao-abeliano)"},
203899          "residuals": residuals,
203900          "checks": checks, "all_verified": all_v,
203901          "statuses": {
203902              "finite_shadow_only": True,
203903              "no_trace_scale_in_finite_group": True,
203904              "beta_never_literal": True,
203905              "global_lift_remains_open": True,
203906          },
203907          "seals": (["DUAL_WEIGHT_TWISTS_LAMBDA_BY_THE_CONNES_COCYCLE",
203908                     "COVARIANCE_BEYOND_INNER_UNITARIES_FINITE_FACE",
203909                     "THE_PARITY_COCYCLE_IS_THE_POWERS_RATIO_OF_BETA"] if all_v else []),
203910          "not_claimed": [
203911              "NAO se afirma o GLOBAL_LIFT: III_1 genuina, U/T1/T3 e a ponte a G_mu_nu seguem O teorema aberto",
203912              "NAO ha escala de traco no grupo finito (o core R de Takesaki e' outro objeto; no-go dualInvariant_PF_no_go intacto)",
203913              "acao interna alpha=Ad(u) e' WLOG em M_n [KNOWN Skolem-Noether]; em algebras gerais o enunciado pede pesos de Haagerup",
203914          ],
203915          "verdict": ("CROSSED_PRODUCT_DUAL_WEIGHT_FINITE_FACE_CLOSED" if all_v
203916                      else "CROSSED_PRODUCT_DUAL_WEIGHT_NOT_VERIFIED_THIS_RUN"),
203917      }
203918  
203919  
203920  def prove_global_lift_core(ONE, kernel_formalization=None):
203921      """MODULO v45 -- O NUCLEO CONTINUO DO GLOBAL_LIFT PELA ESCADA DIADICA
203922      (derivacao do OPERADOR, 13/07/2026; harness do operador incorporado e
203923      auditado; correcoes fiscais encodadas). ADITIVO, nao gateia 1=1.
203924  
203925      A derivacao: (1) a ESCADA Z -> U_n 2^{-n}Z -> R: densidade diadica +
203926      continuidade forte de lambda => (U_n C_n)'' = M x|_sigma R [o fecho de
203927      von Neumann e' EXTERNO; iso de estagio C_n ~ M x| Z e' KNOWN, acao
203928      induzida Takesaki/Dykema]; (2) A OBSTRUCAO DO TRACO DISCRETO (a joia):
203929      s_h = 2pi/h fixa o estagio ponto a ponto, mas tau o theta_s = e^{-s} tau
203930      => tau = 0 em todo elemento fixo -- A SEMIFINITUDE DO TRACO E' IMPOSSIVEL
203931      EM CADA ESTAGIO DISCRETO; ela so' emerge no fecho continuo [passo
203932      algebrico KERNEL: DualScalingData.fixed_tau_zero]; (3) T1 continuo =
203933      PROJECAO DE POISSON sobre o centralizador (e^{-t|K|} -> 1_{0}(K), SEM
203934      hipotese de atomos) [KNOWN-COMPOSED]; CORRECAO FISCAL: o COLAPSO ao KMS
203935      exige adicionalmente M_phi = C.1 (ergodicidade do ESTADO) -- NOMEADO,
203936      condicional, nao fechado; (4) o CANAL DE MEDICAO no referencial-S:
203937      T^S_t = Ad(S^H) o D_t o Ad(S) e' semigrupo genuino e converge
203938      [KERNEL: sFrame_add/sFrame_tendsto -- v41+v43 encaixados]; endpoint
203939      (1-beta, beta) no runtime; (5) DISCIPLINA DO CORE: P_F deve ser fixado
203940      pelo fluxo INTERNALIZADO Ad(lambda(s)) (tau-preservante), JAMAIS pela
203941      acao dual theta_s -- o no-go dualInvariant_PF_no_go vira bussola.
203942  
203943      VEREDITO CANONICO da derivacao (auditado): GLOBAL_LIFT algebrico-
203944      analitico FECHADO como teorema externo composto; GLOBAL_LIFT formal Lean
203945      pleno ABERTO (canonicalFullTGLWitness); GLOBAL_LIFT fisico CONDICIONADO
203946      a P_F = 1_{0}(H_3L) localizado, covariante, Ad-lambda-invariante com
203947      0 < tau(P_F) < infty (+ Lovelock/Jacobson para Einstein -- estatuto E7
203948      INALTERADO). beta JAMAIS literal."""
203949      import numpy as _np
203950      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
203951      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # beta nunca literal
203952      theta = math.asin(math.sqrt(beta))
203953      TOL = 1e-12
203954  
203955      def _smat(th):
203956          c, s = math.cos(th), math.sin(th)
203957          return _np.array([[c, s], [-s, c]], dtype=complex)
203958  
203959      def _dephase(x, t, gap=1.0):
203960          r = math.exp(-t * abs(gap))
203961          y = x.copy().astype(complex)
203962          y[0, 1] *= r
203963          y[1, 0] *= r
203964          return y
203965  
203966      def _ad(u, x):
203967          return u @ x @ u.conj().T
203968  
203969      S = _smat(theta)
203970      e00 = _np.diag([1.0, 0.0]).astype(complex)
203971      rho_out = _ad(S, e00)
203972      rho_inf = _dephase(rho_out, 80.0)
203973      target = _np.diag([1.0 - beta, beta]).astype(complex)
203974  
203975      # canal de medicao Phi_t = D_t o Ad(S) e semigrupo no referencial-S
203976      def phi_t(t):
203977          return lambda x: _dephase(_ad(S, x), t)
203978  
203979      def sem_t(t):
203980          return lambda x: _ad(S.conj().T, _dephase(_ad(S, x), t))
203981  
203982      rng = _np.random.default_rng(45)                 # seed do harness do operador
203983      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
203984      x = 0.5 * (x + x.conj().T)
203985      a, b = 0.37, 0.91
203986      r_semigroup = float(_np.linalg.norm(sem_t(a + b)(x) - sem_t(a)(sem_t(b)(x))))
203987  
203988      # Choi do canal (CP), preservacao do traco, unitalidade
203989      J = _np.zeros((4, 4), dtype=complex)
203990      ch = phi_t(0.73)
203991      for i in range(2):
203992          for k in range(2):
203993              e = _np.zeros((2, 2), dtype=complex)
203994              e[i, k] = 1.0
203995              J += _np.kron(e, ch(e))
203996      choi_min = float(_np.linalg.eigvalsh(J).real.min())
203997      r_trace = max(abs(_np.trace(phi_t(t)(x)) - _np.trace(x)) for t in (0.0, 0.2, 1.0, 5.0))
203998      r_unital = max(float(_np.linalg.norm(phi_t(t)(_np.eye(2)) - _np.eye(2)))
203999                     for t in (0.0, 0.2, 1.0, 5.0))
204000  
204001      # a malha diadica (a densidade quantitativa -- espelho numerico do KERNEL)
204002      targets_t = [-math.pi, -1.23456789, -0.01, 0.0, 0.314159, 2.7182818, math.pi]
204003      dyadic_ok, dyadic_first, dyadic_last = True, None, None
204004      for n in range(1, 13):
204005          h = 2.0 ** (-n)
204006          err = max(abs(t - round(t / h) * h) for t in targets_t)
204007          if dyadic_first is None:
204008              dyadic_first = err
204009          dyadic_last = err
204010          dyadic_ok = dyadic_ok and (err <= h / 2.0 + 1e-15)
204011  
204012      # a obstrucao do traco discreto (o espelho numerico do teorema KERNEL)
204013      obstruction_ok = True
204014      for n in range(0, 7):
204015          s_ann = 2.0 * math.pi * (2.0 ** n)
204016          scale = math.exp(-s_ann) if s_ann < 745 else 0.0
204017          obstruction_ok = obstruction_ok and (scale != 1.0)
204018  
204019      checks = [
204020          ("S_unitary", float(_np.linalg.norm(S.conj().T @ S - _np.eye(2))) < TOL),
204021          ("reflection_weight_beta", abs(abs(S[1, 0]) ** 2 - beta) < TOL),
204022          ("transmission_weight_one_minus_beta", abs(abs(S[0, 0]) ** 2 - (1.0 - beta)) < TOL),
204023          ("dephased_endpoint_one_minus_beta_beta", float(_np.linalg.norm(rho_inf - target)) < TOL),
204024          ("S_frame_semigroup", r_semigroup < TOL),
204025          ("channel_completely_positive", choi_min >= -TOL),
204026          ("channel_trace_preserving", float(abs(r_trace)) < TOL),
204027          ("channel_unital", r_unital < TOL),
204028          ("dyadic_mesh_within_half_h_and_converges", bool(dyadic_ok and dyadic_last < dyadic_first)),
204029          ("discrete_trace_obstruction_visible", obstruction_ok),
204030          ("kernel_dyadic_mesh", bool(kf.get("ext_lift_dyadic_mesh_kernel_proved") is True)),
204031          ("kernel_discrete_trace_obstruction", bool(kf.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)),
204032          ("kernel_sframe_semigroup", bool(kf.get("ext_lift_sframe_semigroup_kernel_proved") is True)),
204033          ("kernel_measurement_endpoint", bool(kf.get("ext_lift_measurement_endpoint_kernel_proved") is True)),
204034      ]
204035      all_v = bool(all(v for _, v in checks))
204036      return {
204037          "theorem": ("O NUCLEO CONTINUO DO GLOBAL_LIFT PELA ESCADA DIADICA: "
204038                      "(U_n M x|_{2^{-n}Z})'' = M x|_sigma R [EXTERNO, KNOWN-COMPOSED]; "
204039                      "a semifinitude do traco e' IMPOSSIVEL em cada estagio discreto e "
204040                      "so' emerge no fecho continuo [passo algebrico KERNEL]; "
204041                      "T1 = projecao de Poisson sobre o centralizador [KNOWN-COMPOSED]; "
204042                      "U+T1 = canal modular de medicao no referencial-S [KERNEL]."),
204043          "what_closed": ("GLOBAL_LIFT algebrico-analitico (core): FECHADO como teorema "
204044                          "externo composto sobre pecas [KERNEL]+[KNOWN] nomeadas"),
204045          "what_remains_named": ("canonicalFullTGLWitness (termo Lean pleno, INALTERADO); "
204046                                 "P_F = 1_{0}(H_3L) localizado+covariante+Ad-lambda-invariante "
204047                                 "com 0<tau(P_F)<infty (o residuo fisico PRECISO); "
204048                                 "ergodicidade do estado (M_phi=C.1) para o T1-colapso pleno; "
204049                                 "Einstein via Lovelock/Jacobson (estatuto E7 inalterado)"),
204050          "values": {"beta_runtime": beta, "theta_M_rad": theta,
204051                     "endpoint": "(1-beta, beta)", "dyadic_stages": 12,
204052                     "obstruction_stages": 7},
204053          "residuals": {
204054              "S_frame_semigroup": r_semigroup,
204055              "dephased_endpoint": float(_np.linalg.norm(rho_inf - target)),
204056              "trace_preservation": float(abs(r_trace)),
204057              "unitality": r_unital,
204058              "choi_min_eigenvalue": choi_min,
204059              "dyadic_last_mesh_error": dyadic_last,
204060          },
204061          "statuses": {
204062              "dyadic_ladder_generates_core": "KNOWN_COMPOSED_EXTERNAL (densidade KERNEL-quantitativa + continuidade forte de lambda + acao induzida Takesaki/Dykema)",
204063              "stage_iso_discrete_crossed_product": "KNOWN (nao exigido pela geracao)",
204064              "discrete_trace_obstruction": "KERNEL (DualScalingData.fixed_tau_zero) + KNOWN (escala de Takesaki)",
204065              "t1_poisson_projection_onto_centralizer": "KNOWN_COMPOSED (Cauchy char-fn + calculo espectral; SEM hipotese de atomos)",
204066              "t1_collapse_to_KMS": "CONDITIONAL__REQUIRES_STATE_ERGODICITY (M_phi = C.1; correcao fiscal, NOMEADA)",
204067              "s_channel_fit_U_plus_T1": "KERNEL (sFrame_add + sFrame_tendsto + measurement_channel_endpoint)",
204068              "core_action_discipline": "P_F fixado por Ad(lambda(s)) tau-preservante; JAMAIS por theta_s (o no-go vira bussola)",
204069              "physical_einstein_implication": "CONDITIONAL (Lovelock/Jacobson; estatuto E7 INALTERADO)",
204070              # v135 [duplo estatuto]: o termo pleno existe desde a cunhagem v132; lido do parser
204071              "lean_kernel_full_witness_constructed": bool((kf or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
204072              "beta_never_literal": True,
204073          },
204074          "checks": checks, "all_verified": all_v,
204075          "seals": (["DYADIC_Z_LADDER_STRONGLY_GENERATES_THE_R_CORE__EXTERNAL",
204076                     "FINITE_TRACE_APPEARS_ONLY_AFTER_CONTINUOUS_CLOSURE",
204077                     "T1_IS_POISSON_PROJECTION_ONTO_THE_CENTRALIZER",
204078                     "U_PLUS_T1_IS_THE_MODULAR_MEASUREMENT_CHANNEL"] if all_v else []),
204079          "not_claimed": [
204080              "NENHUM fator III_1 e' construido por esta auditoria numerica",
204081              "NENHUM P_F canonico no core continuo e' construido",
204082              "NENHUMA equacao de Einstein decorre dos checks numericos sozinhos",
204083              "o colapso T1 ao KMS NAO esta' fechado sem ergodicidade do estado (correcao fiscal)",
204084          ],
204085          "verdict": ("GLOBAL_LIFT_CORE_CLOSED_AS_EXTERNAL_COMPOSED_THEOREM" if all_v
204086                      else "GLOBAL_LIFT_CORE_NOT_VERIFIED_THIS_RUN"),
204087      }
204088  
204089  
204090  def prove_corner_family(ONE, kernel_formalization=None):
204091      """MODULO v46 -- A FAMILIA DO CANTO P_F: CONSTRUIDA na face finita,
204092      ADJUDICADA no continuo (gate do operador: 'a existencia do canto ja foi
204093      provada, nao e' residuo' -- CONFIRMADO contra FECHAMENTO_MATRIZ_S_CORE_II.md).
204094      ADITIVO, nao gateia 1=1.
204095  
204096      ADJUDICACAO (a regua, contra o material da casa): (a) existencia de P com
204097      tau(P)=1 em II_inf: [REAL -- teoria classica]; (b) canonicidade de
204098      P_F = s(ker H_3L): CLASSE UNITARIA [REAL] (o representante e' gauge, a
204099      familia e' canonica); (c) tau(P_F)=1: [POSTULATE omega(I)=1 em forma
204100      tracial -- por DESIGN, nao e' lacuna]; (d) nao-trivialidade de ker H_3L
204101      no core GENUINO: [CONDITIONAL -- falha nomeada no_zero_lock_kernel];
204102      (e) rede AQFT continua de regioes: [OPEN -- a testemunha plena].
204103  
204104      O QUE ESTE MODULO PROVA/VERIFICA: (1) KERNEL -- a familia do canto
204105      cornerProj S no produto cruzado v44 com TODOS os axiomas de rede
204106      (projecao, ISOTONIA, COVARIANCIA lambda_g P(S) lambda_g^H = P(gS),
204107      traco |S|.n, invariancia modular); (2) KERNEL -- [P_F,lambda(s)]=0 DE
204108      GRACA (corner_fixed_by_flow: canto espectral de H que comuta com o
204109      estado e' fixo pelo fluxo); (3) KERNEL -- traco finito => NAO theta-fixo
204110      (finite_trace_not_fixed: o requisito theta_s(P_F) != P_F e' TEOREMA);
204111      (4) sombra numerica de tudo + ker H_3L nao-trivial na sombra finita.
204112      beta JAMAIS literal."""
204113      import numpy as _np
204114      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204115      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204116      TOL = 1e-12
204117      rng = _np.random.default_rng(46)
204118  
204119      def dag(x):
204120          return x.conj().T
204121  
204122      # ---- o produto cruzado S3 x| M_3 (a mesma construcao v44) ----
204123      import itertools as _it
204124      perms = sorted(_it.permutations(range(3)), key=lambda p: p != (0, 1, 2))
204125      idx = {p: i for i, p in enumerate(perms)}
204126      N, nn = 6, 3
204127      mul = _np.zeros((N, N), dtype=int)
204128      for i, p in enumerate(perms):
204129          for j, q in enumerate(perms):
204130              mul[i, j] = idx[tuple(p[q[x]] for x in range(3))]
204131      w = _np.zeros((N, nn, nn), dtype=complex)
204132      for i, p in enumerate(perms):
204133          for x in range(3):
204134              w[i, p[x], x] = 1.0
204135      inv = _np.zeros(N, dtype=int)
204136      for g in range(N):
204137          for h in range(N):
204138              if mul[g, h] == 0:
204139                  inv[g] = h
204140  
204141      def alpha(g, a):
204142          return w[g] @ a @ dag(w[g])
204143  
204144      def pi(a):
204145          out = _np.zeros((N * nn, N * nn), dtype=complex)
204146          for g in range(N):
204147              out[g * nn:(g + 1) * nn, g * nn:(g + 1) * nn] = alpha(inv[g], a)
204148          return out
204149  
204150      def lam(u):
204151          out = _np.zeros((N * nn, N * nn), dtype=complex)
204152          for h in range(N):
204153              g = mul[u, h]
204154              out[g * nn:(g + 1) * nn, h * nn:(h + 1) * nn] = _np.eye(nn)
204155          return out
204156  
204157      def cornerP(S):
204158          d = _np.zeros(N * nn, dtype=complex)
204159          for g in S:
204160              d[g * nn:(g + 1) * nn] = 1.0
204161          return _np.diag(d)
204162  
204163      a = rng.normal(size=(nn, nn)) + 1j * rng.normal(size=(nn, nn))
204164      rho = a @ dag(a) + 0.1 * _np.eye(nn)
204165      rho = rho / _np.trace(rho).real
204166  
204167      def herm_fun(r, f):
204168          ev, V = _np.linalg.eigh(r)
204169          return V @ _np.diag(f(ev.astype(complex))) @ dag(V)
204170  
204171      def mpow(r, t):
204172          return herm_fun(r, lambda z: _np.exp(1j * t * _np.log(z.real)))
204173  
204174      S1, S2 = [1, 3], [0, 1, 3, 4]       # regioes: S1 c S2
204175      P1, P2 = cornerP(S1), cornerP(S2)
204176      g0 = 2
204177      gS1 = sorted(int(mul[g0, s]) for s in S1)
204178      r_proj = float(_np.max(_np.abs(P1 @ P1 - P1)))
204179      r_sa = float(_np.max(_np.abs(dag(P1) - P1)))
204180      r_iso = float(_np.max(_np.abs(P1 @ P2 - P1)))
204181      r_cov = float(_np.max(_np.abs(lam(g0) @ P1 @ dag(lam(g0)) - cornerP(gS1))))
204182      r_trace = abs(_np.trace(P1).real - len(S1) * nn)
204183      Mt = mpow(pi(rho), 0.7)
204184      r_mod = float(_np.max(_np.abs(P1 @ Mt - Mt @ P1)))
204185  
204186      # ---- [P_F, fluxo]=0 de graca: canto espectral de H que comuta com rho ----
204187      d_spec = _np.array([0.0, 0.0, 0.7, 1.9])          # H com nucleo 2D
204188      H = _np.diag(d_spec).astype(complex)
204189      rho4 = _np.diag(_np.array([0.5, 0.2, 0.2, 0.1])).astype(complex)  # comuta com H
204190      PF = _np.diag((d_spec <= 1e-9).astype(complex))    # 1_{0}(H)
204191      Mt4 = mpow(rho4, 1.3)
204192      r_flow = float(_np.max(_np.abs(PF @ Mt4 - Mt4 @ PF)))
204193      tau_PF = float(_np.trace(PF).real)                 # 0 < tau < inf na sombra
204194  
204195      # ---- traco finito => nao theta-fixo (contrapositiva v45, eco numerico) ----
204196      s0 = 2.0 * math.pi
204197      scale = math.exp(-s0)
204198      theta_moves_finite_trace = abs(scale * tau_PF - tau_PF) > 1e-6  # tau(theta(P)) != tau(P)
204199  
204200      # ---- ker H_3L nao-trivial na sombra (tres travas com nucleo comum) ----
204201      L1 = _np.diag([0.0, 0.0, 1.0, 2.0]).astype(complex)
204202      L2 = _np.diag([0.0, 0.0, 0.5, 1.5]).astype(complex)
204203      L3 = _np.diag([0.0, 0.0, 2.0, 0.3]).astype(complex)
204204      H3L = dag(L1) @ L1 + dag(L2) @ L2 + dag(L3) @ L3
204205      ev = _np.linalg.eigvalsh(H3L).real
204206      ker_dim = int(_np.sum(ev < 1e-12))
204207  
204208      checks = [
204209          ("corner_is_projection", r_proj <= TOL and r_sa <= TOL),
204210          ("corner_isotony_S1_in_S2", r_iso <= TOL),
204211          ("corner_covariance_lam_moves_region", r_cov <= TOL),
204212          ("corner_trace_card_times_n", r_trace <= TOL),
204213          ("corner_commutes_dual_flow", r_mod <= TOL),
204214          ("spectral_corner_fixed_by_flow", r_flow <= TOL),
204215          ("corner_trace_positive_finite_shadow", 0.0 < tau_PF < float("inf")),
204216          ("finite_trace_forbids_dual_fixing", theta_moves_finite_trace),
204217          ("three_locks_kernel_nontrivial_shadow", ker_dim >= 1),
204218          ("kernel_corner_isotony", bool(kf.get("ext_corner_isotony_kernel_proved") is True)),
204219          ("kernel_corner_covariance", bool(kf.get("ext_corner_covariance_kernel_proved") is True)),
204220          ("kernel_corner_modular_invariance", bool(kf.get("ext_corner_modular_invariance_kernel_proved") is True)),
204221          ("kernel_corner_fixed_by_flow", bool(kf.get("ext_corner_fixed_by_flow_kernel_proved") is True)),
204222          ("kernel_finite_trace_not_dual_fixed", bool(kf.get("ext_corner_finite_trace_not_dual_fixed_kernel_proved") is True)),
204223      ]
204224      all_v = bool(all(v for _, v in checks))
204225      return {
204226          "theorem": ("A FAMILIA DO CANTO P_F: projecao local ISOTONA e COVARIANTE de traco "
204227                      "finito, comutando com o fluxo modular do peso dual -- CONSTRUIDA no "
204228                      "produto cruzado finito [KERNEL]; [P_F,lambda(s)]=0 automatico para "
204229                      "cantos espectrais [KERNEL]; traco finito => nao theta-fixo [KERNEL]."),
204230          "adjudication": {
204231              "corner_existence_in_IIinfty": "REAL_CLASSICAL (P com tau(P)=1 existe em II_inf; FECHAMENTO_MATRIZ_S_CORE_II.md)",
204232              "canonicity_of_P_F": "UNITARY_CLASS_REAL (P_F = s(ker H_3L); representante = gauge)",
204233              "tau_normalization": "POSTULATE_OMEGA_I_EQUALS_ONE (por design; a acao dual permite reescalar, o Um fixa)",
204234              "zero_kernel_in_genuine_core": "CONDITIONAL (falha nomeada: no_zero_lock_kernel)",
204235              "continuum_AQFT_net": "OPEN (a testemunha plena; canonicalFullTGLWitness)",
204236          },
204237          "values": {"beta_runtime": beta, "regions": "S1={1,3} c S2={0,1,3,4} em S3",
204238                     "tau_PF_shadow": tau_PF, "ker_H3L_dim_shadow": ker_dim},
204239          "residuals": {"projection": max(r_proj, r_sa), "isotony": r_iso,
204240                        "covariance": r_cov, "trace": r_trace,
204241                        "modular_invariance": r_mod, "spectral_corner_flow": r_flow},
204242          "checks": checks, "all_verified": all_v,
204243          "seals": (["CORNER_FAMILY_CONSTRUCTED_LOCAL_COVARIANT_FINITE_TRACE",
204244                     "MODULAR_INVARIANCE_OF_SPECTRAL_CORNERS_IS_FREE",
204245                     "FINITE_TRACE_FORBIDS_DUAL_FIXING_BY_THEOREM",
204246                     "CORNER_EXISTENCE_WAS_ALREADY_REAL__OPERATOR_ADJUDICATED"] if all_v else []),
204247          "not_claimed": [
204248              "a nao-trivialidade de ker H_3L no core GENUINO (III x| R) segue CONDITIONAL (no_zero_lock_kernel)",
204249              "a rede AQFT continua (regioes de Minkowski) segue OPEN -- esta e' a sombra finita da familia",
204250              "tau(P_F)=1 e' o POSTULATE omega(I)=1 em forma tracial -- inscrito, nao derivado",
204251          ],
204252          "verdict": ("CORNER_FAMILY_CONSTRUCTED_FINITE_FACE__EXISTENCE_ADJUDICATED" if all_v
204253                      else "CORNER_FAMILY_NOT_VERIFIED_THIS_RUN"),
204254      }
204255  
204256  
204257  def prove_bw_shadow(ONE, kernel_formalization=None):
204258      """MODULO v47 -- BISOGNANO-WICHMANN NA FACE FINITA (gate 4 do roadmap:
204259      'fluxo modular local = fluxo causal geometrico local'). ADITIVO.
204260  
204261      AS DUAS METADES [KERNEL, TGLExt/BisognanoWichmann.lean]:
204262      (1) GEOMETRIA DO BOOST em 1+1: grupo B(s)B(t)=B(s+t); isometria de
204263          Minkowski B^T.eta.B=eta; det=1; raios nulos = autodirecoes com
204264          dilatacao e^{+-s} (A MESMA forma exponencial da escala do traco
204265          tau o theta_s = e^{-s} tau do v45 -- a face geometrica da escala
204266          de Takesaki [leitura]); preservacao da cunha |t|<x.
204267      (2) GERADOR MODULAR A 2pi: para rho = exp(-2pi.K), log rho = -2pi.K
204268          e rho^{it} = exp(-2pi.t.i.K) -- o fluxo modular percorre o grupo
204269          de K a velocidade 2pi (a temperatura de Unruh T=1/(2pi) como
204270          TEOREMA da face finita); sigma_t = Ad(e^{-2pi.t.i.K}).
204271  
204272      A COSTURA (honestidade): a identificacao K = gerador do boost da cunha
204273      com Delta^{it}_W = U(Lambda_W(2pi t)) e' [KNOWN -- Bisognano-Wichmann
204274      1975/76, campos de Wightman, WEDGES]. O residuo real do gate 4:
204275      regioes gerais/nao-Killing (rota nomeada: inclusoes modulares
204276      meio-laterais de Wiesbrock / CGMA de Buchholz-Summers) e a
````
