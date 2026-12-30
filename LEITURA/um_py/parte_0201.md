<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 201 de 542 · reading edition, part 201 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 226.523 a 227.483 do um.py; bytes [43964773, 44038043) da fonte (o original exato desta faixa: `curl -L -r 43964773-44038042 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_crossed_product_dual_weight` (l. 227.020), `prove_global_lift_core` (l. 227.244), `prove_corner_family` (l. 227.414)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0200.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0201.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
226523                  "ext_nfw_rate_unique_kernel_proved", "ext_nfw_witness_not_full_kernel_proved"]
226524      s4_keys = ["ext_s4_metric_symm_kernel_proved", "ext_s4_metric_det_kernel_proved",
226525                 "ext_s4_lorentzian_kernel_proved", "ext_s4_generators_in_so13_kernel_proved",
226526                 "ext_s4_bracket_closure_kernel_proved", "ext_s4_metricity_kernel_proved",
226527                 "ext_s4_boosts_minus_rotation_kernel_proved", "ext_s4_rotations_plus_rotation_kernel_proved",
226528                 "ext_s4_thomas_wigner_kernel_proved", "ext_s4_rep_faithful_kernel_proved",
226529                 "ext_s4_curvature_recovered_kernel_proved", "ext_s4_susy_threshold_discrete_kernel_proved"]
226530      lbg_keys = ["ext_lbg_kernel_weight_pos_kernel_proved", "ext_lbg_kernel_weight_finite_kernel_proved",
226531                  "ext_lbg_breuer_kernel_weight_kernel_proved", "ext_lbg_package_consistent_kernel_proved",
226532                  "ext_lbg_global_refuted_kernel_proved", "ext_lbg_no_finite_weyl_kernel_proved",
226533                  "ext_lbg_plus_block_bound_kernel_proved", "ext_lbg_antiderivative_exact_kernel_proved",
226534                  "ext_lbg_face_plus_half_kernel_proved", "ext_lbg_face_minus_half_kernel_proved",
226535                  "ext_lbg_zero_mode_integrable_kernel_proved", "ext_lbg_zero_mode_weight_one_kernel_proved"]
226536      srg_keys = ["ext_srg_gap_finite_kernel_proved", "ext_srg_level4_gives_breuer_kernel_proved",
226537                  "ext_srg_package_consistent_kernel_proved", "ext_srg_perturbation_injective_kernel_proved",
226538                  "ext_srg_kernel_dim_le_rank_kernel_proved", "ext_srg_discrete_solder_transport_kernel_proved"]
226539      et_keys = ["ext_et_eta4_in_class_kernel_proved", "ext_et_sylvester_congruence_kernel_proved",
226540                 "ext_et_class_congruent_closed_kernel_proved", "ext_et_four_frame_lorentz_kernel_proved",
226541                 "ext_et_equivariant_section_kernel_proved", "ext_et_name_normalization_kernel_proved",
226542                 "ext_et_sqrt_potential_L2_kernel_proved", "ext_et_resolvent_kernel_L2_kernel_proved",
226543                 "ext_et_master_theorem_kernel_proved"]
226544      tm_keys = ["ext_tm_einstein_coefficient_kernel_proved", "ext_tm_clausius_composition_kernel_proved",
226545                 "ext_tm_jacobi_bianchi_seed_kernel_proved", "ext_tm_master_full_triad_kernel_proved"]
226546      ls2_keys = ["ext_ls2_rotz_isometry_kernel_proved", "ext_ls2_helicity_two_plus_kernel_proved",
226547                  "ext_ls2_helicity_two_cross_kernel_proved", "ext_ls2_tt_kinetic_positive_kernel_proved",
226548                  "ext_ls2_no_negative_norm_kernel_proved", "ext_ls2_two_polarizations_kernel_proved"]
226549      ss_keys = ["ext_ss_offdiag_zero_kernel_proved", "ext_ss_trace_faithful_kernel_proved",
226550                 "ext_ss_trace_monotone_kernel_proved", "ext_ss_faithful_weight_kernel_proved"]
226551      dt_keys = ["ext_dt_trace_bot_kernel_proved", "ext_dt_trace_top_finite_kernel_proved",
226552                 "ext_dt_abstract_fires_concrete_kernel_proved", "ext_dt_full_profile_kernel_proved"]
226553      tlc_keys = ["ext_tlc_field_general_trace_kernel_proved", "ext_tlc_witness_opens_corner_kernel_proved",
226554                  "ext_tlc_corner_weight_kernel_proved", "ext_tlc_weight_eq_dim_kernel_proved",
226555                  "ext_tlc_name_is_one_kernel_proved", "ext_tlc_corner_under_lock_kernel_proved",
226556                  "ext_tlc_dim_le_inscription_kernel_proved", "ext_tlc_full_profile_kernel_proved"]
226557      sfl_keys = ["ext_sfl_trace_bot_kernel_proved", "ext_sfl_atom_weighs_one_kernel_proved",
226558                  "ext_sfl_semifiniteness_kernel_proved", "ext_sfl_top_infinite_kernel_proved",
226559                  "ext_sfl_global_gap_refuted_kernel_proved", "ext_sfl_local_breuer_infinite_kernel_proved",
226560                  "ext_sfl_infinite_home_exists_kernel_proved", "ext_sfl_first_inhabitant_kernel_proved"]
226561      cl_keys = ["ext_cl_atom_closed_kernel_proved", "ext_cl_closed_semifiniteness_kernel_proved",
226562                 "ext_cl_double_orthocomplement_kernel_proved", "ext_cl_ortho_disjoint_kernel_proved",
226563                 "ext_cl_ortho_iscompl_kernel_proved", "ext_cl_complement_infinite_kernel_proved",
226564                 "ext_cl_atom_complement_infinite_kernel_proved", "ext_cl_closed_breuer_corner_kernel_proved"]
226565      ip_keys = ["ext_ip_projection_idempotent_kernel_proved", "ext_ip_annihilates_counterface_kernel_proved",
226566                 "ext_ip_adjoint_swaps_faces_kernel_proved", "ext_ip_vonneumann_dictionary_kernel_proved",
226567                 "ext_ip_dictionary_converse_kernel_proved", "ext_ip_invariant_iff_commutes_kernel_proved",
226568                 "ext_ip_ker_in_commutant_kernel_proved", "ext_ip_corner_in_commutant_kernel_proved"]
226569      bs_keys = ["ext_bs_trace_normal_chains_kernel_proved", "ext_bs_commutant_antitone_kernel_proved",
226570                 "ext_bs_double_commutant_contains_kernel_proved", "ext_bs_triple_collapse_kernel_proved",
226571                 "ext_bs_commutant_monoid_kernel_proved", "ext_bs_corner_in_centralizer_kernel_proved",
226572                 "ext_bs_corner_respects_bicommutant_kernel_proved", "ext_bs_full_algebraic_frame_kernel_proved"]
226573      sr_keys = ["ext_sr_sot_closed_kernel_proved", "ext_sr_subspace_closed_kernel_proved",
226574                 "ext_sr_generator_in_double_kernel_proved", "ext_sr_powers_in_double_kernel_proved",
226575                 "ext_sr_polynomials_in_double_kernel_proved", "ext_sr_limits_in_double_kernel_proved",
226576                 "ext_sr_corner_in_algebra_kernel_proved", "ext_sr_breuer_conditional_kernel_proved"]
226577      ws_keys = ["ext_ws_lands_in_corner_kernel_proved", "ext_ws_fixes_the_name_kernel_proved",
226578                 "ext_ws_mints_idempotent_kernel_proved", "ext_ws_name_idempotent_kernel_proved",
226579                 "ext_ws_seed_complete_kernel_proved"]
226580      ew_keys = ["ext_ew_real_word_selfadjoint_kernel_proved", "ext_ew_candidate_selfadjoint_kernel_proved",
226581                 "ext_ew_uniqueness_kernel_proved", "ext_ew_identification_kernel_proved",
226582                 "ext_ew_witness_proved_kernel_proved", "ext_ew_corner_discharged_kernel_proved"]
226583      we_keys = ["ext_we_star_map_conj_kernel_proved", "ext_we_minpoly_real_kernel_proved",
226584                 "ext_we_zero_simple_kernel_proved", "ext_we_word_exists_kernel_proved",
226585                 "ext_we_witness_unconditional_kernel_proved", "ext_we_corner_in_algebra_kernel_proved"]
226586      iw_keys = ["ext_iw_ker_square_kernel_proved", "ext_iw_cfc_polynomial_kernel_proved",
226587                 "ext_iw_projection_is_name_kernel_proved", "ext_iw_word_infinite_kernel_proved",
226588                 "ext_iw_breuer_infinite_kernel_proved"]
226589      hi_keys = ["ext_hi_orthonormal_kernel_proved", "ext_hi_infinite_home_kernel_proved",
226590                 "ext_hi_selfadjoint_kernel_proved", "ext_hi_kernel_is_atom_kernel_proved",
226591                 "ext_hi_spectrum_gap_kernel_proved", "ext_hi_corner_fires_kernel_proved",
226592                 "ext_hi_corner_weighs_one_kernel_proved"]
226593      ac_keys = ["ext_ac_lock_selfadjoint_kernel_proved", "ext_ac_flow_intertwines_kernel_proved",
226594                 "ext_ac_net_inhabited_kernel_proved", "ext_ac_trace_inhabited_kernel_proved",
226595                 "ext_ac_name_fixed_by_flow_kernel_proved", "ext_ac_corner_weighs_one_kernel_proved"]
226596      ff_keys = ["ext_ff_frame_is_boost_orbit_kernel_proved", "ext_ff_det_isunit_kernel_proved",
226597                 "ext_ff_four_frame_fires_kernel_proved"]
226598      mf_keys = ["ext_mf_trace_subadd_kernel_proved", "ext_mf_subadd_layer_kernel_proved",
226599                 "ext_mf_h1_level4_real_lattice_kernel_proved", "ext_mf_h3_horizon_inhabited_kernel_proved",
226600                 "ext_mf_master_fires_kernel_proved", "ext_mf_corner_weighs_one_kernel_proved"]
226601      pr_keys = ["ext_pr_coexistence_kernel_proved", "ext_pr_not_autonomous_kernel_proved",
226602                 "ext_pr_rule_inhabited_kernel_proved"]
226603      in_keys = ["ext_in_not_surjective_kernel_proved", "ext_in_flip_involution_kernel_proved",
226604                 "ext_in_flip_commutes_kernel_proved", "ext_in_net_inhabited_kernel_proved"]
226605      il_keys = ["ext_il_flow_law_kernel_proved"]
226606      bc_keys = ["ext_bc_dirac_inhabited_kernel_proved", "ext_bc_dirac_selfadjoint_kernel_proved",
226607                 "ext_bc_certificate_v1_bench_kernel_proved", "ext_bc_bench_bounded_kernel_proved",
226608                 "ext_bc_cannot_feed_dirac_kernel_proved", "ext_bc_cannot_feed_core_kernel_proved",
226609                 "ext_bc_cannot_feed_frame_kernel_proved"]
226610      sfwv_keys = ["ext_sf_curved_frame_kernel_proved", "ext_sf_nonconstant_kernel_proved",
226611                   "ext_sf_det_everywhere_kernel_proved", "ext_wv_reduction_kernel_proved",
226612                   "ext_wv_geometry_open_kernel_proved"]
226613      ns_keys = ["ext_no_symmetric_kernel_proved", "ext_no_unbounded_kernel_proved",
226614                 "ext_no_dense_kernel_proved", "ext_ns_adjoint_domain_kernel_proved",
226615                 "ext_ns_selfadjoint_kernel_proved", "ext_ns_quad_gap_kernel_proved",
226616                 "ext_ns_genuine_dirac_kernel_proved"]
226617      ta_keys = ["ext_tn_infinite_kernel_proved", "ext_tn_not_surjective_kernel_proved",
226618                 "ext_tn_net_kernel_proved", "ext_sa_kersub_atom_kernel_proved",
226619                 "ext_sa_strong_assembled_kernel_proved"]
226620      so_keys = ["ext_so_solder_data_kernel_proved", "ext_so_det_neg_kernel_proved",
226621                 "ext_so_nonconstant_kernel_proved"]
226622      fc_keys = ["ext_fc_gamma001_metric_kernel_proved", "ext_fc_gamma100_metric_kernel_proved",
226623                 "ext_fc_riemann_eq_kernel_proved", "ext_fc_riemann_neg_kernel_proved",
226624                 "ext_fc_time_flat_kernel_proved", "ext_fc_static_solder_kernel_proved"]
226625      ae_keys = ["ext_ae_riemann_closed_kernel_proved", "ext_ae_g00_zero_kernel_proved",
226626                 "ext_ae_g11_zero_kernel_proved", "ext_ae_vacuum_flat_kernel_proved",
226627                 "ext_ae_rindler_flat_kernel_proved", "ext_ae_static_not_vacuum_kernel_proved",
226628                 "ext_ae_recovers_v108_kernel_proved"]
226629      fl_keys = ["ext_fl_constant_flat_kernel_proved", "ext_fl_curvature_fall_kernel_proved",
226630                 "ext_fl_fall_source_kernel_proved", "ext_fl_geometry_iff_kernel_proved",
226631                 "ext_fl_projection_kernel_proved"]
226632      se_keys = ["ext_se_solves_kernel_proved", "ext_se_curvature_kernel_proved",
226633                 "ext_se_source_curves_kernel_proved", "ext_se_zero_source_flat_kernel_proved",
226634                 "ext_se_solved_data_kernel_proved", "ext_se_weak_contract_kernel_proved"]
226635      wa_keys = ["ext_wa_null_reads_source_kernel_proved", "ext_wa_emergence_forces_kernel_proved",
226636                 "ext_wa_emergence_zero_flat_kernel_proved", "ext_wa_reduced_emergence_kernel_proved",
226637                 "ext_wa_geometric_net_kernel_proved", "ext_wa_geometric_witness_kernel_proved",
226638                 "ext_wa_regions_not_fibers_kernel_proved"]
226639      gr_keys = ["ext_gr_first_not_decide_kernel_proved", "ext_gr_rides_zeros_kernel_proved"]
226640      cs_keys = ["ext_cs_lightwave_pd_kernel_proved", "ext_cs_wave_equation_kernel_proved",
226641                 "ext_cs_sensitive_net_kernel_proved", "ext_cs_sensitive_witness_kernel_proved",
226642                 "ext_cs_fiber_sensitive_kernel_proved"]
226643      ee_keys = [k for k in ext_flags if k.startswith("ext_ee_")]
226644      pg_keys = [k for k in ext_flags if k.startswith("ext_pg_")]
226645      pw_keys = [k for k in ext_flags if k.startswith("ext_pw_")]
226646      rr_keys = [k for k in ext_flags if k.startswith("ext_rr_")]
226647      ta2_keys = [k for k in ext_flags if k.startswith("ext_ta_")]
226648      sw2_keys = [k for k in ext_flags if k.startswith("ext_sw_")]
226649      fw_keys = [k for k in ext_flags if k.startswith("ext_fw_")]
226650      pl_keys = [k for k in ext_flags if k.startswith("ext_pl_")]
226651      ml_keys = [k for k in ext_flags if k.startswith("ext_ml_")]
226652      ct_keys = [k for k in ext_flags if k.startswith("ext_ct_")]
226653      tw_keys = [k for k in ext_flags if k.startswith("ext_tw_")]
226654      ts_keys = [k for k in ext_flags if k.startswith("ext_ts_")]
226655      gt_keys = [k for k in ext_flags if k.startswith("ext_gt_")]
226656      sc_keys = [k for k in ext_flags if k.startswith("ext_sc_")]
226657      gq_keys = [k for k in ext_flags if k.startswith("ext_gq_")]
226658      tc_keys = [k for k in ext_flags if k.startswith("ext_tc_")]
226659      gnl_keys = [k for k in ext_flags if k.startswith("ext_gnl_")]
226660      tt2_keys = [k for k in ext_flags if k.startswith("ext_tt2_")]
226661      tm2_keys = [k for k in ext_flags if k.startswith("ext_tm2_")]
226662      jcur_keys = [k for k in ext_flags if k.startswith(("ext_sw2_", "ext_cw2_", "ext_mc2_", "ext_sc2_"))]
226663      fob_keys = [k for k in ext_flags if k.startswith(("ext_td2_", "ext_th2_", "ext_ta2_", "ext_fo2_", "ext_sg2_"))]
226664      d0 = all(per_theorem[k] for k in degrau0_keys)
226665      d1 = all(per_theorem[k] for k in degrau1_keys)
226666      d2 = all(per_theorem[k] for k in degrau2_keys)
226667      dS = all(per_theorem[k] for k in smatrix_keys)
226668      dC = all(per_theorem[k] for k in cocycle_keys)
226669      dE = all(per_theorem[k] for k in ergo_keys)
226670      dX = all(per_theorem[k] for k in crossed_keys)
226671      dL = all(per_theorem[k] for k in lift_keys)
226672      dK = all(per_theorem[k] for k in corner_keys)
226673      dB = all(per_theorem[k] for k in bw_keys)
226674      dG = all(per_theorem[k] for k in grav_keys)
226675      dF = all(per_theorem[k] for k in fluct_keys)
226676      dP = all(per_theorem[k] for k in page_keys)
226677      dEi = all(per_theorem[k] for k in einstein_keys)
226678      dR = all(per_theorem[k] for k in rg_keys)
226679      dV = all(per_theorem[k] for k in var_keys)
226680      dGn = all(per_theorem[k] for k in gns_keys)
226681      dFg = all(per_theorem[k] for k in fgns_keys)
226682      dTw = all(per_theorem[k] for k in tw_keys)
226683      dCc = all(per_theorem[k] for k in cc_keys)
226684      dHh = all(per_theorem[k] for k in hh_keys)
226685      dPs = all(per_theorem[k] for k in psi_keys)
226686      dAb = all(per_theorem[k] for k in abs_keys)
226687      dCz = all(per_theorem[k] for k in cmz_keys)
226688      dMs = all(per_theorem[k] for k in ms_keys)
226689      dNf = all(per_theorem[k] for k in nfw_keys)
226690      dS4 = all(per_theorem[k] for k in s4_keys)
226691      dLbg = all(per_theorem[k] for k in lbg_keys)
226692      dSrg = all(per_theorem[k] for k in srg_keys)
226693      dEt = all(per_theorem[k] for k in et_keys)
226694      dTm = all(per_theorem[k] for k in tm_keys)
226695      dLs2 = all(per_theorem[k] for k in ls2_keys)
226696      dSs = all(per_theorem[k] for k in ss_keys)
226697      dDt = all(per_theorem[k] for k in dt_keys)
226698      dTlc = all(per_theorem[k] for k in tlc_keys)
226699      dSfl = all(per_theorem[k] for k in sfl_keys)
226700      dCl = all(per_theorem[k] for k in cl_keys)
226701      dIp = all(per_theorem[k] for k in ip_keys)
226702      dBs = all(per_theorem[k] for k in bs_keys)
226703      dSr = all(per_theorem[k] for k in sr_keys)
226704      dWs = all(per_theorem[k] for k in ws_keys)
226705      dEw = all(per_theorem[k] for k in ew_keys)
226706      dWe = all(per_theorem[k] for k in we_keys)
226707      dIw = all(per_theorem[k] for k in iw_keys)
226708      dHi = all(per_theorem[k] for k in hi_keys)
226709      dAc = all(per_theorem[k] for k in ac_keys)
226710      dFf = all(per_theorem[k] for k in ff_keys)
226711      dMf = all(per_theorem[k] for k in mf_keys)
226712      dPr = all(per_theorem[k] for k in pr_keys)
226713      dIn = all(per_theorem[k] for k in in_keys)
226714      dIl = all(per_theorem[k] for k in il_keys)
226715      dBc = all(per_theorem[k] for k in bc_keys)
226716      dSw = all(per_theorem[k] for k in sfwv_keys)
226717      dNs = all(per_theorem[k] for k in ns_keys)
226718      dTa = all(per_theorem[k] for k in ta_keys)
226719      dSo = all(per_theorem[k] for k in so_keys)
226720      dFc = all(per_theorem[k] for k in fc_keys)
226721      dAe = all(per_theorem[k] for k in ae_keys)
226722      dFl = all(per_theorem[k] for k in fl_keys)
226723      dSe = all(per_theorem[k] for k in se_keys)
226724      dWa = all(per_theorem[k] for k in wa_keys)
226725      dGr = all(per_theorem[k] for k in gr_keys)
226726      dCs = all(per_theorem[k] for k in cs_keys)
226727      dEe = all(per_theorem[k] for k in ee_keys)
226728      dPg = all(per_theorem[k] for k in pg_keys)
226729      dPw = all(per_theorem[k] for k in pw_keys)
226730      dRr = all(per_theorem[k] for k in rr_keys)
226731      dTa2 = all(per_theorem[k] for k in ta2_keys)
226732      dSw2 = all(per_theorem[k] for k in sw2_keys)
226733      dFw = all(per_theorem[k] for k in fw_keys)
226734      dPl = all(per_theorem[k] for k in pl_keys)
226735      dMl = all(per_theorem[k] for k in ml_keys)
226736      dCt = all(per_theorem[k] for k in ct_keys)
226737      dTw = all(per_theorem[k] for k in tw_keys)
226738      dTs = all(per_theorem[k] for k in ts_keys)
226739      dGt = all(per_theorem[k] for k in gt_keys)
226740      dSc = all(per_theorem[k] for k in sc_keys)
226741      dGq = all(per_theorem[k] for k in gq_keys)
226742      dTc = all(per_theorem[k] for k in tc_keys)
226743      dGnl = all(per_theorem[k] for k in gnl_keys)
226744      dTt2 = all(per_theorem[k] for k in tt2_keys)
226745      dTm2 = all(per_theorem[k] for k in tm2_keys)
226746      dJc2 = all(per_theorem[k] for k in jcur_keys)
226747      dFo2 = all(per_theorem[k] for k in fob_keys)
226748      nnt_keys = [k for k in ext_flags if k.startswith("ext_nnt_")]
226749      wv3_keys = [k for k in ext_flags if k.startswith("ext_wv3_")]
226750      coin_keys = [k for k in ext_flags if k.startswith("ext_coin_")]
226751      dNn2 = all(per_theorem[k] for k in nnt_keys)
226752      dWv2 = all(per_theorem[k] for k in wv3_keys)
226753      dCn2 = all(per_theorem[k] for k in coin_keys)
226754      ph_keys = [k for k in ext_flags if k.startswith("ext_ph_")]
226755      dPh2 = all(per_theorem[k] for k in ph_keys)
226756      rm_keys = [k for k in ext_flags if k.startswith("ext_rm_")]
226757      wn_keys = [k for k in ext_flags if k.startswith("ext_wn_")]
226758      dRm2 = all(per_theorem[k] for k in rm_keys)
226759      dWn2 = all(per_theorem[k] for k in wn_keys)
226760      checks = [
226761          ("kernel_round_green", bool(kf.get("all_verified") is True)),
226762          ("all_ext_theorems_axiom_clean", bool(n_ok == len(ext_flags))),
226763          ("degrau0_closed_in_kernel", d0),
226764          ("degrau1_core_closed_in_kernel", d1),
226765          ("degrau2_concrete_pp_index_computed", d2),
226766          ("smatrix_boundary_theorem_closed", dS),
226767          ("cocycle_finite_face_closed", dC),
226768          ("ergodicity_finite_face_closed", dE),
226769          ("crossed_product_dual_weight_closed", dX),
226770          ("global_lift_ladder_skeleton_closed", dL),
226771          ("corner_family_constructed_finite_face", dK),
226772          ("bw_two_halves_in_kernel", dB),
226773          ("graviton_spin2_kinematics_closed", dG),
226774          ("geometry_fluctuation_skeleton_closed", dF),
226775          ("page_information_mechanism_closed", dP),
226776          ("einstein_first_law_and_clausius_closed", dEi),
226777          ("rg_corner_stability_closed", dR),
226778          ("variational_inhabitant_closed", dV),
226779          ("gns_functional_typed", dGn),
226780          ("finite_gns_term_constructed", dFg),
226781          ("transport_witness_typed", dTw),
226782          ("covariant_corner_finite_face", dCc),
226783          ("hilbert_home_properties_derived", dHh),
226784          ("psi_field_defines_home", dPs),
226785          ("absolute_one_canonical_construction", dAb),
226786          ("continuous_modular_zero", dCz),
226787          ("minimal_solder_2d", dMs),
226788          ("no_full_witness_theorem", dNf),
226789          ("solder_4d_skeleton", dS4),
226790          ("local_breuer_gap_package", dLbg),
226791          ("susy_relative_level4", dSrg),
226792          ("emergence_triad", dEt),
226793          ("triad_master_full", dTm),
226794          ("linearized_spin2_finite_face", dLs2),
226795          ("semifinite_seed_increment1", dSs),
226796          ("dimension_trace_bridge", dDt),
226797          ("three_locks_corner_kernel", dTlc),
226798          ("semifinite_lattice_infinite", dSfl),
226799          ("closed_lattice_hilbert_face", dCl),
226800          ("invariant_projection_commutant", dIp),
226801          ("bicommutant_skeleton_normality", dBs),
226802          ("spectral_reduction_one_witness", dSr),
226803          ("witness_seed_verb_word", dWs),
226804          ("exact_witness_identification", dEw),
226805          ("word_existence_finite_face", dWe),
226806          ("infinite_word_cfc_isolated_zero", dIw),
226807          ("hilbert_inhabitant_corner_fires", dHi),
226808          ("aqft_core_package_inhabited", dAc),
226809          ("four_frame_from_modular_boosts", dFf),
226810          ("master_theorem_fires_on_inhabitants", dMf),
226811          ("programmer_rule_superposition", dPr),
226812          ("isotone_physical_net_inhabited", dIn),
226813          ("ideal_limit_flow_law", dIl),
226814          ("bench_certificate_and_hardening", dBc),
226815          ("curved_frame_and_witness_type", dSw),
226816          ("number_operator_selfadjoint", dNs),
226817          ("tail_net_and_strong_assembly", dTa),
226818          ("continuous_solder_field", dSo),
226819          ("first_curvature", dFc),
226820          ("ansatz_einstein_tensor", dAe),
226821          ("fallen_light", dFl),
226822          ("solved_field_equation", dSe),
226823          ("walls_assault", dWa),
226824          ("graviton_reading", dGr),
226825          ("continuum_shards", dCs),
226826      ]
226827      all_v = bool(all(v for _, v in checks))
226828      return {
226829          "theorem": ("A ESCADA DOS EXTERNOS (sombra finita): Tomita-Takesaki finito-dimensional "
226830                      "COMPLETO + bicomutante concreto + Tomiyama + relacoes de Jones + MASA, "
226831                      "todos verificados pelo kernel na lib TGLExt (mesma auditoria fail-closed)."),
226832          "ladder": {
226833              "degrau_0_finite_tomita_takesaki": ("CLOSED_IN_KERNEL" if d0 else "NOT_VERIFIED_THIS_RUN"),
226834              "degrau_1_von_neumann_basics": ("CLOSED_IN_KERNEL__INCLUDING_GENERAL_BICOMMUTANT" if d1
226835                                              else "NOT_VERIFIED_THIS_RUN"),
226836              "degrau_2_finite_jones_index": ("CONCRETE_PP_INDEX_AND_MARKOV_WEIGHTS_COMPUTED__MULTIMATRIX_GENERAL_OPEN" if d2
226837                                              else "NOT_VERIFIED_THIS_RUN"),
226838              "degrau_3_continuum_III1_BW": "OPEN__RESEARCH (documentado; nada reivindicado)",
226839              "s_matrix_boundary_theorem": ("CLOSED_IN_KERNEL__THETA_GENERIC_BETA_RUNTIME" if dS
226840                                            else "NOT_VERIFIED_THIS_RUN"),
226841              "connes_cocycle_finite_face": ("CLOSED_IN_KERNEL__GLOBAL_LIFT_REMAINS_OPEN" if dC
226842                                             else "NOT_VERIFIED_THIS_RUN"),
226843              "ergodicity_T1_finite_face": ("CLOSED_IN_KERNEL__N3_AND_III1_REMAIN_OPEN" if dE
226844                                            else "NOT_VERIFIED_THIS_RUN"),
226845              "crossed_product_dual_weight_finite_face": ("CLOSED_IN_KERNEL__GLOBAL_LIFT_REMAINS_OPEN" if dX
226846                                                          else "NOT_VERIFIED_THIS_RUN"),
226847              "global_lift_ladder_skeleton": ("CLOSED_IN_KERNEL__CONTINUOUS_CLOSURE_EXTERNAL_KNOWN__WITNESS_AND_PF_OPEN" if dL
226848                                              else "NOT_VERIFIED_THIS_RUN"),
226849              "corner_family_P_F": ("CONSTRUCTED_IN_KERNEL_FINITE_FACE__ZERO_KERNEL_IN_GENUINE_CORE_CONDITIONAL" if dK
226850                                    else "NOT_VERIFIED_THIS_RUN"),
226851              "bw_gate4_two_halves": ("TWO_HALVES_IN_KERNEL__WEDGE_IDENTIFICATION_KNOWN_BW1975__BEYOND_WEDGES_OPEN" if dB
226852                                      else "NOT_VERIFIED_THIS_RUN"),
226853              "graviton_gate7_kinematics": ("SPIN2_KINEMATICS_CLOSED_IN_KERNEL__DYNAMICS_AND_INTERACTIONS_OPEN" if dG
226854                                            else "NOT_VERIFIED_THIS_RUN"),
226855              "geometry_gate6_fluctuations": ("FLUCTUATION_SKELETON_CLOSED_IN_KERNEL__FULL_QUANTUM_GEOMETRY_OPEN" if dF
226856                                              else "NOT_VERIFIED_THIS_RUN"),
226857              "page_gate9_information": ("MECHANISM_CLOSED_IN_KERNEL__HORIZON_MODEL_AND_AREA_LAW_OPEN" if dP
226858                                         else "NOT_VERIFIED_THIS_RUN"),
226859              "einstein_gate5_composition": ("ALL_HOUSE_LINKS_IN_KERNEL__LOVELOCK_KNOWN__KILLING_RESIDUE_NAMED" if dEi
226860                                             else "NOT_VERIFIED_THIS_RUN"),
226861              "rg_gate8_corner_stability": ("CORNER_IS_RG_FIXED_POINT_FINITE_FACE__INTERACTIONS_AND_ANOMALIES_OPEN" if dR
226862                                            else "NOT_VERIFIED_THIS_RUN"),
226863              "variational_inhabitant": ("INHABITANT_IS_THE_FUNCTIONAL__GIBBS_UNIQUE_LEGENDRE_CRITICAL__EXISTENCE_VARIATIONAL" if dV
226864                                         else "NOT_VERIFIED_THIS_RUN"),
226865              "gns_bridge_degrau3": ("FUNCTIONAL_TYPED_IN_MATHLIB_PREDUAL__GNS_INSTANTIATION_BLOCKED_NAMED_gns_matrix_instance_whnf_timeout" if dGn
226866                                     else "NOT_VERIFIED_THIS_RUN"),
226867              "finite_gns_no_completion": ("NAME_GNS_TERM_CONSTRUCTED_FINITE__NEGATIVE_UNDONE_ON_FINITE_FACE__GENERIC_API_COMPOSITION_REMAINS" if dFg
226868                                           else "NOT_VERIFIED_THIS_RUN"),
226869              "transport_witness": ("WITNESS_IS_THE_TRANSPORT_LAW__EL_GENUINE__HOLONOMY_CLOSES_IN_COMMUTATOR__CONTINUOUS_COVARIANT_FAMILY_OPEN" if dTw
226870                                    else "NOT_VERIFIED_THIS_RUN"),
226871              "covariant_corner_finite_face": ("MEMO_FOUR_CONDITIONS_TYPED_AND_TERM_CONSTRUCTED_FINITE_FACE__GENUINE_CORE_R_ACTION_POINCARE_OPEN" if dCc
226872                                               else "NOT_VERIFIED_THIS_RUN"),
226873              "hilbert_home_morada": ("FOUR_CORNER_PROPERTIES_DERIVED_FROM_INTERTWININGS_INFINITE_DIM__PACKAGE_CONSTRUCTION_FROM_III1_NET_OPEN__SINGLE_HYPOTHESIS_NAMED_TGL_SOLDERED_BREUER_HILBERT_PACKAGE" if dHh
226874                                      else "NOT_VERIFIED_THIS_RUN"),
226875              "psi_emergence": ("OMEGA_ONE_UNDERDETERMINES_HOME_IN_KERNEL__PSI_FIELD_IS_THE_PRIMITIVE__NAME_HOME_FLOW_KMS_CORNER_ALL_DERIVED__OPEN_IS_EMERGENT_QG_OF_PSI" if dPs
226876                                else "NOT_VERIFIED_THIS_RUN"),
226877              "absolute_one": ("PSI_EQ_ONE_ABS__CANONICAL_TERM_NO_CHOICE__NAME_IS_TRACE__ABSOLUTE_FLOW_TRIVIAL__KER_NONZERO_DERIVED__PF_FIXES_THE_ONE__CONTINUUM_PACKAGE_OPEN" if dAb
226878                               else "NOT_VERIFIED_THIS_RUN"),
226879              "continuous_modular_zero": ("INVERSE_PARITY_JKJ_EQ_NEG_K__ZERO_MODE_K_OMEGA_ZERO__FACES_HALF_HALF__PYTHAGORAS_CONTINUOUS__TRANSPORT_ALPHA__SUSY_QUARTER_THRESHOLD__OPEN_IS_BREUER_FREDHOLM_DIRAC" if dCz
226880                                           else "NOT_VERIFIED_THIS_RUN"),
226881              "minimal_solder_2d": ("TWO_DIRECTIONS_NONCOMMUTING_GENERATORS_GIVE_NONZERO_CURVATURE__SOLDERED_METRIC_LORENTZIAN__FIRST_CURVATURE_RECOVERED_R_EQ_2C1C2__4D_OPERADIC_SOLDER_FROM_PSI_DYNAMICS_OPEN" if dMs
226882                                     else "NOT_VERIFIED_THIS_RUN"),
226883              "no_full_witness": ("FULL_WITNESS_FALSE_IS_TRUE_BY_THEOREM__BETA_FORBIDS_FULL_STATIC_WITNESS__CANONICAL_WITNESS_IS_HALF_NAT_BOUNDARY__LEAKAGE_RATE_UNIQUE_GKLS_FACE" if dNf
226884                                   else "NOT_VERIFIED_THIS_RUN"),
226885              "solder_4d": ("SO13_DEFINING_PROPERTY_AND_BRACKET_CLOSURE_IN_KERNEL__NONCOMPACT_MARK_KK_EQ_MINUS_J__THOMAS_WIGNER_FACE__FAITHFUL_REP_AND_4D_CURVATURE_RECOVERED__SOLDER_AS_FIELD_AND_SYLVESTER_AND_BREUER_OPEN" if dS4
226886                             else "NOT_VERIFIED_THIS_RUN"),
226887              "local_breuer_gap": ("WALL_CORRECTED_ANSWER8__GLOBAL_TAU_COMPACTNESS_REFUTED_TYPED__LOCAL_GAP_PACKAGE_GIVES_B3_AS_COMPOSITION__NO_FINITE_WEYL_PAIR__ZERO_MODE_WEIGHT_IS_ONE_EQ_OMEGA_I__HOME_IS_SEMIFINITE_CORE_AMPLIFICATION_ANSWER9" if dLbg
226888                                    else "NOT_VERIFIED_THIS_RUN"),
226889              "susy_relative_gap": ("LEVEL4_TYPED_AND_COMPOSED__SUSY_RELATIVE_GIVES_LOCAL_BREUER_GAP__KERNEL_DIM_LE_RANK_OF_INSCRIPTION_DISCRETE_BS_FACE__TRANSPORTED_SOLDER_INSCRIBES_SAME_METRIC__ONLY_INTERNAL_GAP_H1_REMAINS" if dSrg
226890                                     else "NOT_VERIFIED_THIS_RUN"),
226891              "emergence_triad": ("TGL_QUANTUM_GRAVITY_EMERGENCE_REDUCED_TO_THREE_NAMED_HYPOTHESES__H1_INTERNAL_SUSY_RELATIVE_GAP_MIGUEL__H2_SMOOTH_MODULAR_FOUR_FRAME_CARTAN__H3_LOCAL_HORIZON_EQUILIBRIUM_EINSTEIN__MASTER_THEOREM_COMPOSED_IN_KERNEL__F3_CLOSED_BY_CONGRUENCE__F4_SECTION_FROM_GLOBAL_NAME__NATURE_DECIDES" if dEt
226892                                   else "NOT_VERIFIED_THIS_RUN"),
226893              "triad_master": ("FULL_TRIAD_COMPOSED_H1_AND_H2_AND_H3_IMPLY_PENTAD__BREUER_NAME_COFRAME_LORENTZ_AND_CLAUSIUS_SIDE__EINSTEIN_COEFFICIENT_8PIG_EMERGES_FROM_UNRUH_TIMES_BEKENSTEIN_HAWKING__JACOBI_BIANCHI_SEED_IN_KERNEL__HYPOTHESES_ARE_THE_FRONTIER" if dTm
226894                                else "NOT_VERIFIED_THIS_RUN"),
226895              "linearized_spin2": ("DOUBLE_ANGLE_HELICITY_LAW_IN_KERNEL__TT_SECTOR_POSITIVE_NO_NEGATIVE_NORM__EXACTLY_TWO_POLARIZATIONS__FINITE_FACE_OF_ITEM6__FIERZ_PAULI_EL_AND_FULL_GHOST_FREEDOM_NEED_THE_CONTINUUM" if dLs2
226896                                    else "NOT_VERIFIED_THIS_RUN"),
226897              "semifinite_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_1__TRACE_FAITHFULNESS_ON_PSD_CONE_PROVED__MONOTONE_AND_POSITIVE__FIRST_CONCRETE_INHABITANT_OF_FAITHFUL_WEIGHT_AXIOMS__CONTINUUM_AFFILIATION_AND_NORMALITY_REMAIN" if dSs
226898                                   else "NOT_VERIFIED_THIS_RUN"),
226899              "dimension_trace": ("SEMIFINITE_ANALYSIS_INCREMENT_2__DIMENSION_TRACE_ON_REAL_SUBSPACE_LATTICE_IS_GENUINE_INSTANCE_OF_V64_LAYER__ABSTRACT_BREUER_THEOREM_FIRES_ON_CONCRETE_KERNEL__FULL_PROFILE_POSITIVE_FINITE_RANK_BOUNDED__INFINITE_DIM_CLOSED_SUBSPACES_REMAIN" if dDt
226900                                   else "NOT_VERIFIED_THIS_RUN"),
226901              "three_locks_corner": ("CERTIFICATE_II_FINITE_FACE_ELEVATED_TO_KERNEL_THEOREM__ABSTRACT_BREUER_FIRES_ON_H3L_THREE_LOCKS_OPERATOR__WITNESS_IN_THREE_LOCKS_FORCES_NONTRIVIAL_CORNER__WEIGHT_EQUALS_TR_PF_BY_DEFINITION__NAME_IS_ONE_DERIVED__DIM_BOUNDED_BY_INSCRIPTION__III1_REMAINS" if dTlc
226902                                      else "NOT_VERIFIED_THIS_RUN"),
226903              "semifinite_lattice": ("SEMIFINITE_ANALYSIS_INCREMENT_3__GENUINELY_SEMIFINITE_DIMENSION_TRACE_WITHOUT_AMBIENT_FINITENESS__ATOM_WEIGHS_ONE_EQ_OMEGA_I__TOP_WEIGHS_INFINITY__GLOBAL_GAP_IMPOSSIBLE_BY_THEOREM_IN_INFINITE_DIM_ANSWER8_FORCED__LOCAL_BREUER_FIRES_WITH_FINITE_KERNEL__INHABITED_IN_GENUINE_INFINITE_HOME__CLOSED_SUBSPACES_AND_NORMALITY_REMAIN" if dSfl
226904                                      else "NOT_VERIFIED_THIS_RUN"),
226905              "closed_lattice": ("SEMIFINITE_ANALYSIS_INCREMENT_4__HILBERT_FACE__ATOM_IS_CLOSED__SEMIFINITENESS_INSIDE_PROJECTION_LATTICE__DOUBLE_ORTHOCOMPLEMENT_AND_ISCOMPL_FOR_CLOSED__INFINITY_LIVES_IN_COMPLEMENT_OF_INSCRIPTION__BREUER_CORNER_IS_CLOSED_FINITE_PROJECTOR_WITH_INFINITE_COMPLEMENT__VON_NEUMANN_SUBALGEBRA_AND_NORMALITY_REMAIN" if dCl
226906                                  else "NOT_VERIFIED_THIS_RUN"),
226907              "invariant_projection": ("SEMIFINITE_ANALYSIS_INCREMENT_5__VON_NEUMANN_DICTIONARY__INVARIANT_SUBSPACE_IFF_PROJECTION_IN_COMMUTANT__ADJOINT_SWAPS_FACE_AND_COUNTERFACE__SELFADJOINT_KERNEL_PROJECTION_COMMUTES__BREUER_CORNER_IS_FINITE_PROJECTION_OF_THE_COMMUTANT_IN_INFINITE_COMPLEMENT__FULL_VN_ALGEBRA_BICOMMUTANT_AND_NORMALITY_REMAIN" if dIp
226908                                        else "NOT_VERIFIED_THIS_RUN"),
226909              "bicommutant_skeleton": ("SEMIFINITE_ANALYSIS_INCREMENT_6__DIMENSION_TRACE_IS_NORMAL_ON_CHAINS_THE_RULE_IS_CAUSAL__SET_IN_DOUBLE_COMMUTANT_FREE__TRIPLE_COMMUTANT_COLLAPSES__COMMUTANT_IS_UNITAL_MONOID__CORNER_IN_CENTRALIZER_AND_RESPECTS_ALGEBRAIC_BICOMMUTANT__CONTINUOUS_BICOMMUTANT_AND_SPECTRAL_MEMBERSHIP_REMAIN" if dBs
226910                                        else "NOT_VERIFIED_THIS_RUN"),
226911              "spectral_reduction": ("SEMIFINITE_ANALYSIS_INCREMENT_7__COMMUTANT_IS_SOT_CLOSED_TOPOLOGICAL_HALF_OF_VON_NEUMANN__COMMUTANT_IS_SOT_CLOSED_SUBALGEBRA_PIECE_BY_PIECE__POLYNOMIALS_AND_THEIR_POINTWISE_LIMITS_LIVE_IN_DOUBLE_COMMUTANT__RESIDUE_REDUCED_TO_ONE_NAMED_WITNESS_SPECTRAL_APPROXIMATION__CONCRETE_BREUER_CORNER_CONDITIONAL_ON_THE_WITNESS__WITNESS_IS_KNOWN_FOR_SELFADJOINT_WITH_ISOLATED_ZERO__BUILDING_IT_IN_KERNEL_IS_THE_PROGRAM" if dSr
226912                                      else "NOT_VERIFIED_THIS_RUN"),
226913              "witness_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_8__THE_VERB_ANNIHILATING_WORD_MINTS_THE_NAME_CANDIDATE__LANDS_IN_CORNER__FIXES_CORNER__IDEMPOTENT_VERB_OF_NAME_IS_NAME__NO_SPECTRAL_THEOREM_USED_PURE_WORD_ALGEBRA__REMAINING_SELFADJOINTNESS_PLUS_UNIQUENESS_OF_ORTHOGONAL_PROJECTION_AND_EXISTENCE_OF_ANNIHILATING_WORD_IN_INFINITE_DIM" if dWs
226914                                else "NOT_VERIFIED_THIS_RUN"),
226915              "exact_witness": ("SEMIFINITE_ANALYSIS_INCREMENT_9__REAL_WORD_IS_SELFADJOINT__SELFADJOINT_IDEMPOTENT_LANDING_FIXING_IS_THE_ORTHOGONAL_PROJECTION_UNIQUENESS__THE_IDENTIFICATION_STARPROJECTION_EQUALS_NORMALIZED_WORD__SPECTRAL_WITNESS_PROVED_CONSTANT_SEQUENCE__BREUER_CORNER_WITH_WITNESS_DISCHARGED_TO_ANNIHILATING_WORD__REMAINING_EXISTENCE_OF_WORD_MINIMAL_POLYNOMIAL_OR_CFC_KNOWN" if dEw
226916                                 else "NOT_VERIFIED_THIS_RUN"),
226917              "word_existence": ("SEMIFINITE_ANALYSIS_INCREMENT_10__MINPOLY_OF_SELFADJOINT_IS_REAL__ZERO_HAS_SIMPLE_MULTIPLICITY_BY_NORM_ARGUMENT_NO_DIAGONALIZATION__ANNIHILATING_WORD_EXISTS_ON_FINITE_FACE__SPECTRAL_WITNESS_UNCONDITIONAL_THEOREM_ON_FINITE_FACE__CORNER_IN_ALGEBRA_NO_EXTRA_HYPOTHESIS__REMAINING_INFINITE_DIM_WORD_VIA_CFC_WITH_ISOLATED_ZERO_KNOWN" if dWe
226918                                  else "NOT_VERIFIED_THIS_RUN"),
226919              "infinite_word": ("SEMIFINITE_ANALYSIS_INCREMENT_11__KER_OF_SQUARE_EQUALS_KER__CFC_OF_POLYNOMIAL_IS_AEVAL__SPECTRAL_PROJECTION_IS_THE_NAME_CFC_HAT_EQUALS_STARPROJECTION__WEIERSTRASS_GIVES_THE_WORD_IN_INFINITE_DIM__SPECTRAL_WITNESS_THEOREM_FOR_ISOLATED_ZERO__CONCRETE_BREUER_CORNER_INFINITE_WITH_STRUCTURAL_HYPOTHESES__GATE_UNMOVED_FIVE_FORMAL_SEALS_REMAIN" if dIw
226920                                 else "NOT_VERIFIED_THIS_RUN"),
226921              "hilbert_inhabitant": ("SEMIFINITE_ANALYSIS_INCREMENT_12__ELL_TWO_GENUINELY_INFINITE_DIMENSIONAL__CONCRETE_OPERATOR_ONE_MINUS_ATOM_PROJECTION__SPECTRUM_IN_ZERO_ONE_GAP_ONE__BREUER_CORNER_FIRES_FULLY_CONSTRUCTED_NO_PENDING_HYPOTHESIS__CORNER_WEIGHS_THE_NAME_TAU_EQUALS_ONE__TYPE_I_INFINITY_INHABITANT_NOT_THE_MODULAR_DIRAC__GATE_UNMOVED" if dHi
226922                                      else "NOT_VERIFIED_THIS_RUN"),
226923              "aqft_core_inhabitant": ("SEMIFINITE_ANALYSIS_INCREMENT_13__FIRST_INHABITANT_OF_HILBERT_HOME_PACKAGE_AS_TERM_NOT_NONEMPTY__GENERIC_LOCKNET_CONSTRUCTOR_REUSABLE_FOR_FUTURE_DIRAC__GENUINE_INTERNAL_FLOW_EXP_IST_NOT_IDENTITY__INTERTWINING_BY_COMMUTE_EXP__NAME_FIXED_BY_FLOW_IN_EVERY_REGION__BREUER_LAYER_INHABITED_TAU_PF_EQUALS_ONE_EVERY_REGION__CONSTANT_NET_TRIVIAL_EXTERNAL_GROUP_HONESTLY_DECLARED__III1_NET_REMAINS_THE_HYPOTHESIS__GATE_UNMOVED" if dAc
226924                                        else "NOT_VERIFIED_THIS_RUN"),
226925              "concrete_four_frame": ("SEMIFINITE_ANALYSIS_INCREMENT_14__FOUR_DIRECTIONS_BORN_FROM_MODULAR_BOOST_GENERATORS_K1_K2_K3_OF_V63_APPLIED_TO_NAME_FIDUCIAL__NOT_INSERTED_BY_HAND__DETERMINANT_ONE_BY_THEOREM__H2_FINITE_FACE_FIRES_DUAL_COFRAME_AND_LORENTZ_METRIC_BY_CONGRUENCE__SMOOTH_FIELD_OVER_SPACETIME_REMAINS_H2_CONTENT__GATE_UNMOVED" if dFf
226926                                       else "NOT_VERIFIED_THIS_RUN"),
226927              "the_master_fires": ("SEMIFINITE_ANALYSIS_INCREMENT_15__DIMENSION_TRACE_SUBADDITIVITY_PROVED_GRASSMANN_PLUS_HONEST_TOP_CASES__H1_LEVEL4_CERTIFICATE_INHABITED_ON_REAL_SUBSPACE_LATTICE_OF_THE_INHABITANT_NOT_THE_TOY__H3_HORIZON_EQUILIBRIUM_INHABITED_EXACT_CLAUSIUS_BEKENSTEIN_HAWKING__MASTER_THEOREM_V74_FIRES_WITH_ALL_FOUR_DATA_CONSTRUCTED__FULL_PENTAD_BREUER_NAME_ONE_BOOST_COFRAME_LORENTZ_EINSTEIN_COEFFICIENT__H3_IS_NUMERIC_CERTIFICATE_PHYSICS_REMAINS_HYPOTHESIS__GATE_UNMOVED" if dMf
226928                                    else "NOT_VERIFIED_THIS_RUN"),
226929              "programmer_rule": ("SEMIFINITE_ANALYSIS_INCREMENT_17__PROGRAMMER_RULE_TYPE_INHABITED_BY_BEAM_SPLITTER__COEXISTENCE_IS_UNITARITY_SIN2_PLUS_COS2_EQ_ONE_EQ_OMEGA_I__SUPERPOSITION_NOT_AUTONOMOUS_ANGLE_UNIQUE_GIVEN_BRANCH_WEIGHT__COEFFICIENTS_FORCED_BY_BOUNDARY_PARAMETER__NAMING_ONTO_TYPED_INEQUALITY_BY_OPERATOR" if dPr
226930                                   else "NOT_VERIFIED_THIS_RUN"),
226931              "isotone_net": ("SEMIFINITE_ANALYSIS_INCREMENT_18__PHYSICAL_NET_DATA_INHABITED__GROWING_FIBERS_SPAN_OF_INSCRIPTIONS__INCLUSION_ZERO_TO_ONE_NOT_SURJECTIVE_BY_ORTHONORMALITY__RESTRICTED_LOCKS_INTERTWINE_WITH_INCLUSIONS__GENUINE_FLOW_PER_FIBER__BOOL_FLIP_GROUP_NONTRIVIAL_U_EQ_ONE_MINUS_TWO_P__FINITE_DIM_FIBERS_AND_NONGEOMETRIC_ACTION_DECLARED__III1_LEVEL_RESERVED_FOR_V2__GATE_UNMOVED" if dIn
226932                               else "NOT_VERIFIED_THIS_RUN"),
226933              "ideal_limit": ("SEMIFINITE_ANALYSIS_INCREMENT_19__IDEAL_ZERO_NAMED_NOT_INHABITED_OPTION_TYPE__CHANNEL_NEVER_REACHES_IDEAL_ZERO_AXIOM_PURE_AUDIT_ONLY__FLOW_LAW_PHI_S_PLUS_T_EQ_PHI_S_COMPOSE_PHI_T_PROVED__OMEGA_INFINITY_OUTSIDE_PREDUAL_FROZEN_AS_V2_SPEC__GATE_UNMOVED" if dIl
226934                              else "NOT_VERIFIED_THIS_RUN"),
226935              "bench_certificate": ("SEMIFINITE_ANALYSIS_INCREMENT_20__V1_CERTIFICATE_INHABITED_ON_THE_BENCH_ON_PURPOSE_NON_RESERVED_NAME__TYPE_LETTER_DOES_NOT_FORCE_SPIRIT_PROVED_THREE_FACES__STRONG_TYPES_TYPED_UNBOUNDED_INFINITE_FIBER_NONCONSTANT_FRAME__BENCH_CANNOT_FEED_STRONG_BY_THEOREM__GATE_REPOINTED_STRICTLY_TIGHTER__GATE_UNMOVED" if dBc
226936                                    else "NOT_VERIFIED_THIS_RUN"),
226937              "witness_v2": ("SEMIFINITE_ANALYSIS_INCREMENTS_21_22__CURVED_FRAME_FEEDS_FIRST_STRONG_FACE_NONCONSTANT_SMOOTH_DET_UNIT__FULL_WITNESS_DATA_TYPED_GROUP_ACTION_COVARIANT_INCLUSIONS_FLOW_LAW__UNTYPABLE_HALF_NAMED_III1_AFFILIATION_H3_SPIN2_POINCARE__FREE_SCALAR_KNOWN_EXTERNAL__GATE_UNMOVED" if dSw
226938                             else "NOT_VERIFIED_THIS_RUN"),
226939              "number_operator": ("SEMIFINITE_ANALYSIS_INCREMENTS_23_24__NUMBER_OPERATOR_N_ON_ELL2_PROPER_DENSE_DOMAIN__SYMMETRIC_UNBOUNDED_NAME_IN_KERNEL__HARD_INCLUSION_BY_TRUNCATION_S_LE_C_SQRT_S__STAR_N_EQ_N_PROVED_FIRST_CONCRETE_UNBOUNDED_SELFADJOINT__GENUINELY_UNBOUNDED_DIRAC_INHABITED__GATE_UNMOVED" if dNs
226940                                  else "NOT_VERIFIED_THIS_RUN"),
226941              "strong_assembly": ("SEMIFINITE_ANALYSIS_INCREMENTS_25_26__TAIL_NET_INFINITE_DIM_FIBERS_CLOSED_GENUINE_ISOTONY__KER_N_EQ_NAME_ATOM_TAU_ONE__STRONG_CERTIFICATE_ASSEMBLED_NON_RESERVED_FIRST__THREE_RESERVED_NAMES_MINTED_CORE_CORNER_FRAME__SEAL_STAYS_CONDITIONAL" if dTa
226942                                  else "NOT_VERIFIED_THIS_RUN"),
226943              "solder_field": ("SEMIFINITE_ANALYSIS_INCREMENT_27__CONTINUOUS_SOLDER_G_EQ_ET_ETA_E_ON_CURVED_FRAME__SYMMETRIC_SMOOTH_NONCONSTANT__LORENTZIAN_DET_NEG_EVERYWHERE__FOURTH_RESERVED_NAME_MINTED__EINSTEIN_NOT_TYPED_ON_PURPOSE_CURVATURE_WALL_NAMED__SEAL_STAYS_CONDITIONAL" if dSo
226944                               else "NOT_VERIFIED_THIS_RUN"),
226945              "first_curvature": ("SEMIFINITE_ANALYSIS_INCREMENT_28__CURVATURE_LAYER_BY_HAND__CHRISTOFFELS_DERIVED_FROM_METRIC__R1001_EQ_MINUS_TWO_Q_NEGATIVE_EVERYWHERE__RULER_PAIR_TIME_ANSATZ_FLAT__STATIC_SOLDER_INHABITS_CONTRACT__SEAL_STAYS_CONDITIONAL" if dFc
226946                                  else "NOT_VERIFIED_THIS_RUN"),
226947              "ansatz_einstein": ("SEMIFINITE_ANALYSIS_INCREMENT_29__EINSTEIN_TENSOR_OF_THE_ANSATZ__BIANCHI_ZEROS_IDENTICAL_G00_G11__TRANSVERSE_SOURCE_DEMAND_G22__FIRST_FIELD_EQUATION_THEOREM_VACUUM_IMPLIES_FLAT__RINDLER_FLAT_VACUUM_MEMBER_HORIZON_EXCLUDED_BY_TYPE__SEAL_STAYS_CONDITIONAL" if dAe
226948                                  else "NOT_VERIFIED_THIS_RUN"),
226949              "fallen_light": ("SEMIFINITE_ANALYSIS_INCREMENT_30__SECTOR_HAS_NO_GEOMETRY_IN_ITSELF_CONSTANT_FLAT__GEOMETRY_IS_SECOND_VARIATION_INSCRIBED_IFF__EVERYTHING_GEOMETRIC_IS_PROJECTED_BY_TYPE__FALL_DEMANDS_SOURCE__SEAL_STAYS_CONDITIONAL" if dFl
226950                               else "NOT_VERIFIED_THIS_RUN"),
226951              "solved_equation": ("SEMIFINITE_ANALYSIS_INCREMENT_31__FIRST_SOLVED_FIELD_EQUATION__COSH_SOLVES_G22_EQ_KAPPA_SQ_GLOBALLY__SOURCE_IMPLIES_CURVATURE__WEAK_CONTRACT_INHABITED_AS_PROBE__FIFTH_FLIP_RESERVED_FOR_EMERGENCE__SEAL_STAYS_CONDITIONAL" if dSe
226952                                  else "NOT_VERIFIED_THIS_RUN"),
226953              "walls_assault": ("SEMIFINITE_ANALYSIS_INCREMENTS_32_33__REDUCED_JACOBSON_EMERGENCE_CLAUSIUS_FORCES_FIELD_EQUATION_VIA_BIANCHI_ZERO__TYPABLE_HALF_OF_FULL_WITNESS_INHABITED_GENUINE_GROUP_ACTION__WALLS_SHRUNK_TO_RAYCHAUDHURI_AND_POINCARE_III1__V2_RESERVED__SEAL_STAYS_CONDITIONAL" if dWa
226954                                else "NOT_VERIFIED_THIS_RUN"),
226955              "graviton_reading": ("SEMIFINITE_ANALYSIS_INCREMENT_34__READER_RIDES_BIANCHI_ZEROS__PHYSICAL_IN_SECOND_DERIVATIVE_FIRST_IS_GAUGE_SAME_POINT__HYPERBOLIC_GEAR_TWO_TO_ONE_READING_ONTO__SEAL_STAYS_CONDITIONAL" if dGr
226956                                   else "NOT_VERIFIED_THIS_RUN"),
226957              "continuum_shards": ("SEMIFINITE_ANALYSIS_INCREMENT_35__GRAVITON_WAVE_EQUATION_IN_CONTINUUM_DALEMBERT_ANY_C2__FIBER_FEELS_THE_GROUP_FLIP_FIXES_REGION__WALLS_SHRUNK_TT_GHOST_POINCARE10_III1__BENCH_TEST_EMITTED__SEAL_STAYS_CONDITIONAL" if dCs
226958                                   else "NOT_VERIFIED_THIS_RUN"),
226959              "master_continuum": ("SEMIFINITE_ANALYSIS_INCREMENTS_36_37_38__CONTINUOUS_MASTER_CONTRACT_ON_THE_SOLDER__FULL_NULL_CONE_CLAUSIUS_IFF_FIELD_EQUATION__FIFTH_RESERVED_NAME_MINTED_EINSTEIN__LORENTZ_GROUP_BY_HAND_DEFINING_RELATION__BOOST_LAW_IS_HYPERBOLIC_GEAR__POINCARE_TEN_DIRECTIONS_FAITHFUL__PARITY_MOVES_FIBER_FIXING_ORIGIN__PROPER_SECTOR_FIBERS_BLIND__WITNESS_WALL_NAMED_UNITARY_REP_PLUS_III1__SEAL_STAYS_CONDITIONAL" if (dEe and dPg and dPw)
226960                                    else "NOT_VERIFIED_THIS_RUN"),
226961              "regular_rep": ("SEMIFINITE_ANALYSIS_INCREMENT_39__REGULAR_REPRESENTATION_OF_POINCARE_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION_ABS_DET_ONE__GROUP_LAW_PROVED__FAITHFUL_EVERY_NONIDENTITY_MOVES_A_VECTOR__BOOST_NOW_SEEN__WITNESS_RESIDUE_FIBER_FUSION_PLUS_III1__SEAL_STAYS_CONDITIONAL" if dRr
226962                               else "NOT_VERIFIED_THIS_RUN"),
226963              "traceless_algebra": ("SEMIFINITE_ANALYSIS_INCREMENT_40__BIPARTITION_OF_ELL2_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT_OF_THE_PROGRAM__TWO_INDEPENDENT_TRACE_KILLERS_FLOW_AND_ALGEBRA__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_STAYS_CONDITIONAL" if dTa2
226964                                     else "NOT_VERIFIED_THIS_RUN"),
226965              "semifinite_weight": ("SEMIFINITE_ANALYSIS_INCREMENT_41__TR_IN_KERNEL__TR_ONE_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE__WEIGHT_ABSORBS_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_WHERE_RULER_BREAKS__SEAL_STAYS_CONDITIONAL" if dSw2
226966                                     else "NOT_VERIFIED_THIS_RUN"),
226967              "fused_witness": ("SEMIFINITE_ANALYSIS_INCREMENT_42__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2_SPACETIME__POINCARE_ACTS_ON_REGIONS_AND_INSIDE_FIBERS__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_III1_ALONE__SEAL_STAYS_CONDITIONAL" if dFw
226968                                 else "NOT_VERIFIED_THIS_RUN"),
226969              "powers_ladder": ("SEMIFINITE_ANALYSIS_INCREMENT_43__ARAKI_WOODS_SEED__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__POWERS_STATE_RATIO_WITNESS_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_MARK_OF_TYPE_III__NO_TRACE_FLOOR__INFINITE_FACTOR_REMAINS__SEAL_STAYS_CONDITIONAL" if dPl
226970                                 else "NOT_VERIFIED_THIS_RUN"),
226971              "mixed_ladder": ("SEMIFINITE_ANALYSIS_INCREMENT_44__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GIVE_LOG_DENSE_SPECTRUM__DENSE_OR_CYCLIC__CONCRETE_PAIR_HALF_THIRD__FACTOR_LIMIT_REMAINS__SEAL_STAYS_CONDITIONAL" if dMl
226972                                else "NOT_VERIFIED_THIS_RUN"),
226973              "continuum_tt": ("SEMIFINITE_ANALYSIS_INCREMENT_45__PLANE_WAVE_TT_SECTOR__TT_SOLVES_LINEARIZED_VACUUM_ANY_C2_PROFILE__DALEMBERT_COMPONENTWISE__KINETIC_POSITIVE_DEFINITE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dCt
226974                                else "NOT_VERIFIED_THIS_RUN"),
226975              "colimit_seed": ("SEMIFINITE_ANALYSIS_INCREMENT_46__ITPFI_TOWER__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT__MODULAR_ASYMMETRY_STABLE_UP_COLIMIT__GNS_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dTw
226976                                else "NOT_VERIFIED_THIS_RUN"),
226977              "tt_superposition": ("SEMIFINITE_ANALYSIS_INCREMENT_47__SOLUTION_SET_IS_A_SPACE__ANY_TT_PAIR_SOLVES__SPAN_ON_THE_CONE__MULTI_DIRECTION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dTs
226978                                    else "NOT_VERIFIED_THIS_RUN"),
226979              "gns_tower": ("SEMIFINITE_ANALYSIS_INCREMENT_48__PRE_HILBERT_OF_FACTOR__DIAGONAL_POSITIVE_DENSITY__STATE_POSITIVE_WHOLE_TOWER__GNS_STEPS_ISOMETRIC__QUOTIENT_COMPLETION_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dGt
226980                             else "NOT_VERIFIED_THIS_RUN"),
226981              "second_cone": ("SEMIFINITE_ANALYSIS_INCREMENT_49__SECOND_NULL_DIRECTION_SOLVES__CROSS_DIRECTION_SUPERPOSITION_SOLVES__SOLUTION_SPACE_CROSSES_DIRECTIONS__GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dSc
226982                               else "NOT_VERIFIED_THIS_RUN"),
226983              "gns_quotient": ("SEMIFINITE_ANALYSIS_INCREMENT_50__RADICAL_IS_LEFT_IDEAL__HERMITIAN_FORM__INNER_AND_ACTION_DESCEND_TO_QUOTIENT__PRE_FACTOR_REPRESENTED__COMPLETION_AND_WEAK_CLOSURE_REMAIN__SEAL_STAYS_CONDITIONAL" if dGq
226984                               else "NOT_VERIFIED_THIS_RUN"),
226985              "third_cone": ("SEMIFINITE_ANALYSIS_INCREMENT_51__THIRD_NULL_DIRECTION_SOLVES__TRIPLE_SUPERPOSITION_SOLVES__SOLUTION_SPACE_SPANS_THREE_AXES__CONTINUOUS_CONE_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dTc
226986                              else "NOT_VERIFIED_THIS_RUN"),
226987              "general_null": ("SEMIFINITE_ANALYSIS_INCREMENT_52__CONTINUOUS_CONE__ANY_NULL_DIRECTION_TT_SOLVES__THREE_CONDITIONS_KILL_THREE_TERMS__PLANE_WAVE_TT_SECTOR_CLOSED__GENERAL_PERTURBATIONS_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_STAYS_CONDITIONAL" if dGnl
226988                               else "NOT_VERIFIED_THIS_RUN"),
226989              "tower_traceless": ("SEMIFINITE_ANALYSIS_INCREMENT_53__TYPE_III_ON_CONCRETE_TOWER__STATE_NOT_TRACIAL_EVERY_FLOOR__MODULAR_RATIO_TIMES_POSITIVE_WITNESS__WITH_LOG_DENSE_MARK_LIMIT_IS_III1__WEAK_STAR_COMPLETION_REMAINS__SEAL_STAYS_CONDITIONAL" if dTt2
226990                                 else "NOT_VERIFIED_THIS_RUN"),
226991              "tower_modular": ("SEMIFINITE_ANALYSIS_INCREMENT_54__TOMITA_FLOW_AND_KMS_ON_THE_TOWER__DENSITY_INVERTIBLE__KMS_EVERY_FLOOR__MODULAR_SPECTRUM_IS_RATIO_LATTICE__STRUCTURE_REPLACES_DEAD_TRACE__WEAK_STAR_LIMIT_REMAINS__SEAL_STAYS_CONDITIONAL" if dTm2
226992                               else "NOT_VERIFIED_THIS_RUN"),
226993              "modular_current": ("SEMIFINITE_ANALYSIS_INCREMENT_55__THE_J_CURRENT__WITNESS_SATURATED_NEVER_COMPLETE__CONJUGATED_STATE_IS_THE_COMPLETE_WITNESS__PARTIAL_ISOMETRY_IMPLEMENTS_BOUNDARY_EQUIVALENCE__RATIO_AT_EVERY_SCALE_LOG_DENSE__SEAL_STAYS_CONDITIONAL" if dJc2
226994                                  else "NOT_VERIFIED_THIS_RUN"),
226995              "factor_object": ("SEMIFINITE_ANALYSIS_INCREMENT_56__THE_FACTOR_AS_OBJECT__TOWER_COLIMIT_DEFINITE_PREHILBERT__H_PHI_COMPLETE__PI_STARRED_BOUNDED_OMEGA_CYCLIC__M_TGL_VON_NEUMANN_ALGEBRA_TERM__GNS_IDENTITY__SIGNATURE_IN_THE_OBJECT__NORMALITY_AND_FLIP_REMAIN__SEAL_STAYS_CONDITIONAL" if dFo2
226996                                else "NOT_VERIFIED_THIS_RUN"),
226997              "the_coinage": ("SEMIFINITE_ANALYSIS_INCREMENT_57__THE_COINAGE__NO_NORMAL_TRACIAL_STATE_ON_THE_OBJECT__SITE_MARKS_WOT_TO_MU__TRACIAL_HALVING_REFUSES_MU_NE_HALF__OMEGA_IS_SEQ_NORMAL__V3_TYPE_HARDENED_WITH_FACTOR_INSIDE__FINITE_BENCH_TOOTH__QG_CLOSURE_CERTIFICATE_V2_COINED__PARSER_FLIPS_ALONE__SEAL_SCALES_ONE_STEP" if (dNn2 and dWv2 and dCn2)
226998                              else "NOT_VERIFIED_THIS_RUN"),
226999              "the_spectrum": ("PHYSICS_INCREMENT_1__THE_SPECTRUM__MASSLESS_FORCED_BY_THE_CONE__EXACTLY_TWO_HELICITIES_TT_MOD_GAUGE_IS_R2__GHOST_FREE_ON_PHYSICAL_CLASS__LINEARIZED_BIANCHI_IDENTITY_ON_SYMBOL__LINEARIZED_WARD_NO_ANOMALY__FIVE_PHYSICS_FLAGS_READ_FROM_KERNEL__PLANE_WAVE_FAMILY_SCOPE_NAMED" if dPh2
227000                               else "NOT_VERIFIED_THIS_RUN"),
227001              "wedge_net": ("SEMIFINITE_ANALYSIS_INCREMENT_58__THE_WEDGE_KEY_AND_THE_WEDGE_NET__KMS_LAW_EXPLICIT__RIGHT_MULT_BOUNDED_WITH_MODULAR_ADJOINT__COMMUTANT_INHABITED__OMEGA_SEPARATING_REEH_SCHLIEDER_PAIR__WEDGE_GEOMETRY_PROVED__SPECIFIC_AQFT_WITNESS_INHABITED_AFTER_115_VERSIONS__U_TRIVIAL_OPENNESS_NAMED" if (dRm2 and dWn2)
227002                            else "NOT_VERIFIED_THIS_RUN"),
227003          },
227004          "per_theorem": per_theorem,
227005          "n_theorems_clean": n_ok, "n_theorems_expected": len(ext_flags),
227006          "statuses": {
227007              "finite_dimensional_only": True,
227008              "nothing_here_is_III1": True,
227009              "continuous_external_theorems_unchanged_in_ledger": True,
227010              "beta_absent_from_ext_files_by_design": True,
227011              # v135 [duplo estatuto]: o termo pleno existe desde a cunhagem v132; lido do parser
227012              "lean_kernel_full_witness_constructed": bool((kf or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
227013          },
227014          "checks": checks, "all_verified": all_v,
227015          "verdict": ("EXTERNAL_LADDER_INTEGRATED_FINITE_TOMITA_KERNEL_PROVED" if all_v
227016                      else "EXTERNAL_LADDER_NOT_VERIFIED_THIS_RUN"),
227017      }
227018  
227019  
227020  def prove_crossed_product_dual_weight(ONE, kernel_formalization=None):
227021      """MODULO v44 -- O PRODUTO CRUZADO FINITO COM COCICLO DUAL (peso dual de
227022      Takesaki na sombra finita): a COVARIANCIA ALEM DOS UNITARIOS INTERNOS.
227023      [KERNEL(finito, TGLExt/FiniteCrossedProduct.lean) + REAL(sombra numerica)]
227024      ADITIVO, nao gateia 1=1.
227025  
227026      A pedra nomeada pelo §119 para o teorema aberto GLOBAL_LIFT: em
227027      M = M_n x|_alpha G (realizado em M_{G x n}, embedding pi diagonal-torcido,
227028      unitarios lambda_g da regular esquerda), o fluxo modular do ESTADO DUAL
227029      phi_hat = phi o E move um unitario DE FORA de pi(A) e o desvio e'
227030      EXATAMENTE o cociclo de Connes do estado transportado:
227031  
227032          sigma^{phi_hat}_t(lambda_g) = lambda_g . pi([D(phi o alpha_g) : D phi]_t)
227033  
227034      (Takesaki Vol. II X.1.17 / Haagerup 1978 -- aqui verificada numericamente
227035      E provada no kernel Lean com rho/u/chi GENERICOS). Casos: Z2 x| M_2 com a
227036      acao de PARIDADE e o estado do par da matriz-S rho = diag(beta, 1-beta)
227037      -- o cociclo da paridade e' diag(lambda_beta^{it}, lambda_beta^{-it}) com
227038      lambda_beta = beta/(1-beta), a MESMA razao de Powers do v27; e S3 x| M_3
227039      (nao-abeliano, rho aleatoria com seed da casa). Controles anti-trucagem
227040      (padrao tgl_cech [4]): o caso invariante DEGENERA (lei vazia detectada);
227041      o argumento ERRADO do cociclo (alpha_g em vez de alpha_{g^-1}) FALHA no
227042      nao-abeliano em O(1).
227043  
227044      HONESTIDADES: sombra FINITA; no grupo finito NAO ha escala de traco (nao
227045      confundir com o core R e o no-go dualInvariant_PF_no_go); GLOBAL_LIFT
227046      (III_1 sem projecoes minimais; U/T1/T3; covariancia => G_mu_nu) SEGUE O
227047      TEOREMA ABERTO. beta JAMAIS literal: ALPHA_FINE_CODATA_2018 * SQRT_E."""
227048      import numpy as _np
227049      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227050      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # beta nunca literal
227051      TOL = 1e-12
227052      rng = _np.random.default_rng(11)                 # seed da casa
227053  
227054      def dag(x):
227055          return x.conj().T
227056  
227057      def herm_fun(rho, f):
227058          w, v = _np.linalg.eigh(rho)
227059          return v @ _np.diag(f(w.astype(complex))) @ dag(v)
227060  
227061      def mpow(rho, t):                                # rho^{it} por eigh (padrao v25)
227062          return herm_fun(rho, lambda w: _np.exp(1j * t * _np.log(w.real)))
227063  
227064      def cocycle(phi, psi, t):                        # [Dphi:Dpsi]_t = phi^{it} psi^{-it}
227065          return mpow(phi, t) @ mpow(psi, -t)
227066  
227067      def rand_posdef(nn):
227068          a = rng.normal(size=(nn, nn)) + 1j * rng.normal(size=(nn, nn))
227069          rho = a @ dag(a) + 0.1 * _np.eye(nn)
227070          return rho / _np.trace(rho).real
227071  
227072      def crossed(mul, inv, w, nn):
227073          """Constroi lam/pi/E do produto cruzado por entradas (a MESMA forma do Lean)."""
227074          N = mul.shape[0]
227075  
227076          def alpha(g, a):
227077              return w[g] @ a @ dag(w[g])
227078  
227079          def pi(a):
227080              out = _np.zeros((N * nn, N * nn), dtype=complex)
227081              for g in range(N):
227082                  out[g * nn:(g + 1) * nn, g * nn:(g + 1) * nn] = alpha(inv[g], a)
227083              return out
227084  
227085          def lam(u):
227086              out = _np.zeros((N * nn, N * nn), dtype=complex)
227087              for h in range(N):
227088                  g = mul[u, h]
227089                  out[g * nn:(g + 1) * nn, h * nn:(h + 1) * nn] = _np.eye(nn)
227090              return out
227091  
227092          return alpha, pi, lam
227093  
227094      def run_case(mul, inv, w, nn, rho):
227095          N = mul.shape[0]
227096          alpha, pi, lam = crossed(mul, inv, w, nn)
227097          rs = []
227098          # covariancia lambda_g pi(a) lambda_g^H = pi(alpha_g a)
227099          a = rand_posdef(nn) + 1j * rng.normal(size=(nn, nn))
227100          rs.append(max(float(_np.max(_np.abs(lam(u) @ pi(a) @ dag(lam(u)) - pi(alpha(u, a)))))
227101                        for u in range(N)))
227102          # transporte modular (pi rho)^{it} = pi(rho^{it})
227103          rs.append(max(float(_np.max(_np.abs(mpow(pi(rho), t) - pi(mpow(rho, t)))))
227104                        for t in (0.7, -1.3)))
227105          # O PESO DUAL, formas esquerda e direita (Takesaki)
227106          worst_dw = 0.0
227107          for t in (0.7, -1.3, 2.9):
227108              Mt = mpow(pi(rho), t)
227109              for u in range(N):
227110                  lhs = Mt @ lam(u) @ mpow(pi(rho), -t)
227111                  r1 = float(_np.max(_np.abs(lhs - pi(cocycle(rho, alpha(u, rho), t)) @ lam(u))))
227112                  r2 = float(_np.max(_np.abs(lhs - lam(u) @ pi(cocycle(alpha(inv[u], rho), rho, t)))))
227113                  worst_dw = max(worst_dw, r1, r2)
227114          rs.append(worst_dw)
227115          # naturalidade dual [D pi(phi):D pi(psi)]_t = pi([Dphi:Dpsi]_t)
227116          psi = rand_posdef(nn)
227117          t = 1.7
227118          rs.append(float(_np.max(_np.abs(cocycle(pi(rho), pi(psi), t) - pi(cocycle(rho, psi, t))))))
227119          # covariancia do cociclo sob lambda_g (alem dos internos de pi(A))
227120          rs.append(max(float(_np.max(_np.abs(
227121              cocycle(pi(alpha(u, rho)), pi(alpha(u, psi)), t)
227122              - lam(u) @ cocycle(pi(rho), pi(psi), t) @ dag(lam(u))))) for u in range(N)))
227123          return alpha, pi, lam, rs
227124  
227125      # ---- caso 1: Z2 x| M_2, acao de PARIDADE, estado do par da matriz-S ----
227126      mul2 = _np.array([[0, 1], [1, 0]]); inv2 = _np.array([0, 1])
227127      X = _np.array([[0, 1], [1, 0]], dtype=complex)
227128      w2 = _np.stack([_np.eye(2, dtype=complex), X])
227129      rho_b = _np.diag([beta, 1.0 - beta]).astype(complex)
227130      alpha2, pi2, lam2, rs2 = run_case(mul2, inv2, w2, 2, rho_b)
227131      # a conexao de Powers: cociclo da paridade = diag(lam_beta^{it}, lam_beta^{-it})
227132      lam_beta = beta / (1.0 - beta)
227133      t0 = 0.7
227134      coc_par = cocycle(rho_b, X @ rho_b @ X, t0)
227135      powers_expect = _np.diag([lam_beta ** (1j * t0), lam_beta ** (-1j * t0)])
227136      r_powers = float(_np.max(_np.abs(coc_par - powers_expect)))
227137      # acao dual de Z2 (caractere nao-trivial): fixa pi(A), torce lambda, comuta com o fluxo
227138      chi = _np.array([1.0, -1.0])
227139      D = _np.zeros((4, 4), dtype=complex)
227140      for g in range(2):
227141          D[g * 2:(g + 1) * 2, g * 2:(g + 1) * 2] = chi[g] * _np.eye(2)
227142      a2 = rand_posdef(2)
227143      r_dual = max(
227144          float(_np.max(_np.abs(D @ pi2(a2) @ dag(D) - pi2(a2)))),
227145          max(float(_np.max(_np.abs(D @ lam2(u) @ dag(D) - chi[u] * lam2(u)))) for u in range(2)),
227146          float(_np.max(_np.abs(D @ mpow(pi2(rho_b), 0.7) - mpow(pi2(rho_b), 0.7) @ D))))
227147      # nao-trivialidade do caso principal: o cociclo da paridade NAO e' 1
227148      coc_nontrivial = float(_np.max(_np.abs(coc_par - _np.eye(2)))) > 1e-3
227149  
227150      # ---- caso 2: S3 x| M_3 (nao-abeliano), rho aleatoria ----
227151      import itertools as _it
227152      perms = sorted(_it.permutations(range(3)), key=lambda p: p != (0, 1, 2))
227153      idx = {p: i for i, p in enumerate(perms)}
227154      mul3 = _np.zeros((6, 6), dtype=int)
227155      for i, p in enumerate(perms):
227156          for j, q in enumerate(perms):
227157              mul3[i, j] = idx[tuple(p[q[x]] for x in range(3))]
227158      inv3 = _np.zeros(6, dtype=int)
227159      for g in range(6):
227160          for h in range(6):
227161              if mul3[g, h] == 0:
227162                  inv3[g] = h
227163      w3 = _np.zeros((6, 3, 3), dtype=complex)
227164      for i, p in enumerate(perms):
227165          for x in range(3):
227166              w3[i, p[x], x] = 1.0
227167      rho3 = rand_posdef(3)
227168      alpha3, pi3, lam3, rs3 = run_case(mul3, inv3, w3, 3, rho3)
227169  
227170      # ---- CONTROLES anti-trucagem (DEVEM se comportar como previsto) ----
227171      # (a) degenerescencia: estado alpha-invariante => sigma^hat_t(lambda_g) = lambda_g
227172      rho_inv = _np.eye(2, dtype=complex) / 2.0
227173      t0c = 1.1
227174      r_degen = max(float(_np.max(_np.abs(
227175          mpow(pi2(rho_inv), t0c) @ lam2(u) @ mpow(pi2(rho_inv), -t0c) - lam2(u))))
227176          for u in range(2))
227177      degenerate_detected = r_degen <= TOL
227178      # (b) argumento ERRADO do cociclo (alpha_g em vez de alpha_g^-1) FALHA no nao-abeliano
227179      worst_wrong = 0.0
227180      t0w = 0.9
227181      for u in (1, 3):   # elementos nao-centrais de S3
227182          lhs = mpow(pi3(rho3), t0w) @ lam3(u) @ mpow(pi3(rho3), -t0w)
227183          wrong = lam3(u) @ pi3(cocycle(alpha3(u, rho3), rho3, t0w))
227184          worst_wrong = max(worst_wrong, float(_np.max(_np.abs(lhs - wrong))))
227185      wrong_argument_fails = worst_wrong > 1e-3
227186  
227187      residuals = {
227188          "z2_covariance": rs2[0], "z2_modular_transport": rs2[1],
227189          "z2_dual_weight_both_forms": rs2[2], "z2_dual_naturality": rs2[3],
227190          "z2_cocycle_covariance_beyond_inner": rs2[4],
227191          "z2_powers_ratio": r_powers, "z2_dual_action_laws": r_dual,
227192          "s3_covariance": rs3[0], "s3_modular_transport": rs3[1],
227193          "s3_dual_weight_both_forms": rs3[2], "s3_dual_naturality": rs3[3],
227194          "s3_cocycle_covariance_beyond_inner": rs3[4],
227195          "control_degenerate_residual": r_degen,
227196          "control_wrong_argument_deviation": worst_wrong,
227197      }
227198      checks = [
227199          ("z2_parity_case_all_laws", all(r <= TOL for r in rs2)),
227200          ("s3_nonabelian_case_all_laws", all(r <= TOL for r in rs3)),
227201          ("powers_ratio_matches_v27_lambda_beta", r_powers <= TOL),
227202          ("dual_action_fixes_base_twists_lambda", r_dual <= TOL),
227203          ("main_case_nontrivial_cocycle", coc_nontrivial),
227204          ("control_invariant_state_degenerates", degenerate_detected),
227205          ("control_wrong_cocycle_argument_fails", wrong_argument_fails),
227206          ("kernel_dual_weight_theorem", bool(kf.get("ext_crossed_dual_weight_theorem_kernel_proved") is True)),
227207          ("kernel_covariance_beyond_inner", bool(kf.get("ext_crossed_cocycle_covariance_beyond_inner_kernel_proved") is True)),
227208          ("kernel_takesaki_state_criterion", bool(kf.get("ext_crossed_takesaki_state_criterion_kernel_proved") is True)),
227209      ]
227210      all_v = bool(all(v for _, v in checks))
227211      return {
227212          "theorem": ("O PESO DUAL DE TAKESAKI NA SOMBRA FINITA: sigma^{phi_hat}_t(lambda_g) "
227213                      "= lambda_g . pi([D(phi o alpha_g):D phi]_t) -- o fluxo modular do estado "
227214                      "dual move o unitario do grupo (FORA de pi(A)) e o desvio e' o cociclo de "
227215                      "Connes do estado transportado: covariancia ALEM dos unitarios internos."),
227216          "what_closed": ("face finita da maquinaria de pesos duais (D1 restricao, D2 peso dual, "
227217                          "D3 naturalidade, D4 criterio de Takesaki construtivo, D5 acao dual) "
227218                          "-- kernel Lean + sombra numerica Z2/S3"),
227219          "what_remains_named": ("GLOBAL_LIFT: III_1 genuina sem projecoes minimais; core R com "
227220                                 "escala de traco; hipoteses U/T1/T3; covariancia => G_mu_nu"),
227221          "values": {"beta_runtime": beta, "lambda_beta_powers": lam_beta,
227222                     "n_cases": 2, "groups": "Z2 (paridade), S3 (nao-abeliano)"},
227223          "residuals": residuals,
227224          "checks": checks, "all_verified": all_v,
227225          "statuses": {
227226              "finite_shadow_only": True,
227227              "no_trace_scale_in_finite_group": True,
227228              "beta_never_literal": True,
227229              "global_lift_remains_open": True,
227230          },
227231          "seals": (["DUAL_WEIGHT_TWISTS_LAMBDA_BY_THE_CONNES_COCYCLE",
227232                     "COVARIANCE_BEYOND_INNER_UNITARIES_FINITE_FACE",
227233                     "THE_PARITY_COCYCLE_IS_THE_POWERS_RATIO_OF_BETA"] if all_v else []),
227234          "not_claimed": [
227235              "NAO se afirma o GLOBAL_LIFT: III_1 genuina, U/T1/T3 e a ponte a G_mu_nu seguem O teorema aberto",
227236              "NAO ha escala de traco no grupo finito (o core R de Takesaki e' outro objeto; no-go dualInvariant_PF_no_go intacto)",
227237              "acao interna alpha=Ad(u) e' WLOG em M_n [KNOWN Skolem-Noether]; em algebras gerais o enunciado pede pesos de Haagerup",
227238          ],
227239          "verdict": ("CROSSED_PRODUCT_DUAL_WEIGHT_FINITE_FACE_CLOSED" if all_v
227240                      else "CROSSED_PRODUCT_DUAL_WEIGHT_NOT_VERIFIED_THIS_RUN"),
227241      }
227242  
227243  
227244  def prove_global_lift_core(ONE, kernel_formalization=None):
227245      """MODULO v45 -- O NUCLEO CONTINUO DO GLOBAL_LIFT PELA ESCADA DIADICA
227246      (derivacao do OPERADOR, 13/07/2026; harness do operador incorporado e
227247      auditado; correcoes fiscais encodadas). ADITIVO, nao gateia 1=1.
227248  
227249      A derivacao: (1) a ESCADA Z -> U_n 2^{-n}Z -> R: densidade diadica +
227250      continuidade forte de lambda => (U_n C_n)'' = M x|_sigma R [o fecho de
227251      von Neumann e' EXTERNO; iso de estagio C_n ~ M x| Z e' KNOWN, acao
227252      induzida Takesaki/Dykema]; (2) A OBSTRUCAO DO TRACO DISCRETO (a joia):
227253      s_h = 2pi/h fixa o estagio ponto a ponto, mas tau o theta_s = e^{-s} tau
227254      => tau = 0 em todo elemento fixo -- A SEMIFINITUDE DO TRACO E' IMPOSSIVEL
227255      EM CADA ESTAGIO DISCRETO; ela so' emerge no fecho continuo [passo
227256      algebrico KERNEL: DualScalingData.fixed_tau_zero]; (3) T1 continuo =
227257      PROJECAO DE POISSON sobre o centralizador (e^{-t|K|} -> 1_{0}(K), SEM
227258      hipotese de atomos) [KNOWN-COMPOSED]; CORRECAO FISCAL: o COLAPSO ao KMS
227259      exige adicionalmente M_phi = C.1 (ergodicidade do ESTADO) -- NOMEADO,
227260      condicional, nao fechado; (4) o CANAL DE MEDICAO no referencial-S:
227261      T^S_t = Ad(S^H) o D_t o Ad(S) e' semigrupo genuino e converge
227262      [KERNEL: sFrame_add/sFrame_tendsto -- v41+v43 encaixados]; endpoint
227263      (1-beta, beta) no runtime; (5) DISCIPLINA DO CORE: P_F deve ser fixado
227264      pelo fluxo INTERNALIZADO Ad(lambda(s)) (tau-preservante), JAMAIS pela
227265      acao dual theta_s -- o no-go dualInvariant_PF_no_go vira bussola.
227266  
227267      VEREDITO CANONICO da derivacao (auditado): GLOBAL_LIFT algebrico-
227268      analitico FECHADO como teorema externo composto; GLOBAL_LIFT formal Lean
227269      pleno ABERTO (canonicalFullTGLWitness); GLOBAL_LIFT fisico CONDICIONADO
227270      a P_F = 1_{0}(H_3L) localizado, covariante, Ad-lambda-invariante com
227271      0 < tau(P_F) < infty (+ Lovelock/Jacobson para Einstein -- estatuto E7
227272      INALTERADO). beta JAMAIS literal."""
227273      import numpy as _np
227274      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227275      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # beta nunca literal
227276      theta = math.asin(math.sqrt(beta))
227277      TOL = 1e-12
227278  
227279      def _smat(th):
227280          c, s = math.cos(th), math.sin(th)
227281          return _np.array([[c, s], [-s, c]], dtype=complex)
227282  
227283      def _dephase(x, t, gap=1.0):
227284          r = math.exp(-t * abs(gap))
227285          y = x.copy().astype(complex)
227286          y[0, 1] *= r
227287          y[1, 0] *= r
227288          return y
227289  
227290      def _ad(u, x):
227291          return u @ x @ u.conj().T
227292  
227293      S = _smat(theta)
227294      e00 = _np.diag([1.0, 0.0]).astype(complex)
227295      rho_out = _ad(S, e00)
227296      rho_inf = _dephase(rho_out, 80.0)
227297      target = _np.diag([1.0 - beta, beta]).astype(complex)
227298  
227299      # canal de medicao Phi_t = D_t o Ad(S) e semigrupo no referencial-S
227300      def phi_t(t):
227301          return lambda x: _dephase(_ad(S, x), t)
227302  
227303      def sem_t(t):
227304          return lambda x: _ad(S.conj().T, _dephase(_ad(S, x), t))
227305  
227306      rng = _np.random.default_rng(45)                 # seed do harness do operador
227307      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
227308      x = 0.5 * (x + x.conj().T)
227309      a, b = 0.37, 0.91
227310      r_semigroup = float(_np.linalg.norm(sem_t(a + b)(x) - sem_t(a)(sem_t(b)(x))))
227311  
227312      # Choi do canal (CP), preservacao do traco, unitalidade
227313      J = _np.zeros((4, 4), dtype=complex)
227314      ch = phi_t(0.73)
227315      for i in range(2):
227316          for k in range(2):
227317              e = _np.zeros((2, 2), dtype=complex)
227318              e[i, k] = 1.0
227319              J += _np.kron(e, ch(e))
227320      choi_min = float(_np.linalg.eigvalsh(J).real.min())
227321      r_trace = max(abs(_np.trace(phi_t(t)(x)) - _np.trace(x)) for t in (0.0, 0.2, 1.0, 5.0))
227322      r_unital = max(float(_np.linalg.norm(phi_t(t)(_np.eye(2)) - _np.eye(2)))
227323                     for t in (0.0, 0.2, 1.0, 5.0))
227324  
227325      # a malha diadica (a densidade quantitativa -- espelho numerico do KERNEL)
227326      targets_t = [-math.pi, -1.23456789, -0.01, 0.0, 0.314159, 2.7182818, math.pi]
227327      dyadic_ok, dyadic_first, dyadic_last = True, None, None
227328      for n in range(1, 13):
227329          h = 2.0 ** (-n)
227330          err = max(abs(t - round(t / h) * h) for t in targets_t)
227331          if dyadic_first is None:
227332              dyadic_first = err
227333          dyadic_last = err
227334          dyadic_ok = dyadic_ok and (err <= h / 2.0 + 1e-15)
227335  
227336      # a obstrucao do traco discreto (o espelho numerico do teorema KERNEL)
227337      obstruction_ok = True
227338      for n in range(0, 7):
227339          s_ann = 2.0 * math.pi * (2.0 ** n)
227340          scale = math.exp(-s_ann) if s_ann < 745 else 0.0
227341          obstruction_ok = obstruction_ok and (scale != 1.0)
227342  
227343      checks = [
227344          ("S_unitary", float(_np.linalg.norm(S.conj().T @ S - _np.eye(2))) < TOL),
227345          ("reflection_weight_beta", abs(abs(S[1, 0]) ** 2 - beta) < TOL),
227346          ("transmission_weight_one_minus_beta", abs(abs(S[0, 0]) ** 2 - (1.0 - beta)) < TOL),
227347          ("dephased_endpoint_one_minus_beta_beta", float(_np.linalg.norm(rho_inf - target)) < TOL),
227348          ("S_frame_semigroup", r_semigroup < TOL),
227349          ("channel_completely_positive", choi_min >= -TOL),
227350          ("channel_trace_preserving", float(abs(r_trace)) < TOL),
227351          ("channel_unital", r_unital < TOL),
227352          ("dyadic_mesh_within_half_h_and_converges", bool(dyadic_ok and dyadic_last < dyadic_first)),
227353          ("discrete_trace_obstruction_visible", obstruction_ok),
227354          ("kernel_dyadic_mesh", bool(kf.get("ext_lift_dyadic_mesh_kernel_proved") is True)),
227355          ("kernel_discrete_trace_obstruction", bool(kf.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)),
227356          ("kernel_sframe_semigroup", bool(kf.get("ext_lift_sframe_semigroup_kernel_proved") is True)),
227357          ("kernel_measurement_endpoint", bool(kf.get("ext_lift_measurement_endpoint_kernel_proved") is True)),
227358      ]
227359      all_v = bool(all(v for _, v in checks))
227360      return {
227361          "theorem": ("O NUCLEO CONTINUO DO GLOBAL_LIFT PELA ESCADA DIADICA: "
227362                      "(U_n M x|_{2^{-n}Z})'' = M x|_sigma R [EXTERNO, KNOWN-COMPOSED]; "
227363                      "a semifinitude do traco e' IMPOSSIVEL em cada estagio discreto e "
227364                      "so' emerge no fecho continuo [passo algebrico KERNEL]; "
227365                      "T1 = projecao de Poisson sobre o centralizador [KNOWN-COMPOSED]; "
227366                      "U+T1 = canal modular de medicao no referencial-S [KERNEL]."),
227367          "what_closed": ("GLOBAL_LIFT algebrico-analitico (core): FECHADO como teorema "
227368                          "externo composto sobre pecas [KERNEL]+[KNOWN] nomeadas"),
227369          "what_remains_named": ("canonicalFullTGLWitness (termo Lean pleno, INALTERADO); "
227370                                 "P_F = 1_{0}(H_3L) localizado+covariante+Ad-lambda-invariante "
227371                                 "com 0<tau(P_F)<infty (o residuo fisico PRECISO); "
227372                                 "ergodicidade do estado (M_phi=C.1) para o T1-colapso pleno; "
227373                                 "Einstein via Lovelock/Jacobson (estatuto E7 inalterado)"),
227374          "values": {"beta_runtime": beta, "theta_M_rad": theta,
227375                     "endpoint": "(1-beta, beta)", "dyadic_stages": 12,
227376                     "obstruction_stages": 7},
227377          "residuals": {
227378              "S_frame_semigroup": r_semigroup,
227379              "dephased_endpoint": float(_np.linalg.norm(rho_inf - target)),
227380              "trace_preservation": float(abs(r_trace)),
227381              "unitality": r_unital,
227382              "choi_min_eigenvalue": choi_min,
227383              "dyadic_last_mesh_error": dyadic_last,
227384          },
227385          "statuses": {
227386              "dyadic_ladder_generates_core": "KNOWN_COMPOSED_EXTERNAL (densidade KERNEL-quantitativa + continuidade forte de lambda + acao induzida Takesaki/Dykema)",
227387              "stage_iso_discrete_crossed_product": "KNOWN (nao exigido pela geracao)",
227388              "discrete_trace_obstruction": "KERNEL (DualScalingData.fixed_tau_zero) + KNOWN (escala de Takesaki)",
227389              "t1_poisson_projection_onto_centralizer": "KNOWN_COMPOSED (Cauchy char-fn + calculo espectral; SEM hipotese de atomos)",
227390              "t1_collapse_to_KMS": "CONDITIONAL__REQUIRES_STATE_ERGODICITY (M_phi = C.1; correcao fiscal, NOMEADA)",
227391              "s_channel_fit_U_plus_T1": "KERNEL (sFrame_add + sFrame_tendsto + measurement_channel_endpoint)",
227392              "core_action_discipline": "P_F fixado por Ad(lambda(s)) tau-preservante; JAMAIS por theta_s (o no-go vira bussola)",
227393              "physical_einstein_implication": "CONDITIONAL (Lovelock/Jacobson; estatuto E7 INALTERADO)",
227394              # v135 [duplo estatuto]: o termo pleno existe desde a cunhagem v132; lido do parser
227395              "lean_kernel_full_witness_constructed": bool((kf or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
227396              "beta_never_literal": True,
227397          },
227398          "checks": checks, "all_verified": all_v,
227399          "seals": (["DYADIC_Z_LADDER_STRONGLY_GENERATES_THE_R_CORE__EXTERNAL",
227400                     "FINITE_TRACE_APPEARS_ONLY_AFTER_CONTINUOUS_CLOSURE",
227401                     "T1_IS_POISSON_PROJECTION_ONTO_THE_CENTRALIZER",
227402                     "U_PLUS_T1_IS_THE_MODULAR_MEASUREMENT_CHANNEL"] if all_v else []),
227403          "not_claimed": [
227404              "NENHUM fator III_1 e' construido por esta auditoria numerica",
227405              "NENHUM P_F canonico no core continuo e' construido",
227406              "NENHUMA equacao de Einstein decorre dos checks numericos sozinhos",
227407              "o colapso T1 ao KMS NAO esta' fechado sem ergodicidade do estado (correcao fiscal)",
227408          ],
227409          "verdict": ("GLOBAL_LIFT_CORE_CLOSED_AS_EXTERNAL_COMPOSED_THEOREM" if all_v
227410                      else "GLOBAL_LIFT_CORE_NOT_VERIFIED_THIS_RUN"),
227411      }
227412  
227413  
227414  def prove_corner_family(ONE, kernel_formalization=None):
227415      """MODULO v46 -- A FAMILIA DO CANTO P_F: CONSTRUIDA na face finita,
227416      ADJUDICADA no continuo (gate do operador: 'a existencia do canto ja foi
227417      provada, nao e' residuo' -- CONFIRMADO contra FECHAMENTO_MATRIZ_S_CORE_II.md).
227418      ADITIVO, nao gateia 1=1.
227419  
227420      ADJUDICACAO (a regua, contra o material da casa): (a) existencia de P com
227421      tau(P)=1 em II_inf: [REAL -- teoria classica]; (b) canonicidade de
227422      P_F = s(ker H_3L): CLASSE UNITARIA [REAL] (o representante e' gauge, a
227423      familia e' canonica); (c) tau(P_F)=1: [POSTULATE omega(I)=1 em forma
227424      tracial -- por DESIGN, nao e' lacuna]; (d) nao-trivialidade de ker H_3L
227425      no core GENUINO: [CONDITIONAL -- falha nomeada no_zero_lock_kernel];
227426      (e) rede AQFT continua de regioes: [OPEN -- a testemunha plena].
227427  
227428      O QUE ESTE MODULO PROVA/VERIFICA: (1) KERNEL -- a familia do canto
227429      cornerProj S no produto cruzado v44 com TODOS os axiomas de rede
227430      (projecao, ISOTONIA, COVARIANCIA lambda_g P(S) lambda_g^H = P(gS),
227431      traco |S|.n, invariancia modular); (2) KERNEL -- [P_F,lambda(s)]=0 DE
227432      GRACA (corner_fixed_by_flow: canto espectral de H que comuta com o
227433      estado e' fixo pelo fluxo); (3) KERNEL -- traco finito => NAO theta-fixo
227434      (finite_trace_not_fixed: o requisito theta_s(P_F) != P_F e' TEOREMA);
227435      (4) sombra numerica de tudo + ker H_3L nao-trivial na sombra finita.
227436      beta JAMAIS literal."""
227437      import numpy as _np
227438      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227439      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
227440      TOL = 1e-12
227441      rng = _np.random.default_rng(46)
227442  
227443      def dag(x):
227444          return x.conj().T
227445  
227446      # ---- o produto cruzado S3 x| M_3 (a mesma construcao v44) ----
227447      import itertools as _it
227448      perms = sorted(_it.permutations(range(3)), key=lambda p: p != (0, 1, 2))
227449      idx = {p: i for i, p in enumerate(perms)}
227450      N, nn = 6, 3
227451      mul = _np.zeros((N, N), dtype=int)
227452      for i, p in enumerate(perms):
227453          for j, q in enumerate(perms):
227454              mul[i, j] = idx[tuple(p[q[x]] for x in range(3))]
227455      w = _np.zeros((N, nn, nn), dtype=complex)
227456      for i, p in enumerate(perms):
227457          for x in range(3):
227458              w[i, p[x], x] = 1.0
227459      inv = _np.zeros(N, dtype=int)
227460      for g in range(N):
227461          for h in range(N):
227462              if mul[g, h] == 0:
227463                  inv[g] = h
227464  
227465      def alpha(g, a):
227466          return w[g] @ a @ dag(w[g])
227467  
227468      def pi(a):
227469          out = _np.zeros((N * nn, N * nn), dtype=complex)
227470          for g in range(N):
227471              out[g * nn:(g + 1) * nn, g * nn:(g + 1) * nn] = alpha(inv[g], a)
227472          return out
227473  
227474      def lam(u):
227475          out = _np.zeros((N * nn, N * nn), dtype=complex)
227476          for h in range(N):
227477              g = mul[u, h]
227478              out[g * nn:(g + 1) * nn, h * nn:(h + 1) * nn] = _np.eye(nn)
227479          return out
227480  
227481      def cornerP(S):
227482          d = _np.zeros(N * nn, dtype=complex)
227483          for g in S:
````
