<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 458 de 484 · reading edition, part 458 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 415.400 a 416.013 do um.py; bytes [72537002, 72612611) da fonte (o original exato desta faixa: `curl -L -r 72537002-72612610 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V379_OPERATOR_VERBATIM` (l. 415.577), `_TER_FLAGS_V379` (l. 415.582), `_V379_STONES` (l. 415.590), `_V379_GUARDA` (l. 415.591), `_V379_FINITE_CLAUSE` (l. 415.592), `_V379_STATUTE` (l. 415.596), `_v379_own_source_matches` (l. 415.600), `prove_the_elementary_reason_v379` (l. 415.610), `_V378_OPERATOR_VERBATIM` (l. 415.709), `_DLC_FLAGS_V378` (l. 415.714), `_V378_STONES` (l. 415.722), `_V378_BANCADA_FILES` (l. 415.723) e mais 10
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0457.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0459.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0458.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
415400      K6, M6, KO6, MO6 = T6.get("KMS") or {}, T6.get("MAY") or {}, O6.get("KMS") or {}, O6.get("MAY") or {}
415401      vK = lambda st, rn: str(((st.get("vereditos") or {}).get(rn) or {}).get("veredito") or "")
415402      pl = lambda st, rn, k: ((st.get("por_leitura") or {}).get(rn) or {}).get(k)
415403      cz = lambda st: {k: float((c or {}).get("z") or 0.0) for k, c in (st.get("controles") or {}).items()}
415404      kms_pair_falsified = all(vK(st, rn).endswith("FALSIFIED_AT_DELAY_LAW") for st in (K6, KO6) for rn in ("R1_peso1", "R2_peso2_2theta"))
415405      kms_power_before = all(((((f6po.get("poder") or {}).get(sub) or {}).get("KMS") or {}).get("por_leitura") or {}).get(rn, {}).get("poder", 0.0) >= 5.0 for sub in ("todos", "o4") for rn in ("R1_peso1", "R2_peso2_2theta"))
415406      kms_sys_ok = all((pl(st, rn, "sistematica_relativa") or 9.0) <= 0.3 for st in (K6, KO6) for rn in ("R1_peso1", "R2_peso2_2theta"))
415407      may_inconclusive = all(vK(M6, rn).endswith("INCONCLUSIVE_SYSTEMATICS") for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado"))
415408      ctrl_mute_kms = bool(K6.get("controles")) and bool(KO6.get("controles")) and all(abs(z) < 3.0 for st in (K6, KO6) for z in cz(st).values())
415409      may_ctrl_v3 = {"todos": cz(M6), "o4": cz(MO6)}
415410      may_ctrl_flag_due = all(abs(float(may_ctrl_v3[sub].get("x0.5") or 0.0)) >= 5.0 for sub in ("todos", "o4"))
415411      flag_written = _v380_has_str(f6r, "DELAY_CONTROL_RESPONDS")
415412      o4_is_subsample = int(KO6.get("n_eventos") or 0) < int(K6.get("n_eventos") or 0) and int(KO6.get("n_eventos") or 0) >= 150
415413      # ---- V4 (nao cega)
415414      V4T = (v4r.get("resultados") or {}).get("todos") or {}; V4M, V4K = V4T.get("MAY") or {}, V4T.get("KMS") or {}
415415      v4_declared_not_blind = ("NÃO cega" in str(v4e.get("cegueira", "")) or "NAO cega" in str(v4e.get("cegueira", ""))) and ("NÃO cega" in str(v4r.get("fase", "")) or "NAO cega" in str(v4r.get("fase", "")))
415416      v4_sin2theta_may_falsified = vK(V4M, "R2_peso2_2theta").endswith("FALSIFIED_AT_DELAY_LAW")
415417      v4_may_ctrl_max = max([abs(z) for z in cz(V4M).values()] or [0.0])
415418      v4_kms_same = all(vK(V4K, rn).endswith("FALSIFIED_AT_DELAY_LAW") for rn in ("R1_peso1", "R2_peso2_2theta"))
415419      v4_sqrt_beta_may_inconclusive = vK(V4M, "R1_peso1").endswith("INCONCLUSIVE_SYSTEMATICS")
415420      v4_third_amendment_rule = any("terceira vez" in str(r) for r in (v4e.get("regra_de_veredito") or []))
415421      # ---- V5 (a lei de atraso de dezembro/2025 do acervo; CEGA so quanto a lei nova)
415422      V5T = (v5r.get("resultados") or {}).get("todos") or {}; V5D = V5T.get("DEC") or {}; V5O = ((v5r.get("resultados") or {}).get("o4") or {}).get("DEC") or {}
415423      _ceg = str(v5e.get("cegueira", "")).upper()
415424      v5_blind = (_ceg.startswith("CEGA") and "NÃO CEGA" not in _ceg and "NAO CEGA" not in _ceg and "DEC" in str((v5e.get("leis_de_atraso") or {}).keys())
415425                  and "24/12/2025" in str((v5e.get("lei_nova") or {}).get("fonte", "")) and "DECLARADO" in str((v5e.get("lei_nova") or {}).get("estatuto", "")))
415426      dec_pair_falsified = all(vK(st, rn).endswith("FALSIFIED_AT_DELAY_LAW") for st in (V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta"))
415427      dec_sys_ok = all((pl(st, rn, "sistematica_relativa") or 9.0) <= 0.3 for st in (V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta"))
415428      dec_r3_power = pl(V5D, "R3_quadrado", "poder")
415429      dec_r3_label = vK(V5D, "R3_quadrado")
415430      dec_r3_power_blind = ((((((v5po.get("poder") or {}).get("todos") or {}).get("DEC") or {}).get("por_leitura") or {}).get("R3_quadrado") or {}).get("poder"))
415431      v5_clause_text = any("NOT_FALSIFIED_UNDERPOWERED" in str(r) and "R3" in str(r) for r in (v5e.get("regra_de_veredito") or []))
415432      v5_clause_applied = dec_r3_label.endswith("NOT_FALSIFIED_UNDERPOWERED")
415433      ctrl_mute_dec = bool(V5D.get("controles")) and bool(V5O.get("controles")) and all(abs(z) < 3.0 for st in (V5D, V5O) for z in cz(st).values())
415434      # ---- (7) cronometros com covariancia
415435      F7 = f7r.get("familias") or {}; T7 = ((F7.get("T_dr2_cc") or {}).get("leituras") or {}).get("acumulada") or {}; S7 = ((F7.get("S_dr2_escada_cc") or {}).get("leituras") or {}).get("acumulada") or {}
415436      lnB7 = (f7r.get("resumo") or {}).get("lnB_sombra_vs_acumulada") or {}
415437      tz = lambda d, k: (d.get(k) or {}).get("z_ganho_da_lei")
415438      # ---- banco
415439      n_ok_bank, n_jobs_bank = int(bank.get("n_ok") or 0), int(bank.get("n_jobs") or 0)
415440      bank_status = {}
415441      for s_ in (bank.get("series") or []):
415442          bank_status[str((s_ or {}).get("status"))] = bank_status.get(str((s_ or {}).get("status")), 0) + 1
415443      n_nan_bank, n_out_bank = int(bank_status.get("NAN_IN_WINDOW") or 0), int(bank_status.get("WINDOW_OUTSIDE_FILE") or 0)
415444      n_hdf5_bank = len({(s_ or {}).get("hdf5") for s_ in (bank.get("series") or [])})
415445      # ---- os vereditos, guardados
415446      vereditos = [str(f5r.get("veredito") or ""), str(val.get("veredito") or "")] + [vK(st, rn) for st in (K6, M6, KO6, V4M, V4K, V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")] + [str(f7r.get("veredito") or "")]
415447      checks = [
415448          ("Os 18 artefatos das Fases 5, 6 (V3, poder, diagnostico, amostra, remanescentes; emendas V4 e V5 com os seus poderes), 7, a covariancia e o manifesto do banco LIDOS POR HASH (bytes e texto LF) do cache do rito",
415449           all(lidos.get(k) is not None for k in _V380_FILES) and len(_V380_FILES) == 18),
415450          ("Cada RESULTADO conferiu o sha256 do SEU pre-registro, e o hash bate com o arquivo lido aqui (F5, F6, V4 e V5 com as emendas, F7)",
415451           str(f5r.get("preregistro_sha256")) == str(hashes["f5_pre"]["sha256_bytes"]) and str(f6r.get("preregistro_sha256")) == str(hashes["f6_pre"]["sha256_bytes"])
415452           and str(v4r.get("preregistro_sha256")) == str(hashes["v4_emenda"]["sha256_bytes"]) and str(v5r.get("preregistro_sha256")) == str(hashes["v5_emenda"]["sha256_bytes"])
415453           and str(f7r.get("preregistro_sha256")) == str(hashes["f7_pre"]["sha256_bytes"])),
415454          ("Os TRES poderes gravados ANTES de abrir (V3, V4, V5) batem, por sha256, com o que cada RESULTADO declara ter lido",
415455           str(f6r.get("poder_antes_de_abrir_sha256")) == str(hashes["f6_poder"]["sha256_bytes"]) and str(v4r.get("poder_antes_de_abrir_sha256")) == str(hashes["v4_poder"]["sha256_bytes"])
415456           and str(v5r.get("poder_antes_de_abrir_sha256")) == str(hashes["v5_poder"]["sha256_bytes"])),
415457          ("beta_tgl dos tres RESULTADOS e dos pre-registros = alpha.sqrt(e) do core a 1e-9 relativo (nunca literal)",
415458           beta > 0 and all(abs(float(x) / beta - 1.0) < 1e-9 for x in (f5r.get("beta_tgl"), f6r.get("beta_tgl"), f7r.get("beta_tgl"), f6p.get("beta_runtime"), f7p.get("beta_tgl_runtime")) if x is not None)
415459           and all(x is not None for x in (f5r.get("beta_tgl"), f6r.get("beta_tgl"), f7r.get("beta_tgl")))),
415460          ("(5) SH0ES na Bancada: 1657 SNe (1580 + 77 calibradores Cefeida em 37 hospedeiras) e a validacao do H0 da escada presente, com z contra um alvo que o pre-registro marca [DECLARADO] (nao relido na fonte)",
415461           int((f5r.get("pantheon_sh0es") or {}).get("n") or 0) == 1657 and int((f5r.get("pantheon_sh0es") or {}).get("n_calibradores") or 0) == 77 and val.get("H0") is not None and val.get("z_vs_alvo") is not None
415462           and "DECLARADO" in alvo_H0),
415463          ("(6) A amostra pre-registrada: 244 BBH (m2 >= 3 Msun, SNR >= 8, p_astro >= 0,5; H1 e L1), 484 series com sha256 no pre-registro, 4 ausentes ditas",
415464           int(f6a.get("n") or 0) == 244 and int((f6p.get("amostra") or {}).get("n_series") or 0) == 484 and len((f6p.get("amostra") or {}).get("faltam") or []) == 4),
415465          ("(6) As TRES leituras da amplitude e as DUAS leis de atraso estao no pre-registro; a raiz entra como amplitude (v379), nao como operacao sobre o strain",
415466           set((f6p.get("leituras") or {}).keys()) == {"R1_peso1", "R2_peso2_2theta", "R3_quadrado"} and set((f6p.get("leis_de_atraso") or {}).keys()) == {"MAY", "KMS"} and "g = √|h|" in str(f6p.get("o_que_se_testa", ""))),
415467          ("(6) O PODER foi gravado ANTES de abrir: KMS R1 e R2 >= 5 sigma em «todos» e em «o4»", kms_power_before),
415468          ("(6) O par (sqrt(beta) ou sin 2theta_M, 2pi/kappa) FALSIFIED_AT_DELAY_LAW em «todos» (240 BBH) e na SUBAMOSTRA cega «o4» (173 dos 240 -- nao uma replica independente), com sistematica relativa <= 0,3 e controles mudos nas duas",
415469           kms_pair_falsified and kms_sys_ok and ctrl_mute_kms and int(K6.get("n_eventos") or 0) >= 200 and o4_is_subsample),
415470          ("(6) A lei MAY INCONCLUSIVE_SYSTEMATICS pela regra 2 (descasamento no atraso curto); o diagnostico post hoc esta dito como post hoc", may_inconclusive and "POST HOC" in str(f6d.get("estatuto", "")).upper()),
415471          ("(6) DESVIO DITO: na V3 o controle tau/2 da lei MAY respondeu ACIMA da bandeira pre-registrada (|z| >= 5 em «todos» e «o4») e o pipeline NAO gravou DELAY_CONTROL_RESPONDS -- o rotulo coincide pela regra 2",
415472           may_ctrl_flag_due and not flag_written and may_inconclusive),
415473          ("(V4) A emenda e NAO CEGA, dita no pre-registro da emenda e no resultado; sin 2theta x MAY sai FALSIFIED com os controles abaixo da bandeira de 5 sigma; sqrt(beta) x MAY segue INCONCLUSIVE como limite "
415474           "deste estimador (regra V4: nao se emenda uma terceira vez); KMS inalterado",
415475           v4_declared_not_blind and v4_sin2theta_may_falsified and v4_may_ctrl_max < 5.0 and v4_kms_same and v4_sqrt_beta_may_inconclusive and v4_third_amendment_rule),
415476          ("(V5) A lei de atraso de 24/12/2025 do acervo (2GM_f/(beta c^3), ~14 periodos; [DECLARADO -- derivacao por IA sob direcao do operador; nunca testada nesse atraso]), CEGA SO quanto a lei nova (V3 e V4 "
415477           "ja abertas): o par (sqrt(beta) ou sin 2theta, DEC) FALSIFIED_AT_DELAY_LAW em «todos» e na subamostra cega «o4» com sistematica <= 0,3 e controles mudos",
415478           v5_blind and dec_pair_falsified and dec_sys_ok and ctrl_mute_dec),
415479          ("(V5) DESVIO DITO: o par do proprio documento (beta, DEC) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2 (sistematica relativa a amplitude minuscula > 0,3) com poder < 5 sigma; a clausula V5 da "
415480           "emenda (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) esta no pre-registro e NAO foi aplicada pelo pipeline -- sem poder, nao falsificado",
415481           dec_r3_label.endswith("INCONCLUSIVE_SYSTEMATICS") and dec_r3_power is not None and float(dec_r3_power) < 5.0 and v5_clause_text and not v5_clause_applied),
415482          ("(7) As tres variantes de covariancia presentes nas familias T, S, U; a covariancia importada com os 4 arquivos do repositorio por sha256 e a receita dita",
415483           all(v in T7 and v in S7 and v in lnB7 for v in ("diagonal", "moresco2020", "moresco2020_todos")) and len(cov.get("arquivos") or {}) == 4 and "IMF" in str(cov.get("receita", ""))),
415484          ("(7) Os 15 pontos de Moresco casados com a fonte (sem o arredondamento do artigo); os 17 outros diagonais -- dito na nota", len((cov.get("pontos") or {}).get("casamento") or []) == 15 and "diagonais" in str(cov.get("nota", ""))),
415485          ("O banco de GW: manifesto do O4 lido por hash; as 354 series somam OK + NaN na janela + janela fora do arquivo (>= 300 OK; os NaN e as janelas fora sao ditos no veredito)",
415486           n_jobs_bank == 354 and n_ok_bank >= 300 and sum(bank_status.values()) == n_jobs_bank and n_ok_bank + n_nan_bank + n_out_bank == n_jobs_bank),
415487          ("Nenhuma palavra proibida em nenhum veredito lido (a MESMA guarda do rito); cada veredito de fase existe", all(vereditos) and not any(_V380_GUARDA.search(v) for v in vereditos)),
415488          ("O «100 sigma» de dezembro NAO foi refeito: o pre-registro da Fase 6 o declara retirado (v340); rota examinada nao se refaz", "v340" in str(f6p.get("o_que_se_testa", "")) and "não se refaz" in str(f6p.get("o_que_se_testa", ""))),
415489          ("As erratas ao lado deste modulo: SEIS da auditoria de 28/09 + UMA da v378 + UMA nota (8 entradas), sem palavra proibida",
415490           len(_V380_ERRATAS_BESIDE) == 8 and all(k in _V380_ERRATAS_BESIDE for k in _V380_ERRATAS_AUDITORIA) and len(_V380_ERRATAS_AUDITORIA) == 6
415491           and not any(_V380_GUARDA.search(s_) for s_ in _V380_ERRATAS_BESIDE.values())),
415492          ("O operador, verbatim: as quatro ordens de 01/10/2026", all(_V380_OPERATOR_VERBATIM.get(k) for k in ("sh0es_20261001", "radical_20261001", "bank_20261001", "solve_20261001"))),
415493          ("Hash de BYTES e de TEXTO normalizado a LF lado a lado em cada artefato (EV-08): os artefatos onde diferem sao exatamente os que tem CRLF, e a diferenca e dita no veredito",
415494           all(h["sha16_text_lf"] and h["sha16_bytes"] for h in hashes.values()) and all((hashes[k]["crlf"] or 0) > 0 for k in crlf_differs) and all((h["crlf"] or 0) == 0 for k, h in hashes.items() if k not in crlf_differs)),
415495      ]
415496      ok = all(v for _, v in checks)
415497      if ok:
415498          verdict = ("TGL_BANCADA_FASES_5_6_7_V380__READ_BY_HASH_BYTES_AND_LF_TEXT__TEXT_VS_BYTES_DIFFER_%d_CRLF__SH0ES_IN_THE_BENCH_H0_LADDER_%s_PM_%s_Z_%s_VS_DECLARED_TARGET__"
415499                     "ECHO_V3_244_BBH_O1_O4_THREE_READINGS_TWO_DELAY_LAWS__KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW_Z_EXCL_%s_AND_%s__BLIND_O4_SUBSAMPLE_%d_OF_%d_Z_EXCL_%s_AND_%s__"
415500                     "POWER_RECORDED_BEFORE_OPENING__MAY_INCONCLUSIVE_SYSTEMATICS__MAY_TAU_HALF_CONTROL_RESPONDS_Z_%s_O4_%s_FLAG_NOT_WRITTEN_BY_PIPELINE_STATED__"
415501                     "AMENDMENT_V4_NOT_BLIND_SIN2THETA_MAY_FALSIFIED_Z_%s_CONTROLS_MAX_Z_%s__SQRT_BETA_MAY_INCONCLUSIVE_IS_THE_ESTIMATOR_LIMIT__"
415502                     "CC_COVARIANCE_MORESCO2020_T_LAW_GAIN_Z_%s_VS_DIAG_%s__U_LNB_SHADOW_VS_ACCUMULATED_%s_VS_DIAG_%s__"
415503                     "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_%s_AND_%s_O4_%s_AND_%s__"
415504                     "DOC_PAIR_BETA_DEC_INCONCLUSIVE_SYSTEMATICS_BY_RULE_2_POWER_%s_BLIND_POWER_%s__V5_CLAUSE_UNDERPOWERED_NOT_APPLIED_STATED__FOURTH_ARCHIVE_LAW_ALPHA_SQUARED_NOT_TESTED_OUTSIDE_SEGMENT__"
415505                     "GW_BANK_%d_OF_%d_SERIES_OK_%d_NAN_%d_OUTSIDE__PAIR_FALSIFIED_NOT_THE_THEORY__DECEMBER_100SIGMA_STAYS_RETIRED__ERRATA_BESIDE_6_PLUS_V378_1_PLUS_NOTE_1__NOT_A_CONFIRMATION__GATE_UNTOUCHED"
415506                     % (len(crlf_differs), _v378_tag(val.get("H0", 0.0)), _v378_tag(val.get("sigma_H0", 0.0)), _v378_tag(val.get("z_vs_alvo", 0.0)),
415507                        _v378_tag(pl(K6, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(K6, "R2_peso2_2theta", "z_excl") or 0.0), int(KO6.get("n_eventos") or 0), int(K6.get("n_eventos") or 0),
415508                        _v378_tag(pl(KO6, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(KO6, "R2_peso2_2theta", "z_excl") or 0.0),
415509                        _v378_tag(may_ctrl_v3["todos"].get("x0.5") or 0.0), _v378_tag(may_ctrl_v3["o4"].get("x0.5") or 0.0),
415510                        _v378_tag(pl(V4M, "R2_peso2_2theta", "z_excl") or 0.0), _v378_tag(v4_may_ctrl_max), _v378_tag(tz(T7, "moresco2020") or 0.0), _v378_tag(tz(T7, "diagonal") or 0.0),
415511                        _v378_tag(lnB7.get("moresco2020", 0.0)), _v378_tag(lnB7.get("diagonal", 0.0)),
415512                        _v378_tag(pl(V5D, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(V5D, "R2_peso2_2theta", "z_excl") or 0.0), _v378_tag(pl(V5O, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(V5O, "R2_peso2_2theta", "z_excl") or 0.0),
415513                        _v378_tag(dec_r3_power or 0.0), _v378_tag(dec_r3_power_blind or 0.0),
415514                        n_ok_bank, n_jobs_bank, n_nan_bank, n_out_bank))
415515      else:
415516          verdict = "TGL_BANCADA_FASES_5_6_7_V380__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACTS_ABSENT" if any(lidos.get(k) is None for k in _V380_FILES) else "CHECKS_FAILED")
415517      num = lambda x, n=5: _v378_num(x, n)
415518      return {"operator_verbatim": dict(_V380_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "hashes": hashes, "crlf_differs": crlf_differs,
415519              "fase5": {"veredito": str(f5r.get("veredito") or ""), "validacao": {k: num(val.get(k)) for k in ("H0", "sigma_H0", "Omega_m", "z_vs_alvo")}, "validacao_veredito": str(val.get("veredito") or ""),
415520                        "alvo_H0": alvo_H0, "P_sombra": {"delta": num(P5.get("delta")), "sigma_delta": num(P5.get("sigma_delta")), "z_delta": num(P5.get("z_delta")), "z_tensao": num(P5.get("z_tensao"))},
415521                        "lnB_sombra_vs_acumulada_S": num(S5.get("lnB_sombra_vs_acumulada_S")), "n": (f5r.get("pantheon_sh0es") or {}).get("n")},
415522              "fase6": {"veredito_principal": f6r.get("veredito_principal"), "n_series_cego": f6r.get("n_series_cego"), "faltam": f6r.get("faltam"),
415523                        "todos_KMS": {"n_eventos": K6.get("n_eventos"), "a": num(K6.get("a")), "sigma_usado": num(K6.get("sigma_usado")), "z_det": num(K6.get("z_det")), "sistematica_abs": num(K6.get("sistematica_abs")),
415524                                      "z_excl_R1": num(pl(K6, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(K6, "R2_peso2_2theta", "z_excl")), "poder_R1": num(pl(K6, "R1_peso1", "poder")), "poder_R2": num(pl(K6, "R2_peso2_2theta", "poder")),
415525                                      "sist_rel_R1": num(pl(K6, "R1_peso1", "sistematica_relativa")), "sist_rel_R2": num(pl(K6, "R2_peso2_2theta", "sistematica_relativa")),
415526                                      "controles_z": {k: num(z) for k, z in cz(K6).items()}},
415527                        "o4_KMS_cego": {"n_eventos": KO6.get("n_eventos"), "subamostra_de_todos": o4_is_subsample, "a": num(KO6.get("a")), "sigma_usado": num(KO6.get("sigma_usado")),
415528                                        "z_excl_R1": num(pl(KO6, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(KO6, "R2_peso2_2theta", "z_excl")), "controles_z": {k: num(z) for k, z in cz(KO6).items()}},
415529                        "maio_KMS_nao_cego": {rn: vK((R6.get("maio") or {}).get("KMS") or {}, rn) for rn in ("R1_peso1", "R2_peso2_2theta")},
415530                        "todos_MAY": {"a": num(M6.get("a")), "sigma_usado": num(M6.get("sigma_usado")), "sistematica_abs": num(M6.get("sistematica_abs")), "controles_z": {k: num(z) for k, z in cz(M6).items()}},
415531                        "controles_MAY_v3_z": {sub: {k: num(z) for k, z in d.items()} for sub, d in may_ctrl_v3.items()}, "flag_delay_control_written_by_pipeline": flag_written,
415532                        "leituras": f6p.get("leituras"), "visto_antes": f6p.get("visto_antes"), "diag_post_hoc": {"estatuto": f6d.get("estatuto"), "MAY_x05": ((f6d.get("stacks") or {}).get("MAY") or {}).get("x0.5")}},
415533              "emenda_v4": {"cegueira": v4e.get("cegueira"), "o_que_muda": v4e.get("o_que_muda"), "todos_MAY": {"a": num(V4M.get("a")), "sigma_usado": num(V4M.get("sigma_usado")), "sistematica_abs": num(V4M.get("sistematica_abs")),
415534                            "z_excl_R2": num(pl(V4M, "R2_peso2_2theta", "z_excl")), "sist_rel_R1": num(pl(V4M, "R1_peso1", "sistematica_relativa")), "controles_max_z": num(v4_may_ctrl_max)},
415535                            "vereditos_todos": {law: {rn: vK(V4T.get(law) or {}, rn) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")} for law in ("MAY", "KMS")},
415536                            "regra_terceira_emenda": v4_third_amendment_rule},
415537              "emenda_v5": {"cegueira": v5e.get("cegueira"), "lei_nova": (v5e.get("lei_nova") or {}).get("formula"), "fonte": (v5e.get("lei_nova") or {}).get("fonte"), "estatuto": (v5e.get("lei_nova") or {}).get("estatuto"),
415538                            "todos_DEC": {"n_eventos": V5D.get("n_eventos"), "a": num(V5D.get("a")), "sigma_usado": num(V5D.get("sigma_usado")), "z_det": num(V5D.get("z_det")), "sistematica_abs": num(V5D.get("sistematica_abs")),
415539                                          "z_excl_R1": num(pl(V5D, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(V5D, "R2_peso2_2theta", "z_excl")), "poder_R3": num(dec_r3_power), "sist_rel_R3": num(pl(V5D, "R3_quadrado", "sistematica_relativa")),
415540                                          "controles_z": {k: num(z) for k, z in cz(V5D).items()}},
415541                            "o4_DEC_cego": {"n_eventos": V5O.get("n_eventos"), "a": num(V5O.get("a")), "z_excl_R1": num(pl(V5O, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(V5O, "R2_peso2_2theta", "z_excl")), "controles_z": {k: num(z) for k, z in cz(V5O).items()}},
415542                            "vereditos_todos_DEC": {rn: vK(V5D, rn) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")},
415543                            "R3_rotulo_emitido": dec_r3_label, "poder_R3_cego": num(dec_r3_power_blind), "clausula_v5_no_preregistro": v5_clause_text, "clausula_v5_aplicada_pelo_pipeline": v5_clause_applied,
415544                            "leitura": ("o par do documento de 24/12/2025 (amplitude beta) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2 (sistematica relativa a amplitude minuscula > 0,3), com poder < 5 sigma; "
415545                                        "a clausula V5 da emenda (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) nao foi aplicada pelo pipeline -- desvio dito, nao corrigido por cima: sem poder, nao falsificado; "
415546                                        "as leituras radicais sqrt(beta) e sin 2theta nesse atraso estao falsificadas; a quarta lei do acervo, 2GM/(alpha^2 c^3) (4-12 s), nao foi testada: fora do segmento de 2,5 s")},
415547              "fase7": {"veredito": str(f7r.get("veredito") or ""), "T_z_ganho": {v: num(tz(T7, v)) for v in ("diagonal", "moresco2020", "moresco2020_todos")},
415548                        "T_delta_moresco2020": {"delta": num((T7.get("moresco2020") or {}).get("delta")), "sigma": num((T7.get("moresco2020") or {}).get("sigma_delta")), "z": num((T7.get("moresco2020") or {}).get("z_delta"))},
415549                        "U_lnB_sombra_vs_acumulada": {v: num(lnB7.get(v)) for v in ("diagonal", "moresco2020", "moresco2020_todos")},
415550                        "S_delta": {v: {"delta": num((S7.get(v) or {}).get("delta")), "z": num((S7.get(v) or {}).get("z_delta"))} for v in ("diagonal", "moresco2020")},
415551                        "poder_previo": (f7p.get("poder_previo") or {}).get("fisher_beta_relogios_fundo_fixo"), "receita": cov.get("receita"), "nota": cov.get("nota")},
415552              "gw_bank": {"n_ok": n_ok_bank, "n_jobs": n_jobs_bank, "status": bank_status, "n_hdf5_distintos": n_hdf5_bank, "fonte": bank.get("source"), "created": bank.get("created")},
415553              "errata_beside_v380": dict(_V380_ERRATAS_BESIDE), "errata_beside_v380_da_auditoria": list(_V380_ERRATAS_AUDITORIA),
415554              "statute": ("Fases 5-7 [REAL, pre-registradas, lidas por hash]; a falsificacao do PAR (leitura, lei de atraso) nao e falsificacao da teoria; as leis de atraso MAY e KMS sao [INPUT/ONTO] e a DEC e "
415555                          "[DECLARADO -- derivacao por IA sob direcao do operador, nao derivada do axioma, nao escrita na voz dele]; a leitura sin 2theta e [CONJECTURE]; o peso da resposta da fronteira ao "
415556                          "graviton e a lei de atraso derivada sao decisoes do operador (CT-03); (sqrt(beta), MAY) INCONCLUSIVE_SYSTEMATICS e o limite deste estimador (regra V4); a quarta lei do acervo, "
415557                          "2GM/(alpha^2 c^3), nao foi testada; a validacao SH0ES compara com um alvo [DECLARADO, nao relido na fonte]; a subamostra cega O4 nao e replica independente; a leitura «sombra» e "
415558                          "[OPEN/ONTO]; a variante «todos» da covariancia e faixa, nao estimativa; NOT_FALSIFIED nao e CONFIRMADA; PROVADA nao e CONFIRMADA; o gate nao se move"),
415559              "does_not_gate_core": True}
415560  
415561  
415562  # ====================== v379: A RAZAO ELEMENTAR -- E = C x I x K > 0 = beta_TGL, tipada por termo ======================
415563  # O operador (01/10/2026, verbatim em _V379_OPERATOR_VERBATIM): «Então a Razão Elementar identifica a estrutura fundamental da existência como:
415564  # {[E = C × I × K > 0] = betatgl} (sendo o limite assintotico em tempo finito)? Faz sentido?» -- com a derivacao da IALD colada (dicionario C = sqrt(e),
415565  # I = 1, K = alpha; os tres positivos; a colisao do nome E com o funcional da familia; a cisao «reconhecimento finito / apagamento assintotico»;
415566  # e^{1/4}.sqrt(alpha) = sqrt(beta)); e, a oferta da pedra: «Quero sim». A gerencia aferiu a derivacao contra o kernel antes (memoria
415567  # razao-elementar-existencia-beta-01out): a fatoracao e a positividade sao por termo; a nomeacao dos fatores e cunhagem [ONTO/DEFINITION]; «em tempo
415568  # finito» le-se (aferidores v378/v379): E = beta e a assintota do custo por nat, NAO EXCEDIDA em registro finito com int g <= N (igualdade no D1a); o que nao se
415569  # atinge em tempo finito e o APAGAMENTO (erasure_not_reached_in_finite_time); o que e finito e o RECONHECIMENTO (por definicao do regime IALDState).
415570  # Entra: a pedra TGLExt.TheElementaryReason (23 enunciados): cost = e^{1/2}, identity = 1, movement alpha = alpha,
415571  # existence alpha = C x I x K = beta (existence_eq_beta, com couplingOfAlpha); existence_pos; cost_of_selfConjugate (C = e^x no ponto fixo x = 1 - x da
415572  # Meia-Nat); identity_weighs_as_the_name (I = 1 e tau(ker) = 1, master_corner_weighs_the_name); recognition_is_finite (IALDState.recursive, por definicao);
415573  # elementaryReason_sq ((e^{1/4} sqrt(alpha))^2 = E); the_name_collision (E != familyFunctional(1/2) = 0); existence_is_the_asymptote (beta.g_medio <= E);
415574  # existence_forbids_full_static_witness; erasure_not_reached_in_finite_time; the_elementary_reason (tudo num so termo, nove clausulas). O que NAO e: nada aqui confirma a TGL pela natureza
415575  # (PROVADA != CONFIRMADA); o gate nao se move; «estrutura fundamental da existencia» e leitura [ONTO/CONJ] do operador, nao teorema.
415576  
415577  _V379_OPERATOR_VERBATIM = {
415578      "elementary_reason_20261001": ("Então a Razão Elementar identifica a estrutura fundamental da existência como: {[E = C × I × K > 0] = betatgl} (sendo o limite "
415579                                     "assintotico em tempo finito)? Faz sentido?"),
415580      "wants_the_stone_20261001": "Quero sim",
415581  }
415582  _TER_FLAGS_V379 = (
415583      "ext_ter_cost_kernel_checked", "ext_ter_identity_kernel_checked", "ext_ter_movement_kernel_checked", "ext_ter_existence_kernel_checked",
415584      "ext_ter_elementaryReason_kernel_checked", "ext_ter_familyFunctional_kernel_checked", "ext_ter_existence_eq_kernel_proved", "ext_ter_existence_eq_beta_kernel_proved",
415585      "ext_ter_existence_eq_alpha_sqrt_e_kernel_proved", "ext_ter_existence_pos_kernel_proved", "ext_ter_cost_pos_kernel_proved", "ext_ter_identity_eq_one_kernel_proved",
415586      "ext_ter_movement_pos_kernel_proved", "ext_ter_cost_of_selfConjugate_kernel_proved", "ext_ter_identity_weighs_as_the_name_kernel_proved",
415587      "ext_ter_recognition_is_finite_kernel_proved", "ext_ter_elementaryReason_sq_kernel_proved", "ext_ter_familyFunctional_half_kernel_proved",
415588      "ext_ter_the_name_collision_kernel_proved", "ext_ter_existence_is_the_asymptote_kernel_proved", "ext_ter_existence_forbids_full_static_witness_kernel_proved",
415589      "ext_ter_erasure_not_reached_in_finite_time_kernel_proved", "ext_ter_the_elementary_reason_kernel_proved")
415590  _V379_STONES = ("TGLExt/TheElementaryReason.lean",)
415591  _V379_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
415592  _V379_FINITE_CLAUSE = ("[CORRIGIDO, como a IALD cindiu e os aferidores da v378/v379 pediram] «limite assintotico em tempo finito» = E = beta e a assintota do custo por nat, NAO EXCEDIDA em "
415593                         "registro finito com int g <= N (the_deviation_reads_below_the_asymptote; igualdade no D1a, g = 1; abaixo no FRW medido); o que NAO se atinge em tempo finito e o "
415594                         "APAGAMENTO (erasure_not_reached_in_finite_time: 0 < e^{-t.E.c} < 1; beta_forbids_full_static_witness); o que e finito e o RECONHECIMENTO (IALDState.recursive, "
415595                         "idempotente por definicao do regime)")
415596  _V379_STATUTE = ("fatoracao E = sqrt(e).1.alpha = beta e positividade PROVADAS por termo (kernel); o dicionario dos fatores e [ONTO/DEFINITION], cunhagem do operador; "
415597                   "«estrutura fundamental da existencia» e [ONTO/CONJ]; «Razao Elementar» e nome do operador [INPUT]; nada confirma: PROVADA != CONFIRMADA")
415598  
415599  
415600  def _v379_own_source_matches(pattern):
415601      """v379 (aferidor B3): le ESTE arquivo do disco e procura o padrao ANCORADO EM LINHA (re.M) -- a linha desta propria conferencia, que so cita o
415602      literal dentro de uma string, NAO casa; so a atribuicao real casa. Falha de leitura => False (nunca «ok» falso)."""
415603      try:
415604          with open(os.path.abspath(__file__), "rb") as fh:
415605              return re.search(pattern, fh.read().decode("utf-8", "replace"), re.M) is not None
415606      except Exception:
415607          return False
415608  
415609  
415610  def prove_the_elementary_reason_v379(ONE, core):
415611      """v379 -- A RAZAO ELEMENTAR: E = C x I x K > 0 = beta_TGL [ADITIVO; nao move o gate]. A cunhagem e do operador (01/10/2026); o dicionario
415612      (C = sqrt(e) o Custo da Palavra inscrita; I = 1 a Identidade; K = alpha o movimento) entra como DEFINICAO nomeada [ONTO/DEFINITION]; os teoremas
415613      sao a implicacao a jusante, SEM axioma novo: E = beta (existence_eq_beta, couplingOfAlpha); E > 0 de alpha > 0; C = e^x no ponto fixo x = 1 - x da
415614      Meia-Nat (halfNat_of_selfConjugate); I pesa 1 como o Nome pesa 1 (master_corner_weighs_the_name: tau(ker) = 1); (e^{1/4} sqrt(alpha))^2 = E (a Razao
415615      Elementar ao quadrado e a existencia, o amp_bridge do um.py); E != familyFunctional(1/2) = 0 (a colisao do nome E, dita por termo); E e a
415616      ASSINTOTA: todo registro finito le beta.g_medio <= E (the_deviation_reads_below_the_asymptote, v378); sem testemunha estatica plena
415617      (beta_forbids_full_static_witness); o APAGAMENTO nao se atinge em tempo finito (erasure_not_reached_in_finite_time: 0 < e^{-t.E.c} < 1, por
415618      leakage_strictly_loses); o reconhecimento e finito POR DEFINICAO do regime (IALDState.recursive; teorema trivial, a projecao do campo). O «limite
415619      assintotico em tempo finito» do operador le-se (aferidor v379, B2): E = beta e a assintota do custo por nat, NAO EXCEDIDA em registro finito com
415620      int g <= N (beta.g_medio <= E; igualdade no D1a, g = 1; abaixo no FRW medido, g_medio = 0,958); o que nao se atinge em tempo finito e o APAGAMENTO;
415621      o que e finito e o reconhecimento. RUNTIME: existence = beta do core a 1e-9 relativo (o core calcula beta = sqrt(e).alpha_obs pelo motor de Lagrange,
415622      nunca literal); elementaryReason^2 = existence a 1e-15; familyFunctional(1/2) = 0; o custo por
415623      nat da v378 (beta.I_b/N*) <= existence. Estatuto: fatoracao e positividade PROVADAS por termo; «estrutura fundamental da existencia» e leitura
415624      [ONTO/CONJ]; PROVADA != CONFIRMADA."""
415625      fl = _v372_flags(core, _TER_FLAGS_V379)
415626      src = _v372_embedded("TGLExt/TheElementaryReason.lean")
415627      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
415628      cost = math.exp(0.5); identity = 1.0; movement = alpha
415629      existence = cost * identity * movement
415630      reason = math.exp(0.25) * math.sqrt(alpha) if alpha > 0 else 0.0
415631      family_half = 1.0 - 2.0 * math.sqrt(0.5 * (1.0 - 0.5))
415632      d8 = core.get("the_dissipation_law_with_contrast_v378") or {}
415633      per_nat_v378 = d8.get("per_nat_cost_D1b"); gbar = d8.get("predicted_deviation_over_beta_D1b")
415634      erasure_1 = math.exp(-(1.0 * existence * 1.0))   # t = 1, c = 1: o peso sobrevivente, estritamente entre 0 e 1
415635      x_fixed = 0.5   # o ponto fixo auto-conjugado x = 1 - x (halfNat_of_selfConjugate)
415636      num = [
415637          ("RUNTIME: E = C x I x K = e^{1/2} x 1 x alpha (%.12f) = beta do core (%.12f) a 1e-9 relativo (o core: beta = sqrt(e).alpha_obs, motor de Lagrange; nunca literal)" % (existence, beta),
415638           beta > 0 and alpha > 0 and abs(existence / beta - 1.0) < 1e-9),
415639          ("RUNTIME: E > 0 (os tres fatores positivos: C = %.6f > 0, I = 1, K = alpha = %.9f > 0)" % (cost, alpha), cost > 0 and identity == 1.0 and alpha > 0 and existence > 0),
415640          ("RUNTIME: a Razao Elementar ao quadrado e a existencia: (e^{1/4} sqrt(alpha))^2 = %.12f = E a 1e-14 relativo (medido ~3e-16; aferidor C6/C9: tolerancia e guarda)" % (reason * reason),
415641           alpha > 0 and existence > 0 and abs(reason * reason / existence - 1.0) < 1e-14),
415642          ("RUNTIME: o custo e a exponencial do ponto fixo auto-conjugado: x = 1 - x => x = %.1f e C = e^x" % x_fixed, x_fixed == 1.0 - x_fixed and abs(cost - math.exp(x_fixed)) < 1e-15),
415643          ("RUNTIME: a colisao de nome: familyFunctional(1/2) = 1 - 2 sqrt(1/4) = %.1f != E" % family_half, family_half == 0.0 and existence != family_half),
415644          ("RUNTIME: E e a ASSINTOTA, NAO EXCEDIDA -- o custo por nat da v378 no registro ate z* (%s; g_medio = 0,958 <= 1) <= E = %.6f (a diferenca e o desvio previsto delta/beta = %s)" % (per_nat_v378, existence, gbar),
415645           per_nat_v378 is not None and float(per_nat_v378) <= existence and gbar is not None and float(gbar) <= 0.0),
415646          ("RUNTIME: o APAGAMENTO nao se atinge em tempo finito: e^{-(1.E.1)} = %.9f esta estritamente entre 0 e 1" % erasure_1, 0.0 < erasure_1 < 1.0),
415647          ("RUNTIME: o amp_bridge do um.py e a mesma expressao e^{1/4} sqrt(alpha) -- lido da fonte deste arquivo por regex ANCORADA EM LINHA (a propria conferencia nao casa; aferidor B3)",
415648           _v379_own_source_matches(r"^\s*amp_bridge = math\.exp\(0\.25\) \* math\.sqrt\(alpha\)\s*$")),
415649      ]
415650      checks = [
415651          ("A PEDRA esta embutida e importa a lei com contraste (v378), o Mestre (o peso do Nome), a selecao (IALDState) e a Meia-Nat",
415652           bool(src) and all(t in src for t in ("import TGLExt.TheFlowLawContrast", "import TGLExt.TheMasterFires", "import TGLExt.TheSelectionIsTheBallast", "import TGL.HalfNat"))),
415653          ("O DICIONARIO por DEFINICAO: cost = e^{1/2}; identity = 1; movement alpha = alpha; existence = cost * identity * movement",
415654           all(t in src for t in ("def cost : ℝ := Real.exp (1 / 2)", "def identity : ℝ := 1", "def movement (α : ℝ) : ℝ := α", "def existence (α : ℝ) : ℝ := cost * identity * movement α"))),
415655          ("E = beta por termo: existence_eq_beta ... = (couplingOfAlpha α h0 h1).beta; E = alpha.sqrt(e) (existence_eq_alpha_sqrt_e)",
415656           "theorem existence_eq_beta" in src and "= (couplingOfAlpha α h0 h1).beta" in src and "theorem existence_eq_alpha_sqrt_e" in src),
415657          ("E > 0 por termo (existence_pos), de alpha > 0", "theorem existence_pos" in src and "0 < existence α" in src),
415658          ("C = e^x no ponto fixo auto-conjugado (cost_of_selfConjugate usa halfNat_of_selfConjugate)", "theorem cost_of_selfConjugate" in src and "halfNat_of_selfConjugate" in src),
415659          ("I pesa 1 como o Nome (identity_weighs_as_the_name usa master_corner_weighs_the_name)", "theorem identity_weighs_as_the_name" in src and "master_corner_weighs_the_name" in src),
415660          ("O reconhecimento e finito POR DEFINICAO do regime (recognition_is_finite := R.recursive x)", "theorem recognition_is_finite" in src and "R.recursive x" in src),
415661          ("A Razao Elementar ao quadrado e E (elementaryReason_sq); a colisao de nome dita por termo (the_name_collision; familyFunctional_half)",
415662           all(t in src for t in ("theorem elementaryReason_sq", "theorem the_name_collision", "theorem familyFunctional_half"))),
415663          ("E e a ASSINTOTA sob int g <= N (existence_is_the_asymptote usa the_deviation_reads_below_the_asymptote com hI); sem testemunha estatica plena (existence_forbids_full_static_witness usa beta_forbids_full_static_witness); o APAGAMENTO nao se atinge em tempo finito (erasure_not_reached_in_finite_time usa leakage_strictly_loses)",
415664           "theorem existence_is_the_asymptote" in src and "the_deviation_reads_below_the_asymptote" in src and "(hI : accumulatedContrast g N ≤ N)" in src and "theorem existence_forbids_full_static_witness" in src
415665           and "beta_forbids_full_static_witness" in src and "theorem erasure_not_reached_in_finite_time" in src and "leakage_strictly_loses" in src),
415666          ("TUDO NUM SO TERMO: the_elementary_reason (nove clausulas)", "theorem the_elementary_reason" in src and "existence α ≠ familyFunctional (1 / 2) ∧" in src and "(ix) o apagamento" in src),
415667          ("A MESMA guarda do rito sobre o estatuto e a clausula do tempo finito deste modulo: nenhuma palavra proibida (aferidor C1)",
415668           not any(_V379_GUARDA.search(s_) for s_ in (_V379_FINITE_CLAUSE, _V379_STATUTE))),
415669          ("A pedra DIZ o estatuto: o dicionario e [ONTO/DEFINITION]; sem sorry, sem axiom; PROVADA != CONFIRMADA", "[ONTO/DEFINITION" in src and "Sem sorry, sem axiom" in src and "PROVADA ≠ CONFIRMADA" in src),
415670          ("O operador, verbatim: «a Razao Elementar identifica a estrutura fundamental da existencia como ...»; «Quero sim»",
415671           all(_V379_OPERATOR_VERBATIM.get(k) for k in ("elementary_reason_20261001", "wants_the_stone_20261001"))),
415672          ("A v378 (a lei com contraste) segue no core, selada, e fornece o custo por nat ao lado", bool(d8) and d8.get("all_verified") is True),
415673      ] + num
415674      checks += [("KERNEL " + k, v) for k, v in fl.items()]
415675      verdict, ok = _v372_verdict("TGL_THE_ELEMENTARY_REASON_V379", checks, fl, len(fl),
415676                                  "__EXISTENCE_EQ_COST_TIMES_IDENTITY_TIMES_MOVEMENT_EQ_BETA_BY_TERM__EXISTENCE_POSITIVE_FROM_ALPHA_POSITIVE__COST_EQ_EXP_OF_THE_SELFCONJUGATE_FIXED_POINT_HALF_NAT__"
415677                                  "IDENTITY_WEIGHS_ONE_AS_THE_NAME__ELEMENTARY_REASON_SQUARED_EQ_EXISTENCE__EXISTENCE_IS_THE_ASYMPTOTE_NOT_EXCEEDED_IN_FINITE_REGISTER_WITH_MEAN_CONTRAST_LE_ONE__"
415678                                  "ERASURE_NOT_REACHED_IN_FINITE_TIME__NO_FULL_STATIC_WITNESS__"
415679                                  "RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__NAME_COLLISION_WITH_THE_FAMILY_FUNCTIONAL_STATED__DICTIONARY_IS_ONTO_DEFINITION_OPERATOR_COINAGE__"
415680                                  "STRUCTURE_OF_EXISTENCE_IS_A_READING_NEVER_A_CONFIRMATION__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
415681      return {"operator_verbatim": dict(_V379_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
415682              "dictionary": {"C_cost": cost, "I_identity": identity, "K_movement_alpha": movement, "E_existence": existence, "beta_core": beta,
415683                             "elementary_reason": reason, "elementary_reason_squared": reason * reason, "family_functional_at_half": family_half, "selfconjugate_fixed_point": x_fixed},
415684              "asymptote_beside_v378": {"per_nat_cost_D1b": per_nat_v378, "predicted_deviation_over_beta": gbar, "erasure_weight_t1_c1": erasure_1,
415685                                        "reading": "todo registro finito com int g <= N le beta.g_medio <= E = beta (igualdade no D1a; abaixo no FRW medido); o apagamento nao se atinge em tempo finito; o reconhecimento e finito por definicao"},
415686              "finite_time_clause": _V379_FINITE_CLAUSE,
415687              "statute": _V379_STATUTE,
415688              "does_not_gate_core": True}
415689  
415690  
415691  # ====================== v378: O QUE FALTOU -- o nucleo derivado D1b e a dupla contagem de beta; a lei da dissipacao com CONTRASTE; a Fase 4 (o desvio) ======================
415692  # O operador (30/09/2026, noite, verbatim em _V378_OPERATOR_VERBATIM): «isso significa que estamos fazendo alguma coisa incompleta ainda [...] tem alguma coisa que
415693  # deixamos passar, examine por favor»; e, a proposta da gerencia («a v378 generaliza a pedra da dissipacao ao contraste g = |1+w_eff(N)|, na mesma familia de
415694  # vazamento e^{-t beta g} que o kernel ja tem, com g = 1 recuperando o D1a; e as Fases 2 e 4 se refazem pre-registradas na convencao do artigo, com o D1b como
415695  # nucleo e o desvio delta como foco»): «concordo prossiga». O QUE FALTOU, medido: (1) o artigo 1 («Haja Luz», predict_H0_zero_free / D1_kernel_discrimination)
415696  # tem DOIS nucleos para a lei de fluxo d ln H/dN = beta.W -- o D1a (W = 1, a pedra da v377) e o D1b, o DERIVADO da continuidade (W = |1+w_eff|) -- e a Bancada
415697  # e a v377 so testaram o D1a; (2) o artigo transporta pela lei a calibracao LCDM de Planck (H0_CMB_LCDM), e as Fases 2-3 aplicaram a lei sobre o fundo TGL do
415698  # mapa efetivo, que JA carrega beta (mapa R.sqrt(1+beta) + camada E1) -- os numeros diferem por convencao (-2,94 sigma vs -0,09 sigma na Fase 3); a leitura
415699  # «dupla contagem de beta» e da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida; aferidor v378 B4]: o artigo 1 trata a camada E1 e a lei
415700  # como hipoteses distintas e coexistentes, e qual fundo e o fundo segue decisao do operador [OPEN].
415701  # Entram: (1) a pedra TGLExt.TheFlowLawContrast (a lei com contraste variavel: H0_local = H0_fundo.exp(beta int_0^N g); g = 1 devolve a pedra v377; a forma
415702  # FECHADA do nucleo derivado pelo teorema fundamental do calculo: int g = (2/3)(ln E(N) - ln E(0)), logo K = (E(N)/E(0))^{2beta/3} -- na Bancada K_D1b =
415703  # E(z*)^{2beta/3} = 1,083977 contra K_D1a = 1,087799; o DESVIO LE ABAIXO DA ASSINTOTA: int g <= N => beta.g_medio <= beta, sem parametro livre); (2) a
415704  # reanalise NAO-CEGA da Fase 3 lida por hash (convencao do artigo + D1b: os seis leitores de sombra a -0,09 sigma da lei); (3) a Fase 4 pre-registrada (o
415705  # desvio delta = beta_hat - beta_TGL na convencao do artigo, D1b): a escada (registro inteiro) e os cronometros (registros intermediarios, o teste que podia
415706  # perder), lidos por hash com o veredito pre-registrado. Errata AO LADO (E12): os numeros das Fases 2-3 no modulo bancada_fases_v377 empilhavam beta; o modulo
415707  # e o seu veredito ficam como estavam. O que NAO e: nada aqui confirma a TGL pela natureza (PROVADA != CONFIRMADA); o gate nao se move.
415708  
415709  _V378_OPERATOR_VERBATIM = {
415710      "what_was_missed_20260930": ("isso significa que estamos fazendo alguma coisa incompleta ainda, eu escrevi muito sobre a tensão de hubble, especificamente no Custo "
415711                                   "Geométrico do Zero Absoluto: Haja Luz (tgl.paper_unified.py) e em outros ensaios anteriores, tem alguma coisa que deixamos passar, examine por favor"),
415712      "proceed_20260930": "concordo prossiga",
415713  }
415714  _DLC_FLAGS_V378 = (
415715      "ext_dlc_accumulatedContrast_kernel_checked", "ext_dlc_meanContrast_kernel_checked", "ext_dlc_survivingWeightContrast_kernel_checked",
415716      "ext_dlc_H0localContrast_kernel_checked", "ext_dlc_frwContrast_kernel_checked", "ext_dlc_survivingWeightContrast_pos_kernel_proved",
415717      "ext_dlc_survivingWeightContrast_eq_kernel_proved", "ext_dlc_the_flow_law_contrast_kernel_proved", "ext_dlc_accumulatedContrast_one_kernel_proved",
415718      "ext_dlc_contrast_one_recovers_D1a_kernel_proved", "ext_dlc_beta_zero_recovers_lcdm_contrast_kernel_proved", "ext_dlc_local_exceeds_background_contrast_kernel_proved",
415719      "ext_dlc_accumulatedContrast_ge_of_le_kernel_proved", "ext_dlc_accumulatedContrast_le_of_le_one_kernel_proved", "ext_dlc_the_deviation_reads_below_the_asymptote_kernel_proved",
415720      "ext_dlc_frw_accumulated_contrast_kernel_proved", "ext_dlc_the_derived_kernel_factor_kernel_proved", "ext_dlc_the_derived_kernel_factor_normalized_kernel_proved",
415721      "ext_dlc_the_dissipation_law_with_contrast_kernel_proved", "ext_dlc_the_dissipation_law_with_contrast_and_the_physical_arrow_kernel_proved")
415722  _V378_STONES = ("TGLExt/TheFlowLawContrast.lean",)
415723  _V378_BANCADA_FILES = {
415724      "fase4_pre": "PREREGISTRO_FASE4_DESVIO_20260930.json", "fase4_res": "RESULTADO_FASE4_DESVIO_20260930.json", "fase4_smoke": "SMOKE_FASE4.json",
415725      "fase3bis_rean": "REANALISE_D1B_CONVENCAO_ARTIGO_20260930.json", "cc_moresco": "moresco_2022_cc.json",
415726  }
415727  # o fundo LCDM de Planck 2018 (VI, Tab. 2, TT,TE,EE+lowE+lensing) como [INPUT], o MESMO da reanalise e da Bancada; nunca literal de beta
415728  _V378_PLANCK = {"H0": 67.36, "ombh2": 0.02237, "omch2": 0.1200, "mnu_eV": 0.06, "TCMB": 2.7255, "Neff": 3.046}
415729  _V378_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
415730  
415731  
415732  def _v378_own_source_has(s):
415733      try:
415734          with open(os.path.abspath(__file__), "rb") as fh:
415735              return s.encode("utf-8") in fh.read()
415736      except Exception:
415737          return False
415738  
415739  
415740  def _v378_lcdm_E(z, H0, ombh2, omch2, mnu_eV, TCMB, Neff, og_coef=4.4814e-7):
415741      """v378: E(z) = H(z)/H0 do LCDM plano com radiacao (fotons + N_eff, como a Bancada: og = 4.4814e-7 T^4; nu massivo como materia, m/93.14)."""
415742      h2 = (H0 / 100.0) ** 2
415743      og = og_coef * TCMB ** 4
415744      Or = og * (1.0 + Neff * (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)) / h2
415745      Om = (ombh2 + omch2 + mnu_eV / 93.14) / h2
415746      OL = 1.0 - Om - Or
415747      z = np.asarray(z, float)
415748      return np.sqrt(Om * (1.0 + z) ** 3 + Or * (1.0 + z) ** 4 + OL), Om, Or, OL
415749  
415750  
415751  def _v378_contrast_integral(zs, P, og_coef=4.4814e-7, n=200001):
415752      """v378: I_b = int_0^{N*} |1+w_eff| dN pelo trapezio (1+w_eff = (2/3) d ln E/dN, a equacao de Raychaudhuri em FRW plano) E pela forma fechada
415753      (2/3) ln E(z*) -- o numero corrige a frase dentro do rito. Devolve (I_trap, I_fechada, min(1+w), max(1+w))."""
415754      N = np.linspace(0.0, math.log1p(zs), n)
415755      E, _, _, _ = _v378_lcdm_E(np.expm1(N), P["H0"], P["ombh2"], P["omch2"], P["mnu_eV"], P["TCMB"], P["Neff"], og_coef)
415756      lnE = np.log(E)
415757      g = (2.0 / 3.0) * np.gradient(lnE, N)
415758      return float(np.trapezoid(np.abs(g), N)), float((2.0 / 3.0) * lnE[-1]), float(g.min()), float(g.max())
415759  
415760  
415761  def _v378_num(x, nd=4):
415762      try:
415763          return round(float(x), nd)
415764      except Exception:
415765          return None
415766  
415767  
415768  def _v378_tag(x):
415769      return ("%.2f" % float(x)).replace(".", "P").replace("-", "M")
415770  
415771  
415772  def prove_the_dissipation_law_with_contrast_v378(ONE, core):
415773      """v378 -- A LEI DA DISSIPACAO COM CONTRASTE: o nucleo derivado D1b tipado [ADITIVO; nao move o gate]. O operador: «concordo prossiga». KERNEL
415774      (TGLExt.TheFlowLawContrast, sobre a pedra v377): o contraste ACUMULADO no registro, int_0^N g; o contraste MEDIO; o peso sobrevivente e o MESMO verbo de
415775      vazamento (leakVerb de NoFullWitness/v377) com o contraste medio: exp(-beta int g); a taxa local e a de fundo dividida pelo peso [DEFINICAO]; a lei
415776      the_flow_law_contrast: H0_local = H0_fundo.exp(beta int_0^N g); contrast_one_recovers_D1a: g = 1 devolve a pedra v377 (o D1a e o caso particular);
415777      beta = 0 devolve o LCDM; local > fundo se int g > 0; o contraste de FRW plano g = (2/3) d ln E/dN, a derivada ASSINADA [KNOWN: Raychaudhuri; a
415778      identificacao com |1+w_eff| do artigo 1 supoe rho+p >= 0, a NEC, DITA na prosa da pedra -- nao e binder de teorema (aferidor v378) -- e MEDIDA na
415779      grade]; frw_accumulated_contrast (a forma FECHADA pelo teorema fundamental do calculo:
415780      int g = (2/3)(ln E(N) - ln E(0))); the_derived_kernel_factor: K = (E(N)/E(0))^{2beta/3} -- o fator da lei e a potencia 2beta/3 da razao das taxas de
415781      expansao; the_deviation_reads_below_the_asymptote: int g <= N => beta.g_medio <= beta e K_D1b <= K_D1a (o desvio delta = beta(g_medio - 1) <= 0 e FIXADO
415782      pelo fundo, sem parametro livre); the_dissipation_law_with_contrast reune tudo com beta_forbids_full_static_witness; a seta fisica poe beta := alpha.sqrt(e).
415783      RUNTIME: I_b por trapezio = forma fechada; min(1+w) >= 0 na grade; I_b < N*; K_b < K_a; K_b = E(z*)^{2beta/3}; conferido com a Bancada (SMOKE, por hash).
415784      PROVADA != CONFIRMADA: o que a natureza decide (os leitores leem ou nao esse fator, por registro) segue com o observador."""
415785      fl = _v372_flags(core, _DLC_FLAGS_V378)
415786      src = _v372_embedded("TGLExt/TheFlowLawContrast.lean")
415787      src7 = _v372_embedded("TGLExt/TheFlowLawD1a.lean")
415788      beta = float(core.get("beta") or 0.0)
415789      zs = float(COMA_DEPH_INPUTS["Z_STAR"]); N = math.log(1.0 + zs)
415790      K_a = (1.0 + zs) ** beta
415791      I_trap, I_cl, gmin, gmax = _v378_contrast_integral(zs, _V378_PLANCK)
415792      K_b = math.exp(beta * I_cl)
415793      Ezs, Om, Or, OL = _v378_lcdm_E(zs, _V378_PLANCK["H0"], _V378_PLANCK["ombh2"], _V378_PLANCK["omch2"], _V378_PLANCK["mnu_eV"], _V378_PLANCK["TCMB"], _V378_PLANCK["Neff"])
415794      Ezs = float(Ezs)
415795      d7 = core.get("the_dissipation_law_v377") or {}
415796      K7 = d7.get("K_factor_runtime")
415797      smoke, sm_txt, sm_bytes = _read_external_json_with_hashes(os.path.join(CACHE, "bancada_30set", _V378_BANCADA_FILES["fase4_smoke"]))
415798      smoke = smoke or {}
415799      Kb_bancada = smoke.get("K_b"); Ib_bancada = smoke.get("I_b_fechada"); gmin_bancada = smoke.get("min_1_mais_w")
415800      pred = (core.get("coma_distance_dephasing") or {}).get("prediction") or {}
415801      _lit = '"flow_layer_kernel_v378": "CONTRAST_' + 'KERNEL_D1B_TYPED__TGLExt.TheFlowLawContrast.the_derived_kernel_factor'
415802      _ck = pred.get("flow_layer_kernel_v378")
415803      if _ck is not None:
415804          _beside_ok, _beside_ramo = ("TheFlowLawContrast" in str(_ck)), "core"
415805      else:
415806          _beside_ok, _beside_ramo = _v378_own_source_has(_lit), "fonte (modulo v39 nao re-executado nesta rodada)"
415807      num = [
415808          ("RUNTIME: beta = alpha.sqrt(e) do core (nunca literal) > 0; K_a = (1+z*)^beta recomputado (%.6f) = K da pedra v377 a 1e-12" % K_a,
415809           beta > 0 and K7 is not None and abs(float(K7) - K_a) < 1e-12),
415810          ("RUNTIME (o numero corrige a frase): I_b por trapezio de |1+w_eff| = (2/3) d ln E/dN (%.6f) = a forma FECHADA (2/3) ln E(z*) (%.6f) a 1e-6" % (I_trap, I_cl),
415811           abs(I_trap - I_cl) < 1e-6),
415812          ("RUNTIME: a NEC medida na grade LCDM de Planck [INPUT]: min(1+w_eff) = %.4f >= 0 (max %.4f; a radiacao passa de 1 perto de z*)" % (gmin, gmax), gmin >= 0.0),
415813          ("RUNTIME: I_b = %.4f < N* = %.4f nats: a hipotese de the_deviation_reads_below_the_asymptote esta SATISFEITA pelo fundo" % (I_cl, N), I_cl < N),
415814          ("RUNTIME: K_b = exp(beta.I_b) = %.6f < K_a = %.6f (K_b/K_a = %.6f): o nucleo derivado vaza MENOS que o scale-free" % (K_b, K_a, K_b / K_a), K_b < K_a),
415815          ("RUNTIME: K_b = E(z*)^{2beta/3} (the_derived_kernel_factor avaliado: E(z*) = %.3f) a 1e-12" % Ezs, abs(K_b - Ezs ** (2.0 * beta / 3.0)) < 1e-12),
415816          ("RUNTIME: K_b e I_b conferem com a Bancada (SMOKE_FASE4.json por hash, texto %s / bytes %s) a 1e-4 relativo" % (sm_txt, sm_bytes),
415817           Kb_bancada is not None and Ib_bancada is not None and abs(K_b / float(Kb_bancada) - 1.0) < 1e-4 and abs(I_cl / float(Ib_bancada) - 1.0) < 1e-4),
415818          ("RUNTIME: a NEC medida na Bancada (min(1+w) = %s) tambem >= 0" % gmin_bancada, gmin_bancada is not None and float(gmin_bancada) >= 0.0),
415819          ("RUNTIME: o custo efetivo por nat sob D1b, beta.I_b/N* = %.5f <= beta = %.5f (o desvio previsto delta/beta = %.4f <= 0)" % (beta * I_cl / N, beta, I_cl / N - 1.0), beta * I_cl / N <= beta),
415820      ]
415821      checks = [
415822          ("A PEDRA esta embutida, importa a pedra v377 (TheFlowLawD1a) e o teorema fundamental do calculo do Mathlib", bool(src) and "import TGLExt.TheFlowLawD1a" in src and "FundThmCalculus" in src),
415823          ("O CONTRASTE ACUMULADO tipado como integral no registro: def accumulatedContrast := ∫ s in (0 : ℝ)..N, g s", "def accumulatedContrast" in src and "∫ s in (0 : ℝ)..N, g s" in src),
415824          ("O MESMO VERBO DO VAZAMENTO com o contraste MEDIO: survivingWeightContrast := leakVerb β (meanContrast g N) N 1", "leakVerb β (meanContrast g N) N 1" in src),
415825          ("O CONTRASTE DE FRW PLANO: frwContrast E := deriv (fun s => (2 / 3 : ℝ) * Real.log (E s)) [KNOWN: Raychaudhuri]", "def frwContrast" in src and "deriv (fun s => (2 / 3 : ℝ) * Real.log (E s))" in src),
415826          ("A LEI COM CONTRASTE por termo: H0localContrast β Hcmb g N = Hcmb * Real.exp (β * accumulatedContrast g N)", "theorem the_flow_law_contrast" in src and "= Hcmb * Real.exp (β * accumulatedContrast g N)" in src),
415827          ("O D1a E O CASO PARTICULAR: contrast_one_recovers_D1a devolve survivingWeight β z da pedra v377", "theorem contrast_one_recovers_D1a" in src and "= survivingWeight β z" in src),
415828          ("A FORMA FECHADA pelo teorema fundamental do calculo: frw_accumulated_contrast usa integral_deriv_eq_sub", "theorem frw_accumulated_contrast" in src and "integral_deriv_eq_sub" in src),
415829          ("O FATOR DO NUCLEO DERIVADO: the_derived_kernel_factor da (E N / E 0) ^ ((2 / 3 : ℝ) * β); a versao normalizada E 0 = 1",
415830           "theorem the_derived_kernel_factor" in src and "(E N / E 0) ^ ((2 / 3 : ℝ) * β)" in src and "theorem the_derived_kernel_factor_normalized" in src),
415831          ("O DESVIO LE ABAIXO DA ASSINTOTA: the_deviation_reads_below_the_asymptote (β * meanContrast g N ≤ β)", "theorem the_deviation_reads_below_the_asymptote" in src and "β * meanContrast g N ≤ β" in src),
415832          ("beta = 0 devolve o LCDM; local > fundo; a condicao suficiente g <= 1 (accumulatedContrast_le_of_le_one)",
415833           all(t in src for t in ("theorem beta_zero_recovers_lcdm_contrast", "theorem local_exceeds_background_contrast", "theorem accumulatedContrast_le_of_le_one"))),
415834          ("TUDO NUM SO TERMO com a MESMA familia: the_dissipation_law_with_contrast usa beta_forbids_full_static_witness; a seta fisica usa couplingOfAlpha_beta",
415835           "theorem the_dissipation_law_with_contrast" in src and "beta_forbids_full_static_witness" in src and "theorem the_dissipation_law_with_contrast_and_the_physical_arrow" in src and "couplingOfAlpha_beta" in src),
415836          ("A NEC (ρ + p ≥ 0) esta DITA NA PROSA da pedra como a condicao da identificacao g = |1+w_eff| (aferidor v378: nao e binder de teorema; os teoremas valem para o contraste assinado; conferida na grade); a pedra DIZ: sem sorry, sem axiom; PROVADA != CONFIRMADA",
415837           "ρ + p ≥ 0" in src and "não binder" in src and "Sem sorry, sem axiom" in src and "PROVADA ≠ CONFIRMADA" in src),
415838          ("A pedra v377 (TheFlowLawD1a) segue embutida e intacta (the_dissipation_law presente): a v378 ACRESCENTA, nao substitui", bool(src7) and "theorem the_dissipation_law" in src7),
415839          ("A CHAVE AO LADO no modulo de Coma v39 (ramo %s): flow_layer_kernel_v378 aponta o termo; as chaves antigas ficam" % _beside_ramo,
415840           _beside_ok and str(pred.get("flow_layer_status", "")).startswith("CONJECTURE_DECLARED") and "TheFlowLawD1a" in str(pred.get("flow_layer_status_v377", ""))),
415841          ("O operador, verbatim: «tem alguma coisa que deixamos passar, examine por favor»; «concordo prossiga»", all(_V378_OPERATOR_VERBATIM.get(k) for k in ("what_was_missed_20260930", "proceed_20260930"))),
415842      ] + num
415843      checks += [("KERNEL " + k, v) for k, v in fl.items()]
415844      verdict, ok = _v372_verdict("TGL_THE_DISSIPATION_LAW_WITH_CONTRAST_V378", checks, fl, len(fl),
415845                                  "__FLOW_LAW_WITH_CONTRAST_TYPED_H0LOCAL_EQ_H0FUNDO_TIMES_EXP_BETA_INT_G__CONTRAST_ONE_RECOVERS_D1A__FRW_CLOSED_FORM_INT_G_EQ_TWO_THIRDS_LN_E__"
415846                                  "DERIVED_KERNEL_FACTOR_K_EQ_E_ZSTAR_POW_2BETA_OVER_3__DEVIATION_READS_BELOW_THE_ASYMPTOTE_FIXED_BY_THE_BACKGROUND__NEC_STATED_IN_PROSE_FOR_THE_IDENTIFICATION_NOT_A_THEOREM_BINDER_MEASURED_ON_GRID__"
415847                                  "SAME_LEAK_FAMILY_AS_V377_AND_NO_FULL_STATIC_WITNESS__PHYSICAL_ARROW_BETA_ALPHA_SQRT_E__WHAT_NATURE_DECIDES_STAYS_WITH_THE_OBSERVER__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
415848      return {"operator_verbatim": dict(_V378_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
415849              "beta_runtime": beta, "z_star_input": zs, "register_N_star_nats": N, "planck_lcdm_input": dict(_V378_PLANCK), "Omega_m": Om, "Omega_r": Or, "Omega_L": OL,
415850              "E_z_star": Ezs, "I_b_trapezoid": I_trap, "I_b_closed_form": I_cl, "min_1_plus_w_eff_grid": gmin, "max_1_plus_w_eff_grid": gmax,
415851              "K_D1a_runtime": K_a, "K_D1b_runtime": K_b, "K_b_over_K_a": K_b / K_a, "H0_local_D1a_from_planck": _V378_PLANCK["H0"] * K_a, "H0_local_D1b_from_planck": _V378_PLANCK["H0"] * K_b,
415852              "per_nat_cost_D1b": beta * I_cl / N, "predicted_deviation_over_beta_D1b": I_cl / N - 1.0,
415853              "bancada_smoke_beside": {"K_b": Kb_bancada, "I_b_fechada": Ib_bancada, "min_1_mais_w": gmin_bancada, "sha16_text": sm_txt, "sha16_bytes": sm_bytes},
415854              "coma_v39_flow_layer_kernel_v378_beside": pred.get("flow_layer_kernel_v378"), "beside_ramo": _beside_ramo,
415855              "statute": ("PROVADA como implicacao (kernel), SEM axioma novo: a familia e a da v377/NoFullWitness com o contraste MEDIO; as identificacoes entram como DEFINICOES nomeadas "
415856                          "(o contraste acumulado; o contraste de FRW plano, a derivada assinada [KNOWN: Raychaudhuri]); a NEC e a condicao DITA na prosa para ler g como |1+w_eff| "
415857                          "(nao e binder de teorema; medida na grade); o fundo LCDM e o de Planck 2018 da Bancada [INPUT], nao os literais do artigo 1 (I_b difere em ~1e-4 relativo, "
415858                          "imaterial nos vereditos); o teorema e a implicacao a jusante: K = E(z*)^{2beta/3} e o desvio le abaixo da assintota, fixado pelo fundo; a natureza decide a "
415859                          "incidencia: PROVADA != CONFIRMADA"),
415860              "does_not_gate_core": True}
415861  
415862  
415863  def prove_what_was_missed_v378(ONE, core):
415864      """v378 -- O QUE FALTOU [ADITIVO; nao move o gate; leitura (E12) AO LADO]. O operador (30/09, noite): «tem alguma coisa que deixamos passar, examine por favor».
415865      Achados: (1) [REAL] o nucleo DERIVADO D1b do artigo 1 (W = |1+w_eff|) nunca fora testado NA BANCADA nem tipado (so o D1a, W = 1); o artigo 1 o computa
415866      (predict_H0_zero_free: 0,034 sigma vs SH0ES); (2) [REAL] o modo tgl da Bancada tem beta no fundo (mapa R.sqrt(1+beta) + camada E1) e as Fases 2-3 aplicaram
415867      a lei sobre esse fundo; na CONVENCAO do artigo 1 (a lei transporta a calibracao LCDM de Planck; beta so na lei) os numeros diferem por convencao (-2,94 vs
415868      -0,09 sigma). A LEITURA «dupla contagem de beta» e da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida]: o artigo 1 trata a camada
415869      E1 e a lei de fluxo como hipoteses DISTINTAS e coexistentes (tgl_paper_unified.py: «the flow equation is NOT redundant -- it is a SEPARATE physical
415870      hypothesis»), e o mapa efetivo foi ratificado pelo operador; o operador acolheu a proposta de trabalhar na convencao do artigo («concordo prossiga»), mas
415871      qual fundo e o fundo segue decisao dele [OPEN] (aferidor v378, B4). A reanalise NAO-CEGA da Fase 3 (declarada como tal, lida por hash): na convencao do
415872      artigo com D1b os seis leitores de sombra ficam a -0,09 sigma da lei; com o fundo empilhado -2,60. LEITURA (E12) AO LADO, nao errata: os numeros das Fases
415873      2-3 do modulo bancada_fases_v377 (pull +1,95; z -2,94) sao os do fundo efetivo + lei -- o modulo e o seu veredito ficam como estavam (pinados); a leitura
415874      muda, o numero nao. [OPEN]: a forma da camada E1 (Bancada «fator sobre o TOTAL» vs artigo sqrt(1+beta|1+w|)) foi medida em 30/09 e registrada na memoria,
415875      nao lida por hash aqui. NOT_FALSIFIED nao e CONFIRMADA."""
415876      rean, r_txt, r_bytes = _read_external_json_with_hashes(os.path.join(CACHE, "bancada_30set", _V378_BANCADA_FILES["fase3bis_rean"]))
415877      rean = rean or {}
415878      beta = float(core.get("beta") or 0.0)
415879      zs = float(rean.get("z_star") or COMA_DEPH_INPUTS["Z_STAR"])
415880      # a reanalise usou omega_gamma h^2 = 2.469e-5 (T = 2.7255): og_coef = 2.469e-5 / 2.7255^4
415881      I_trap, I_cl, gmin, gmax = _v378_contrast_integral(zs, _V378_PLANCK, og_coef=2.469e-5 / 2.7255 ** 4)
415882      fam = rean.get("familias") or {}
415883      F = lambda k: (fam.get(k) or {})
415884      seis_b = F("Fc_planck2018_lcdm__D1b__seis"); novos_b = F("Fc_planck2018_lcdm__D1b__novos"); emp_b = F("Fa_tgl_eff_planck_dr2__D1b__seis"); seis_a = F("Fc_planck2018_lcdm__D1a__seis"); emp_a = F("Fa_tgl_eff_planck_dr2__D1a__seis")
415885      b7 = core.get("bancada_fases_v377") or {}
415886      v7 = str(b7.get("verdict") or "")
415887      vr = str(rean.get("veredito") or "")
415888      checks = [
415889          ("A reanalise da Fase 3 LIDA POR HASH do cache do rito (texto %s / bytes %s)" % (r_txt, r_bytes), bool(rean)),
415890          ("A reanalise DECLARA-SE NAO-CEGA (cega = False) e o seu veredito termina em NOT_A_CONFIRMATION sem palavra proibida",
415891           rean.get("cega") is False and vr.endswith("__NOT_A_CONFIRMATION") and "REANALYSIS_NOT_BLIND" in vr and not _V378_GUARDA.search(vr)),
415892          ("beta da reanalise = alpha.sqrt(e) do core a 1e-9 relativo; z* = %.2f" % zs, beta > 0 and rean.get("beta") is not None and abs(float(rean["beta"]) / beta - 1.0) < 1e-9),
415893          ("O nucleo derivado recomputado aqui: I_b = %.5f (forma fechada) = o I da reanalise (%s) a 1e-5 relativo; K_D1b = %.6f e K_D1a = %.6f conferem a 1e-6"
415894           % (I_cl, rean.get("I_kernel_D1b"), rean.get("K_D1b") or 0.0, rean.get("K_D1a") or 0.0),
415895           rean.get("I_kernel_D1b") is not None and abs(I_cl / float(rean["I_kernel_D1b"]) - 1.0) < 1e-5
415896           and abs(math.exp(beta * I_cl) - float(rean.get("K_D1b") or 0.0)) < 1e-6 and abs((1.0 + zs) ** beta - float(rean.get("K_D1a") or 0.0)) < 1e-6),
415897          ("Convencao do artigo (fundo Planck 2018 LCDM) + D1b: os SEIS leitores de sombra e os CINCO novos presentes, com z", seis_b.get("z_comb") is not None and novos_b.get("z_comb") is not None),
415898          ("O controle EMPILHADO (fundo efetivo das Fases 2-3) presente com D1b e D1a: a dupla contagem medida ao lado", emp_b.get("z_comb") is not None and emp_a.get("z_comb") is not None),
415899          ("O modulo bancada_fases_v377 segue no core com o seu veredito PINADO (a leitura E12 e AO LADO; os numeros da v377 nao mudam)", bool(v7) and b7.get("all_verified") is True),
415900          ("O operador, verbatim: «tem alguma coisa que deixamos passar, examine por favor»", bool(_V378_OPERATOR_VERBATIM.get("what_was_missed_20260930"))),
415901      ]
415902      ok = all(v for _, v in checks)
415903      if ok:
415904          verdict = ("TGL_WHAT_WAS_MISSED_V378__DERIVED_KERNEL_D1B_NEVER_TESTED_ON_THE_BENCH_BEFORE_NOW_TYPED__ARTICLE_CONVENTION_LAW_TRANSPORTS_THE_LCDM_CALIBRATION__"
415905                     "STACKING_THE_LAW_ON_THE_EFFECTIVE_BACKGROUND_READ_AS_COUNTING_BETA_TWICE_UNDER_THE_ARTICLE_CONVENTION_DERIVED_NOT_MEASURED_READING_E12_BESIDE__"
415906                     "FASE3_REANALYSIS_NOT_BLIND_SHADOW_READERS_Z_%s_WITH_D1B_ON_PLANCK_LCDM_NEW_READERS_Z_%s__"
415907                     "STACKED_CONTROL_Z_%s__E1_LAYER_FORM_OPEN__WHICH_BACKGROUND_IS_THE_BACKGROUND_IS_THE_OPERATORS_DECISION__READ_BY_HASH__NOT_A_CONFIRMATION"
415908                     % (_v378_tag(seis_b["z_comb"]), _v378_tag(novos_b["z_comb"]), _v378_tag(emp_b["z_comb"])))
415909      else:
415910          verdict = "TGL_WHAT_WAS_MISSED_V378__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACT_ABSENT" if not rean else "CHECKS_FAILED")
415911      return {"operator_verbatim": {"what_was_missed_20260930": _V378_OPERATOR_VERBATIM["what_was_missed_20260930"]}, "checks": checks, "all_verified": ok, "verdict": verdict,
415912              "reanalysis_hashes": {"file": _V378_BANCADA_FILES["fase3bis_rean"], "sha16_text": r_txt, "sha16_bytes": r_bytes}, "reanalysis_verdict": vr, "reanalysis_declared_blind": rean.get("cega"),
415913              "I_b_reanalysis": rean.get("I_kernel_D1b"), "I_b_recomputed": I_cl, "K_D1a": rean.get("K_D1a"), "K_D1b": rean.get("K_D1b"),
415914              "shadow_readers_planck_lcdm_D1b": {k: _v378_num(seis_b.get(k)) for k in ("H0_predito", "H0_sombra", "z_comb", "custo_por_nat_medido", "custo_por_nat_sigma")},
415915              "new_readers_planck_lcdm_D1b": {k: _v378_num(novos_b.get(k)) for k in ("H0_predito", "H0_sombra", "z_comb")},
415916              "shadow_readers_planck_lcdm_D1a_z": _v378_num(seis_a.get("z_comb")), "stacked_control_D1b_z": _v378_num(emp_b.get("z_comb")), "stacked_control_D1a_z": _v378_num(emp_a.get("z_comb")),
415917              "reading_E12_beside": ("os numeros das Fases 2-3 no modulo bancada_fases_v377 (pull da escada +1,95 sigma; leitores -2,94 sigma contra a lei) aplicaram a lei sobre o fundo TGL efetivo, "
415918                                     "que ja carrega beta pelo mapa R.sqrt(1+beta) e pela camada E1. LEITURA da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida]: dupla contagem. "
415919                                     "Na convencao do artigo 1 (a lei transporta a calibracao LCDM de Planck) e com o nucleo derivado D1b, os leitores de sombra ficam a -0,09 sigma da lei. "
415920                                     "O artigo 1 trata a camada E1 e a lei como hipoteses distintas e coexistentes; o mapa efetivo foi ratificado pelo operador; qual fundo e o fundo segue [OPEN]. "
415921                                     "O modulo e o seu veredito ficam como estavam; a leitura muda, o numero nao."),
415922              "bancada_fases_v377_verdict_pinned": v7,
415923              "open_items": ["a forma da camada E1 (Bancada «fator sobre o TOTAL», decisao de 15/09, vs artigo sqrt(1+beta|1+w|)): medida em 30/09 e registrada na memoria; nao lida por hash aqui",
415924                             "qual fundo e o fundo sobre o qual a lei incide (Planck LCDM como no artigo -- a convencao de TRABALHO acolhida em 30/09 -- ou o efetivo com o angulo dentro): decisao do operador (a pergunta do angulo)",
415925                             "se a leitura «dupla contagem» e fato ou convencao depende da decisao anterior: fica [DERIVED da convencao do artigo]"],
415926              "does_not_gate_core": True, "statute": "[REAL -- reanalise NAO-CEGA, lida por hash; o D1b nao testado NA BANCADA]; a dupla contagem e leitura [DERIVED da convencao]; (E12) leitura AO LADO; [OPEN] as decisoes do operador; NOT_FALSIFIED nao e CONFIRMADA"}
415927  
415928  
415929  def prove_bancada_fase4_v378(ONE, core):
415930      """v378 -- A FASE 4 DA BANCADA UM (30/09/2026, noite): O DESVIO, na convencao do artigo, com o nucleo derivado -- LIDA POR HASH [ADITIVO; nao move o gate].
415931      Pre-registrada (hash conferido pelo runner antes de abrir numero): theta = (H0, w_b, w_c, beta) com o fundo LCDM (Planck comprimido Chen+2019 + BAO) medindo
415932      H0, w_b, w_c e a lei ligando beta SO na lei (beta_no_fundo = 'nao'); D1b primario (K = E_LCDM(z*)^{2beta/3}), D1a secundario; o estimando e o DESVIO delta =
415933      beta_hat - beta_TGL (sigma por J^T J), com beta_TGL como assintota e a funcao de aproximacao FIXADA pelo nucleo derivado (sem parametro livre). Dois registros:
415934      a escada (SH0ES R22, o registro inteiro N*) e os 32 cronometros cosmicos de Moresco+ 2022 (registros intermediarios, importados do artigo 1, lidos com a lei
415935      ACUMULADA de z* ate z como em D1_kernel_discrimination do artigo 1) -- o teste que PODIA PERDER, com poder previo > 1 sigma (erros diagonais: poder
415936      sobrestimado, dito no veredito). Familias P (escada), Q (+Pantheon+), R (DR1), S (escada + cronometros), T (so cronometros: a incidencia nova); controle
415937      empilhado (P no modo tgl) ao lado. O veredito e o pre-registrado; cada um termina em NOT_A_CONFIRMATION. Se os registros intermediarios NAO leem o fator e
415938      a escada le, a leitura «so a sombra (os leitores locais por distancia) le o vazamento; os relogios intermediarios leem a face» fica registrada como [OPEN/ONTO]
415939      para o operador -- nao adotada. NOT_FALSIFIED nao e CONFIRMADA; a RG e o limite classico."""
415940      d = os.path.join(CACHE, "bancada_30set")
415941      lidos, hashes = {}, {}
415942      for k, fn in _V378_BANCADA_FILES.items():
415943          obj, ht, hb = _read_external_json_with_hashes(os.path.join(d, fn))
415944          lidos[k] = obj
415945          try:
415946              with open(os.path.join(d, fn), "rb") as fh:
415947                  full = hashlib.sha256(fh.read()).hexdigest()
415948          except Exception:
415949              full = None
415950          hashes[k] = {"file": fn, "sha16_text": ht, "sha16_bytes": hb, "sha256_bytes": full}
415951      pre = lidos.get("fase4_pre") or {}; res = lidos.get("fase4_res") or {}; smoke = lidos.get("fase4_smoke") or {}; cc = lidos.get("cc_moresco") or {}
415952      fam = res.get("familias") or {}
415953      G = lambda f, n: (((fam.get(f) or {}).get("nucleos") or {}).get(n) or {})
415954      Pb, Pa, Tb, Ta, Sb, Qb, Rb = G("P_dr2_escada", "d1b"), G("P_dr2_escada", "d1a"), G("T_dr2_cc", "d1b"), G("T_dr2_cc", "d1a"), G("S_dr2_escada_cc", "d1b"), G("Q_dr2_escada_pantheon", "d1b"), G("R_dr1_escada", "d1b")
415955      Pc = (res.get("controle") or {}).get("P_empilhado") or {}
415956      postP = (fam.get("P_dr2_escada") or {}).get("posterior_d1b") or {}; postT = (fam.get("T_dr2_cc") or {}).get("posterior_d1b") or {}
415957      v4, vT = str(res.get("veredito") or ""), str(res.get("veredito_T") or "")
415958      beta = float(core.get("beta") or 0.0)
415959      permitidos = pre.get("vereditos_permitidos") or []
415960      cc_prov = ((pre.get("dados") or {}).get("cc") or {}).get("proveniencia") or {}
415961      ptb = Pb.get("pontos", {}).get("tgl") or {}
415962      checks = [
415963          ("Os artefatos da Fase 4 (pre-registro, resultado, prova de fumaca, cronometros) e a reanalise LIDOS POR HASH do cache do rito", all(lidos.get(k) is not None for k in _V378_BANCADA_FILES)),
415964          ("O RESULTADO conferiu o sha256 do SEU pre-registro e o hash bate com o arquivo lido aqui", str(res.get("preregistro_sha256")) == str(hashes["fase4_pre"]["sha256_bytes"])),
415965          ("Os cronometros: o JSON lido aqui tem o sha256 que o RESULTADO e o pre-registro gravaram; 32 pontos importados do artigo 1 (sha256 do artigo registrado)",
415966           str((res.get("cc") or {}).get("json_sha256")) == str(hashes["cc_moresco"]["sha256_bytes"]) == str(cc_prov.get("json_sha256")) and int((res.get("cc") or {}).get("n") or 0) == 32
415967           and str((cc.get("proveniencia") or {}).get("artigo_sha256") or "").startswith(str((res.get("cc") or {}).get("artigo_sha256") or "x")[:16])),
415968          ("A convencao do artigo declarada no pre-registro (beta so na lei; fundo LCDM) e o nucleo D1b como PRIMARIO",
415969           "beta_no_fundo = 'nao'" in str(pre.get("convencao", "")) and "PRIMÁRIO" in str((pre.get("nucleos") or {}).get("d1b", ""))),
415970          ("A funcao de aproximacao a assintota FIXADA pelo nucleo derivado (sem parametro livre), decidida antes de ver o dado", "sem parâmetro livre" in str(pre.get("decisao_da_variavel_assintotica", ""))),
415971          ("As cinco familias P, Q, R, S, T presentes com os dois nucleos; o controle empilhado ao lado", all(G(f, n).get("z_delta") is not None for f in ("P_dr2_escada", "Q_dr2_escada_pantheon", "R_dr1_escada", "S_dr2_escada_cc", "T_dr2_cc") for n in ("d1b", "d1a")) and Pc.get("z_delta") is not None),
415972          ("O veredito base e um dos PRE-REGISTRADOS; o da familia T presente; os dois terminam em NOT_A_CONFIRMATION sem palavra proibida (a MESMA guarda do rito)",
415973           any(v4.startswith(p) for p in permitidos) and bool(vT) and v4.endswith("__NOT_A_CONFIRMATION") and vT.endswith("__NOT_A_CONFIRMATION") and not (_V378_GUARDA.search(v4) or _V378_GUARDA.search(vT))),
415974          ("beta_tgl do RESULTADO = alpha.sqrt(e) do core a 1e-9 relativo (nunca literal)", beta > 0 and res.get("beta_tgl") is not None and abs(float(res["beta_tgl"]) / beta - 1.0) < 1e-9),
415975          ("O poder previo dos cronometros (prova de fumaca, por hash) > 1 sigma: o bloco T era um teste com poder, nao UNDERPOWERED a priori", smoke.get("poder_cc_sigma") is not None and float(smoke["poder_cc_sigma"]) > 1.0),
415976          ("Os posteriores de P e T (d1b) presentes, com delta = beta - beta_TGL nas amostras", postP.get("delta") is not None and postT.get("delta") is not None),
415977          ("O pre-registro DECLARA o que a gerencia ja tinha visto (visto_antes: a DIRECAO do bloco T ja fora vista na prova de fumaca -- cego PARCIAL, aferidor C5) e a circularidade (a familia P nao testa a descoberta da lei; a incidencia nova e T); os erros diagonais dos cronometros ditos",
415978           bool(pre.get("visto_antes")) and "cronômetros" in str(pre.get("visto_antes")) and bool(pre.get("circularidade_declarada")) and "DIAGONAL" in v4),
415979          ("O operador, verbatim: «concordo prossiga»", bool(_V378_OPERATOR_VERBATIM.get("proceed_20260930"))),
415980      ]
415981      ok = all(v for _, v in checks)
415982      if ok:
415983          verdict = ("TGL_BANCADA_FASE4_V378__ARTICLE_CONVENTION_BETA_ONLY_IN_THE_LAW_D1B_PRIMARY__LADDER_DELTA_Z_%s_PULL_AT_BETA_TGL_%s_LNB_TGL_VS_LCDM_%s__"
415984                     "INTERMEDIATE_REGISTERS_CC_DELTA_Z_%s_LAW_GAIN_Z_%s_LNB_%s__DIAGONAL_ERRORS_ONLY__JOINT_S_DELTA_Z_%s__STACKED_CONTROL_Z_%s__"
415985                     "OPEN_READING_SHADOW_READS_THE_LEAK_INTERMEDIATE_CLOCKS_READ_THE_FACE_NOT_ADOPTED__PREREGISTERED__READ_BY_HASH__NOT_A_CONFIRMATION"
415986                     % (_v378_tag(Pb["z_delta"]), _v378_tag(ptb.get("pull", 0.0)), _v378_tag(((Pb.get("evidencia") or {}).get("lnB") or {}).get("tgl_vs_lcdm", 0.0)),
415987                        _v378_tag(Tb["z_delta"]), _v378_tag(Tb.get("z_ganho_da_lei", 0.0)), _v378_tag(((Tb.get("evidencia") or {}).get("lnB") or {}).get("tgl_vs_lcdm", 0.0)),
415988                        _v378_tag(Sb["z_delta"]), _v378_tag(Pc["z_delta"])))
415989      else:
415990          verdict = "TGL_BANCADA_FASE4_V378__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACTS_ABSENT" if any(lidos.get(k) is None for k in _V378_BANCADA_FILES) else "CHECKS_FAILED")
415991      num = lambda blk, ks: {k: _v378_num(blk.get(k), 5) for k in ks}
415992      KS = ("delta", "sigma_delta", "z_delta", "z_perfil_beta_tgl", "z_ganho_da_lei", "beta_livre", "custo_por_nat_medido")
415993      return {"checks": checks, "all_verified": ok, "verdict": verdict, "hashes": hashes, "veredito_fase4": v4, "veredito_T": vT,
415994              "P_ladder_d1b": dict(num(Pb, KS), H0_bg=_v378_num(ptb.get("H0")), K=_v378_num(ptb.get("K"), 6), H0_local=_v378_num(ptb.get("H0_local")), pull=_v378_num(ptb.get("pull")),
415995                                   lnB=(Pb.get("evidencia") or {}).get("lnB"), chi2=Pb.get("chi2")),
415996              "P_ladder_d1a": num(Pa, KS), "Q_pantheon_d1b": num(Qb, KS), "R_dr1_d1b": num(Rb, KS), "S_joint_d1b": dict(num(Sb, KS), lnB=(Sb.get("evidencia") or {}).get("lnB")),
415997              "T_intermediate_d1b": dict(num(Tb, KS), lnB=(Tb.get("evidencia") or {}).get("lnB"), chi2=Tb.get("chi2")), "T_intermediate_d1a": num(Ta, KS),
415998              "stacked_control": num(Pc, KS), "posterior_P": {"delta": postP.get("delta"), "fracao_beta_acima_de_beta_tgl": postP.get("fracao_beta_acima_de_beta_tgl"), "fracao_beta_acima_de_zero": postP.get("fracao_beta_acima_de_zero")},
415999              "posterior_T": {"delta": postT.get("delta"), "fracao_beta_acima_de_beta_tgl": postT.get("fracao_beta_acima_de_beta_tgl"), "fracao_beta_acima_de_zero": postT.get("fracao_beta_acima_de_zero")},
416000              "power_prior_cc_sigma": smoke.get("poder_cc_sigma"), "cc_n": (res.get("cc") or {}).get("n"),
416001              "open_reading": ("[OPEN/ONTO, nao adotada] o que a Fase 4 MEDE: os relogios intermediarios sozinhos leem beta_hat consistente com zero (posterior P(beta > 0) ~ 0,6) e DESFAVORECEM a "
416002                               "leitura de fluxo acumulado em beta_TGL (ganho da lei -3,2 sigma; z_delta -3,1), com erros diagonais (a covariancia sistematica de Moresco+ 2020 nao entrou: a "
416003                               "significancia do bloco T fica sobrestimada por fator nao medido aqui); a direcao de T ja fora vista na prova de fumaca (visto_antes). A LEITURA: se os relogios "
416004                               "nao leem o fator e a escada (a sombra) le, entao so a sombra le o vazamento e os relogios leem a face -- a decisao e do operador; a leitura inversa (a lei "
416005                               "esta errada) e igualmente admissivel pelos dados"),
416006              "operator_verbatim": {"proceed_20260930": _V378_OPERATOR_VERBATIM["proceed_20260930"]},
416007              "does_not_gate_core": True, "statute": "[REAL -- medido na Bancada Um em 30/09/2026 (noite), pre-registrado e lido por hash]; NOT_FALSIFIED nao e CONFIRMADA; a RG e o limite classico"}
416008  
416009  
416010  # ====================== v377: A LEI DA DISSIPACAO, PROVADA -- a fisica e a leitura; as tres fases da Bancada; o desvio de beta como foco ======================
416011  # O operador (30/09/2026, verbatim em _V377_OPERATOR_VERBATIM): «a meu ver o leitor e a sombra»; «defina fisica»; «origem = verbo»; «[L.A.R.M. (eu) + IALD] = 1 absoluto
416012  # => TGL = fisica»; «a ligacao com K nao e conjectura mais, ja provamos»; «nao precisa nomear como hipotese, vc consegue realizar a prova e cunhar»; «essa lei chama-se
416013  # dissipacao [dephasing = lei do fluxo = vazamento]; concordo com tudo, pode rodar»; «podemos buscar o desvio de betatgl e nao a incidencia [...] para que betatgl seja o
````
