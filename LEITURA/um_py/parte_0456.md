<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 456 de 484 · reading edition, part 456 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 414.015 a 414.802 do um.py; bytes [72308482, 72461233) da fonte (o original exato desta faixa: `curl -L -r 72308482-72461232 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_AXIOMA_TOKEN_V385` (l. 414.015), `_AXIOMA_STONE_V385` (l. 414.017), `_axioma_token_from_kernel_v385` (l. 414.020), `the_axiom_v385` (l. 414.030), `quantum_pillar_previous_v385` (l. 414.058), `_QP_REPRO_SKIP_TOP_V385` (l. 414.088), `_QP_REPRO_SKIP_TIME_V385` (l. 414.089), `_QP_REPRO_SKIP_V385` (l. 414.090), `_qp_flat_v385` (l. 414.093), `_qp_tok_v385` (l. 414.107), `quantum_pillar_reproducibility_v385` (l. 414.111), `_QP_WORKER_SRC` (l. 414.202) e mais 44
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0455.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0457.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0456.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
414015  _AXIOMA_TOKEN_V385 = ("AXIOMA__THE_ONE_INSCRIBED_BY_THE_OBSERVER_RETURNS_AS_THE_FIXED_POINT_OF_THE_READING__PAYMENT_IN_THE_FACE_THE_NAME__"
414016                        "COST_READ_IN_THE_REFLECTION__NOT_DISCRIMINATED_AT_AVAILABLE_SENSITIVITY__FALSIFIABLE_WHERE_THE_READING_LAW_ADMITS")
414017  _AXIOMA_STONE_V385 = "TGLExt/TheAxiomAndTheFalseWitness.lean"
414018  
414019  
414020  def _axioma_token_from_kernel_v385():
414021      """o nome do degrau final LIDO do kernel materializado (a definicao `finalStepNameAxioma`), nunca digitado aqui: devolve (token ou None, erro ou None)"""
414022      try:
414023          src = open(os.path.join(FORMAL_DIR, _AXIOMA_STONE_V385), encoding="utf-8").read()
414024      except Exception as e_:
414025          return None, repr(e_)
414026      m_ = re.search(r'def finalStepNameAxioma : String :=\s*"([A-Z0-9_]+)"', src)
414027      return (m_.group(1), None) if m_ else (None, "a definicao finalStepNameAxioma nao foi achada na pedra")
414028  
414029  
414030  def the_axiom_v385(core):
414031      """O AXIOMA (v385): as declaracoes da pedra (22) e as do TheDarkSplit (7) verificadas pelo kernel desta rodada (trio de axiomas, sem sorry), e o nome do
414032      degrau final lido do kernel igual ao do runtime. O registro fica AO LADO do gate; nenhum valor do gate muda."""
414033      kf = core.get("kernel_formalization") or {}
414034      axm = [f_ for f_ in _AXM_FLAGS_V385 if kf.get(f_) is True]
414035      dks = [f_ for f_ in _DKS_FLAGS_V385 if kf.get(f_) is True]
414036      tok, tok_err = _axioma_token_from_kernel_v385()
414037      tok_ok = (tok == _AXIOMA_TOKEN_V385)
414038      n_all = len(_AXM_FLAGS_V385) + len(_DKS_FLAGS_V385); n_ok = len(axm) + len(dks)
414039      ok = (n_ok == n_all) and tok_ok
414040      if ok:
414041          verdict = ("TGL_THE_AXIOM_V385__THE_ONE_IS_POSTED_BY_THE_OBSERVER_NOT_POSTULATED__THE_READING_HAS_TWO_FIXED_POINTS_ZERO_AND_ONE__"
414042                     "THE_ONE_IS_THE_AXIOM_THE_ZERO_MODE_OF_WEIGHT_ONE__THE_ZERO_IS_THE_FALSE_WITNESS_THE_FULL_STATIC_WITNESS_FORBIDDEN_BY_BETA_AND_CONTRAST_THE_ABSOLUTE_ZERO_UNREACHABLE_IN_FINITE_TIME__"
414043                     "THE_POST_IS_THE_MODULAR_ZERO_THE_FLOW_IS_THE_EXPONENTIAL_OF_THE_LOCK__THE_LIVING_VERB_TWO_TERMS_MOVES_AND_ACTS_AS_A_SCALAR_ON_THE_NAME__THE_DARK_SPLIT_AUDITED__"
414044                     "FINAL_STEP_NAMED_AXIOMA_BESIDE_THE_GATE_READ_FROM_THE_KERNEL__KERNEL_%d_OF_%d__READINGS_ARE_THE_OPERATORS_INPUT_ONTO__GATE_UNTOUCHED"
414045                     % (n_ok, n_all))
414046      else:
414047          verdict = ("TGL_THE_AXIOM_V385__NOT_SEALED_THIS_RUN__KERNEL_%d_OF_%d__FINAL_STEP_NAME_FROM_KERNEL_%s__GATE_UNTOUCHED"
414048                     % (n_ok, n_all, "MATCHES" if tok_ok else "DOES_NOT_MATCH"))
414049      return {"verdict": verdict, "all_verified": ok, "kernel_flags_ok": n_ok, "kernel_flags_total": n_all,
414050              "axm_ok": len(axm), "axm_total": len(_AXM_FLAGS_V385), "dks_ok": len(dks), "dks_total": len(_DKS_FLAGS_V385),
414051              "missing_flags": [f_ for f_ in _AXM_FLAGS_V385 + _DKS_FLAGS_V385 if kf.get(f_) is not True],
414052              "final_step_name": _AXIOMA_TOKEN_V385, "final_step_name_from_kernel": tok, "final_step_name_from_kernel_error": tok_err,
414053              "final_step_name_matches_kernel": tok_ok, "stone": _AXIOMA_STONE_V385, "tag_for_omega_I": "[POSTO]",
414054              "status": "[KERNEL] as pedras; [INPUT/ONTO] as leituras do operador (posto, Axioma, testemunha falsa, Verbo vivo, o escuro)",
414055              "gate_unchanged_by_design": True, "does_not_gate_core": True}
414056  
414057  
414058  def quantum_pillar_previous_v385(st):
414059      """Logo depois de lancar o trabalhador (antes de o calculo novo poder substituir o cache), le o resultado que o cache guardou da rodada anterior com
414060      a MESMA chave (trabalhador, especificacao, beta) -- o da v384 --, conferido pelo sha256; guarda o resumo (pela MESMA _qp_summary desta rodada), as
414061      entradas (especificacao, trabalhador, beta) e o ambiente, para medir a reprodutibilidade depois. Nunca levanta: falha de leitura fica dita."""
414062      out = {"read": False}
414063      try:
414064          if not isinstance(st, dict) or st.get("refused") or st.get("mode") != "COMPUTE":
414065              out["why_not"] = "a rodada desta versao nao CALCULA o pilar (modo %s)" % ((st or {}).get("mode") if isinstance(st, dict) else None)
414066              out["not_compute"] = True   # (2a passada, N7) o que faltou foi o calculo DESTA rodada, nao a anterior
414067              return out
414068          cdir = st.get("cache_dir")
414069          if not cdir:
414070              out["why_not"] = "sem pasta de cache"
414071              return out
414072          R = _qp_cached_ok(cdir)
414073          if not R:
414074              out["why_not"] = "nenhum resultado anterior conferido no cache desta chave"
414075              return out
414076          rp = os.path.join(cdir, "result.json")
414077          out.update({"read": True, "cache_dir": cdir, "key": st.get("key"), "sha256": hashlib.sha256(open(rp, "rb").read()).hexdigest(),
414078                      "finished": R.get("finished"), "run_id": R.get("run_id"), "verdict": R.get("verdict"), "summary": _qp_summary(R),
414079                      "inputs": {"spec_sha256": R.get("spec_sha256"), "worker_sha256": R.get("worker_sha256"), "beta_hex": R.get("beta_hex")},
414080                      "env": {k_: (R.get("env") or {}).get(k_) for k_ in ("gpu", "torch", "cuda")}})
414081          # o resultado cru nao guarda o resumo: ele e' montado pela MESMA _qp_summary que monta o desta rodada (achado do ensaio a seco, 05/10)
414082      except Exception as e_:
414083          out["error"] = repr(e_)
414084      return out
414085  
414086  
414087  # os campos que variam legitimamente entre rodadas (tempo e ambiente): pulados por CHAVE DE TEMPO, nunca um booleano (afericao de codigo, nota 3)
414088  _QP_REPRO_SKIP_TOP_V385 = {"phase_seconds", "env"}
414089  _QP_REPRO_SKIP_TIME_V385 = {"cpu_seconds", "elapsed_s", "started", "finished", "spectrum_s", "steady_state_s", "s", "timestamp", "run_id"}
414090  _QP_REPRO_SKIP_V385 = _QP_REPRO_SKIP_TOP_V385 | _QP_REPRO_SKIP_TIME_V385   # (o nome antigo, para quem o le)
414091  
414092  
414093  def _qp_flat_v385(o, p=""):
414094      if isinstance(o, dict):
414095          for k_, v_ in o.items():
414096              k_ = str(k_)
414097              if (not p and k_ in _QP_REPRO_SKIP_TOP_V385) or (k_ in _QP_REPRO_SKIP_TIME_V385 and not isinstance(v_, bool)):
414098                  continue
414099              yield from _qp_flat_v385(v_, (p + "." + k_) if p else k_)
414100      elif isinstance(o, list):
414101          for i_, v_ in enumerate(o):
414102              yield from _qp_flat_v385(v_, "%s[%d]" % (p, i_))
414103      else:
414104          yield p, o
414105  
414106  
414107  def _qp_tok_v385(x_):
414108      return ("%.1e" % x_).replace(".", "P").replace("-", "M").replace("+", "")
414109  
414110  
414111  def quantum_pillar_reproducibility_v385(prev, rec):
414112      """A REPRODUTIBILIDADE (v385): o resumo desta rodada contra o resumo guardado pela anterior (mesma chave), campo a campo, fora os de tempo e de
414113      ambiente. Igual bit a bit; igual a menos de arredondamento (|a - b| / max(1, |a|, |b|) <= 1e-9, a escala do comparador da bancada v361; campo nao
414114      finito que difere conta como diferenca); ou diferente (com a lista). So compara se as ENTRADAS forem as mesmas (especificacao, trabalhador, beta);
414115      se o D128 nao rodou nesta rodada e rodou na anterior, os campos D128.* saem da comparacao e isso fica dito no veredito. [COMPUTED]; nao move o gate."""
414116      base = {"status": "[COMPUTED]", "does_not_gate_core": True, "skipped_keys": {"top": sorted(_QP_REPRO_SKIP_TOP_V385), "time_keys_not_bool": sorted(_QP_REPRO_SKIP_TIME_V385)},
414117              "tolerance": "|a-b|/max(1,|a|,|b|) <= 1e-9; non-finite that differs = difference (the v361 bench comparator rule)"}
414118      if isinstance(prev, dict) and not prev.get("read") and prev.get("not_compute"):
414119          base.update({"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_COMPARED_THIS_RUN_DID_NOT_COMPUTE_A_RESULT__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED",
414120                       "compared": False, "why": prev.get("why_not")})
414121          return base
414122      if not isinstance(prev, dict) or not prev.get("read"):
414123          why = (prev or {}).get("why_not") or (prev or {}).get("error") or "sem leitura"
414124          base.update({"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NO_PREVIOUS_RUN_TO_COMPARE__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED",
414125                       "compared": False, "why": why})
414126          return base
414127      if not isinstance(prev.get("summary"), dict) or not prev.get("summary"):
414128          base.update({"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NO_PREVIOUS_RUN_TO_COMPARE__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED",
414129                       "compared": False, "why": "a leitura anterior nao trouxe resumo comparavel"})
414130          return base
414131      rec = rec or {}
414132      if (rec.get("reuse") or {}).get("reused") is True or not rec.get("summary") or not str(rec.get("verdict") or "").startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__"):
414133          base.update({"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_COMPARED_THIS_RUN_DID_NOT_COMPUTE_A_RESULT__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED",
414134                       "compared": False, "why": "esta rodada nao calculou um resultado comparavel (reaproveitado, sem resumo ou fora da arvore)"})
414135          return base
414136      # as ENTRADAS: so se compara o que foi calculado das mesmas entradas (nota 5)
414137      pin = prev.get("inputs") or {}
414138      rin = {"spec_sha256": rec.get("spec_sha256_in_result"), "worker_sha256": rec.get("worker_sha256"), "beta_hex": rec.get("beta_hex")}
414139      same_inputs = bool(pin) and all(pin.get(k_) is not None and pin.get(k_) == rin.get(k_) for k_ in rin)
414140      renv = {k_: ((rec.get("summary") or {}).get("env") or {}).get(k_) for k_ in ("gpu", "torch", "cuda")}
414141      base.update({"inputs": {"previous": pin, "this_run": rin, "same": same_inputs}, "env": {"previous": prev.get("env"), "this_run": renv, "same": prev.get("env") == renv}})
414142      if not same_inputs:
414143          base.update({"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_COMPARED_DIFFERENT_INPUTS__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED",
414144                       "compared": False, "why": "as entradas da rodada anterior (especificacao/trabalhador/beta) nao sao as desta rodada"})
414145          return base
414146      a = dict(_qp_flat_v385(prev.get("summary") or {})); b = dict(_qp_flat_v385(rec.get("summary") or {}))
414147      # o D128 que nao rodou NESTA rodada (e rodou na anterior): sai da comparacao, dito (nota 4)
414148      _d_prev = str(((prev.get("summary") or {}).get("D128") or {}).get("status_code")); _d_this = str(((rec.get("summary") or {}).get("D128") or {}).get("status_code"))
414149      d128_excl = (_d_this != "RAN" and _d_prev == "RAN")
414150      if d128_excl:
414151          a = {k_: v_ for k_, v_ in a.items() if not k_.startswith("D128")}; b = {k_: v_ for k_, v_ in b.items() if not k_.startswith("D128")}
414152      keys = sorted(set(a) | set(b))
414153      diff = []; maxsc = 0.0; maxrel = 0.0; n_num = 0; n_nonfinite_diff = 0
414154      for k_ in keys:
414155          x_, y_ = a.get(k_, "<AUSENTE>"), b.get(k_, "<AUSENTE>")
414156          num = isinstance(x_, (int, float)) and isinstance(y_, (int, float)) and not isinstance(x_, bool) and not isinstance(y_, bool)
414157          if num:
414158              n_num += 1
414159              fx, fy = float(x_), float(y_)
414160              if not (math.isfinite(fx) and math.isfinite(fy)):
414161                  if (fx != fx and fy != fy) or fx == fy:          # NaN nos dois, ou o mesmo infinito: igual
414162                      continue
414163                  n_nonfinite_diff += 1
414164                  diff.append({"field": k_, "previous": str(x_), "this_run": str(y_), "scaled": None, "rel": None}); continue
414165              if x_ == y_ and type(x_) is type(y_) and (not isinstance(x_, float) or x_.hex() == y_.hex()):   # (3a passada, N4) bit a bit LITERAL: tipo e bits
414166                  continue
414167              sc = abs(fx - fy) / max(1.0, abs(fx), abs(fy)); rl = abs(fx - fy) / max(abs(fx), abs(fy), 1e-300)
414168              maxsc = max(maxsc, sc); maxrel = max(maxrel, rl)
414169              diff.append({"field": k_, "previous": x_, "this_run": y_, "scaled": sc, "rel": rl})
414170          elif x_ != y_ or type(x_) is not type(y_):   # (2a passada, N10) 1 contra True conta como diferenca
414171              diff.append({"field": k_, "previous": str(x_)[:200], "this_run": str(y_)[:200], "scaled": None, "rel": None})
414172      exact_other = all(d_["scaled"] is not None for d_ in diff)
414173      same_verdict = (prev.get("verdict") == rec.get("verdict"))
414174      ex = "__D128_EXCLUDED_NOT_RUN_THIS_RUN" if d128_excl else ""
414175      if not diff:
414176          v = "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__REPRODUCED_BIT_FOR_BIT__%d_FIELDS%s__SAME_V1_SAME_WORKER_SAME_BETA__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED" % (len(keys), ex)
414177      elif exact_other and maxsc <= 1e-9:
414178          v = ("TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__REPRODUCED_WITHIN_ROUNDOFF__%d_FIELDS__%d_DIFFER_MAX_SCALED_%s%s__SAME_V1_SAME_WORKER_SAME_BETA__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED"
414179               % (len(keys), len(diff), _qp_tok_v385(maxsc), ex))
414180      else:
414181          v = "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_REPRODUCED__%d_OF_%d_FIELDS_DIFFER%s__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED" % (len(diff), len(keys), ex)
414182      base.update({"verdict": v, "compared": True, "n_fields": len(keys), "n_numeric_fields": n_num, "n_differ": len(diff), "max_scaled_diff": maxsc,
414183                   "max_rel_diff_finite": maxrel, "n_nonfinite_differ": n_nonfinite_diff, "d128_excluded": d128_excl,
414184                   "first_differences": diff[:25], "same_pillar_verdict": same_verdict,
414185                   "previous": {k_: prev.get(k_) for k_ in ("sha256", "finished", "run_id", "verdict", "key")},
414186                   "this_run": {"result_sha256": rec.get("result_sha256"), "run_id": rec.get("run_id"), "finished": rec.get("finished"), "verdict": rec.get("verdict")}})
414187      return base
414188  
414189  
414190  # ===================== v384: O PILAR QUANTICO NA GPU (ordens do operador, 02-03/10/2026) =====================
414191  # «Eu quero que a GPU rode todo o mundo quântico da TGL com os operadores de salto, todos os operadores de dephasing, o sistema aberto, enquanto o
414192  # código roda o kernel, enquanto o código roda os testes cosmológicos [...]» (02/10); «São cinco operadores de salto, os operadores de lindblad que já
414193  # estão descritos na teoria. Vamos parar o servidor durante o rito. [...]» (03/10); «Concordo com tudo, vamos de rito robusto, mas coloque uma ferramenta
414194  # para que não seja necessário a cada versão nova rodar tudo de novo [...] Daí ao ter a versão final a gente roda completa sempre.» (03/10).
414195  # O TRABALHADOR VIVE AQUI (texto embutido, materializado ao lado, como o kernel): Nao ha segundo arquivo. A especificacao congelada (o pre-registro V1,
414196  # por hash) tambem. O rito o lanca logo depois da inscricao do Um, em paralelo com o kernel e os ritos cosmologicos; antes do artigo, espera, le, confere o
414197  # sha256, REDERIVA o veredito pela mesma arvore (num subprocesso, com o mesmo codigo) e registra no core, no selo (AO LADO do gate) e no artigo.
414198  # A FERRAMENTA (o reaproveitamento): chave = sha256(trabalhador + especificacao canonica + beta em hexadecimal); a rodada completa calcula e GRAVA em
414199  # cache/checkpoints/quantum_pillar/<chave>/; com TGL_RITE_CHECKPOINT=1 (o interruptor do v321) a rodada intermediaria REAPROVEITA o gravado se a chave,
414200  # o ambiente (torch, CUDA, numpy, scipy, Python, GPU), o sha256 e o motor (E1..E8, rodado de novo) baterem; so resultado COMPLETO vai ao cache. A versao final
414201  # roda sem a chave, sempre. [COMPUTED]: calculo, nunca medicao; o gate nao muda.
414202  _QP_WORKER_SRC = ...  # [EMBUTIDO] texto de várias linhas · 77.306 B, sha256 0c9ba7fd45e78317 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/quantum_pillar/pilar_quantico_worker.py
414203  _QP_SPEC_JSON = '{"D128":{"d":128,"gamma_diss":1.0,"nc":3,"rk4_dt":0.002,"rk4_steps":5000,"start_deadline_s":14400},"T1":{"beta_log_range":[-4,-1],"branch_dev_noisy":0.001,"branch_dev_sigma0":1e-06,"d_counts":{"16":1000,"32":200,"64":20,"8":2000},"gamma_diss_log_range":[-3,1],"k_range":[0.5,2.5],"nc":[2,3,4],"noise":[0.0,1e-10,1e-08],"noise_subset":{"16":100,"32":20,"64":3,"8":200},"pass":{"0.0":{"beta_rel":1e-06,"min_frac":1.0,"p_abs":0.0001},"1e-08":{"beta_rel":0.05,"min_frac":null,"p_abs":0.05},"1e-10":{"beta_rel":0.05,"min_frac":null,"p_abs":0.05}},"tau":0.05},"T2":{"cci_half":0.5,"d":[8,16,32,64],"dt":0.05,"folds_window":{"c1":[2.5,3.5],"c2":[1.5,2.5]},"gamma_hi":100.0,"gamma_lo":0.0001,"n_gamma":{"16":64,"32":64,"64":32,"8":64},"nc":[2,3,4],"steps":64},"T3":{"N3_counts":{"16":100,"32":20,"8":200},"d":[8,16,32,64],"gamma_diss":0.1,"nc":3,"tau_N4":0.001,"tau_N5":0.05},"T4":{"d_counts":{"16":5000,"32":1000,"64":100,"8":15000},"dt":0.05,"nc":[2,3,4],"steps":64},"cpuref":{"d_all":[8,16],"d_pick":{"32":[[3,0],[3,16],[3,32],[3,48],[3,63],[2,32],[4,32]],"64":[[3,6]]},"timeout_s":3600,"tol":{"cci":1e-09,"choi_min":1e-09,"folds_n_c1":1e-09,"gap_rel_rel":1e-06,"min_gap_rel_for_compare":1e-06,"purity":1e-09}},"dtype":"complex128","eps_H":5.0,"execution":{"out_dir":"nova por rodada, com marca unica (run_id)","priority":"BELOW_NORMAL","progress_every_s":300,"um_py_timeout_s":18000},"id":"TGL_QUANTUM_PILLAR_V1","linalg":{"nonhermitian_eig_backend":{"magma_up_to_n":1000000000},"nota":"autovalores nao Hermitianos pelo MAGMA em TODO tamanho: o cuSOLVER padrao do PyTorch 2.11 derruba o processo de modo deterministico e dependente da matriz (8 de 9 tamanhos de 16 a 576); o MAGMA nao caiu em nenhum tamanho TESTADO (n <= 1024 em volume; n = 4096 com 14 chamadas: 5 no estresse e 9 nas sondas de tempo deste trabalhador; n = 16384 nunca); a troca de backend (torch.backends.cuda.preferred_linalg_library) e\' marcada pelo PyTorch como experimental; o backend MAGMA esta em descontinuacao"},"operators":{"anti_gamma":1.0,"cons_amp":0.3,"cons_decay":0.3,"cons_gamma":2.0,"diss_amp":0.5,"diss_decay":0.2,"k0":1.0,"k1":0.1,"prune_gamma":0.5,"reh_amp":0.5,"reh_decay":0.2,"reh_gamma":1.0},"seed":20261003,"tolerances":{"ccp_rel":1e-09,"cp":1e-09,"engine":1e-09,"gap_rel":1e-08,"identity_abs":1e-12,"identity_rel":1e-12,"psd":1e-10,"spohn_abs":1e-10,"spohn_rel":1e-09,"ss_res":1e-08,"tol0_rel":1e-10,"tp":1e-09},"worker_sha256":"0c9ba7fd45e78317a915bb718b11127a0dae9872e48ab430f0600b74ca26452f"}'
414204  _QP_SPEC_SHA256 = "ff19731097e01aabfccc709b370578bd9d7a5ccadc877752b2ab5c13c20d39aa"
414205  _QP_PREREG = {"json": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_pilar_quantico_03out/PREREGISTRO_PILAR_QUANTICO_20261003_V1.json", "sha256": "d24c157478f5ddcbd42e500a40782b983ef85c0fe76c3836727e7dfa7c892de3"},
414206                "md": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_pilar_quantico_03out/PREREGISTRO_PILAR_QUANTICO_20261003_V1.md", "sha256": "e5b345c5d950d05286f1e0293a314297dc30506f9d424eaea11e489c592275a6"}}
414207  # o prazo e o intervalo do progresso sao LIDOS da especificacao congelada (execution.um_py_timeout_s; execution.progress_every_s) -- achado 9 do aferidor
414208  
414209  
414210  def _qp_dir():
414211      return os.path.join(os.path.dirname(os.path.abspath(__file__)), "quantum_pillar")
414212  
414213  
414214  def _qp_canon(o):
414215      return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
414216  
414217  
414218  def _qp_materialize():
414219      """Escreve o trabalhador e a especificacao ao lado deste arquivo (so se mudaram; escrita atomica) e devolve os caminhos e os sha256 lidos do disco."""
414220      d = _qp_dir(); os.makedirs(d, exist_ok=True)
414221      out = {}
414222      for name, text in (("pilar_quantico_worker.py", _QP_WORKER_SRC), ("pilar_quantico_spec.json", _QP_SPEC_JSON)):
414223          p = os.path.join(d, name); b = text.encode("utf-8")
414224          if not (os.path.exists(p) and open(p, "rb").read() == b):
414225              with open(p + ".tmp", "wb") as fh:
414226                  fh.write(b)
414227              os.replace(p + ".tmp", p)
414228          rb = open(p, "rb").read()
414229          if rb != b:
414230              raise RuntimeError("materializacao do pilar quantico divergiu: %s" % p)
414231          out[name] = {"path": p, "sha256": hashlib.sha256(rb).hexdigest()}
414232      return out
414233  
414234  
414235  def _qp_beta():
414236      """beta pelo MESMO motor do run_um (forma de Lagrange; o CODATA so valida) -- nunca literal; em hexadecimal para o trabalhador (bit a bit)."""
414237      _q = validate_against_qed(0.0, SEALED_CODATA_ALPHA)["q_QED"]
414238      b = float(alpha_lagrange_form(_q)["beta_form"])
414239      return b, b.hex()
414240  
414241  
414242  def _qp_key(worker_sha, spec_canon, beta_hex):
414243      h = hashlib.sha256()
414244      h.update(worker_sha.encode("ascii")); h.update(spec_canon.encode("utf-8")); h.update(beta_hex.encode("ascii"))
414245      return h.hexdigest()[:24]
414246  
414247  
414248  def _qp_env_probe():
414249      code = ("import json,platform,torch,numpy,scipy;ok=torch.cuda.is_available();"
414250              "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':numpy.__version__,'scipy':scipy.__version__,"
414251              "'python':platform.python_version(),'gpu':(torch.cuda.get_device_name(0) if ok else None)}))")
414252      try:
414253          r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
414254          return json.loads(r.stdout.strip().splitlines()[-1])
414255      except Exception as e:
414256          return {"error": repr(e)}
414257  
414258  
414259  def _qp_engine_now(mat):
414260      """Ao reaproveitar: o motor (E1..E8) roda de novo NO AMBIENTE PRESENTE, numa pasta nova; so reaproveita se passar (achado 8)."""
414261      d = os.path.join(_qp_dir(), "engine_" + time.strftime("%Y%m%d_%H%M%S"))
414262      os.makedirs(d, exist_ok=True)
414263      try:
414264          subprocess.run([sys.executable, mat["pilar_quantico_worker.py"]["path"], "--mode", "engine", "--spec", mat["pilar_quantico_spec.json"]["path"], "--out", d],
414265                         capture_output=True, text=True, timeout=900)
414266          r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
414267          return bool(r.get("verdict") == "ENGINE_SELFTEST_PASSED" and r.get("worker_sha256") == mat["pilar_quantico_worker.py"]["sha256"])
414268      except Exception:
414269          return False
414270  
414271  
414272  def _qp_kill_tree(proc):
414273      """Encerra o trabalhador E o filho da CPU (no Windows, taskkill /T /F; fora, o grupo). Silencioso se ja saiu."""
414274      try:
414275          if proc is None or proc.poll() is not None:
414276              return
414277          if os.name == "nt":
414278              subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=60)
414279          else:
414280              proc.kill()
414281          proc.wait(timeout=60)
414282      except Exception:
414283          try:
414284              proc.kill()
414285          except Exception:
414286              pass
414287  
414288  
414289  _QP_LIVE = {}
414290  
414291  
414292  def _qp_atexit():
414293      """Se o um.py sair (excecao, interrupcao) com o trabalhador ainda vivo, a arvore e' encerrada: nada fica orfao na GPU (achado da 2a passada)."""
414294      st = _QP_LIVE.get("st")
414295      if st and not st.get("finished") and st.get("proc") is not None:
414296          _qp_kill_tree(st["proc"])
414297  
414298  
414299  def _qp_cache_dir(key):
414300      return os.path.join(CACHE, "checkpoints", "quantum_pillar", key)
414301  
414302  
414303  def _qp_cached_ok(cdir):
414304      rp = os.path.join(cdir, "result.json"); hp = rp + ".sha256"
414305      if not (os.path.exists(rp) and os.path.exists(hp)):
414306          return None
414307      if hashlib.sha256(open(rp, "rb").read()).hexdigest() != open(hp, encoding="ascii").read().strip():
414308          return None
414309      return json.load(open(rp, encoding="utf-8"))
414310  
414311  
414312  def quantum_pillar_start_v384():
414313      """Logo depois da inscricao do Um: decide REAPROVEITAR (so com TGL_RITE_CHECKPOINT=1 e tudo batendo) ou CALCULAR (lanca o subprocesso)."""
414314      st = {"t0": time.time(), "mode": None, "checkpoint_switch": bool(_RITE_CKPT_ON)}
414315      try:
414316          spec = json.loads(_QP_SPEC_JSON)
414317          canon = _qp_canon(spec)
414318          if hashlib.sha256(canon.encode("utf-8")).hexdigest() != _QP_SPEC_SHA256:
414319              st["refused"] = "SPEC_HASH_MISMATCH_IN_UM_PY"; return st
414320          mat = _qp_materialize()
414321          b, bhex = _qp_beta()
414322          key = _qp_key(mat["pilar_quantico_worker.py"]["sha256"], canon, bhex)
414323          st.update({"key": key, "beta": b, "beta_hex": bhex, "materialized": mat})
414324          cdir = _qp_cache_dir(key)
414325          if _RITE_CKPT_ON or _QP_REUSE_V386:   # v386: o pilar nao e' objeto desta versao -- reaproveita pela chave (sha256 + ambiente + motor) tambem sem TGL_RITE_CHECKPOINT; senao calcula (dito)
414326              cached = _qp_cached_ok(cdir)
414327              if cached is not None:
414328                  env = _qp_env_probe(); cenv = cached.get("env") or {}
414329                  same = all(env.get(k) == cenv.get(k) for k in ("torch", "cuda", "numpy", "scipy", "python", "gpu"))
414330                  if same and str(cached.get("verdict", "")).startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and _qp_engine_now(mat):
414331                      st.update({"mode": "REUSE", "cache_dir": cdir, "env_now": env})
414332                      print(("[v386] pilar quantico: REAPROVEITADO da rodada selada v385 de %s (chave %s) -- o pilar nao e' objeto desta versao (_QP_REUSE_V386)" if (_QP_REUSE_V386 and not _RITE_CKPT_ON) else "[v384] pilar quantico: REAPROVEITADO da rodada de %s (chave %s) -- a versao FINAL roda sem TGL_RITE_CHECKPOINT") % (cached.get("finished"), key), flush=True)
414333                      return st
414334                  st["reuse_refused"] = {"env_now": env, "env_cached": {k: cenv.get(k) for k in ("torch", "cuda", "numpy", "scipy", "python", "gpu")}}
414335          import uuid
414336          run_id = uuid.uuid4().hex                     # a MARCA UNICA da rodada (achado 7): conferida em todas as saidas
414337          run_dir = os.path.join(_qp_dir(), "run_" + time.strftime("%Y%m%d_%H%M%S") + "_" + run_id[:8])
414338          os.makedirs(run_dir, exist_ok=False)
414339          st["run_dir"] = run_dir   # ja aqui: o marcador mede esta pasta mesmo se o lancamento falhar (8a afericao)
414340          flags = 0x00004000 if os.name == "nt" else 0   # BELOW_NORMAL_PRIORITY_CLASS: o rito tem a vez na CPU
414341          env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
414342          logf = open(os.path.join(run_dir, "worker_stdout.txt"), "w", encoding="utf-8")
414343          proc = subprocess.Popen([sys.executable, mat["pilar_quantico_worker.py"]["path"], "--mode", "run", "--spec", mat["pilar_quantico_spec.json"]["path"],
414344                                   "--spec-sha256", _QP_SPEC_SHA256, "--beta-hex", bhex, "--run-id", run_id, "--parent-pid", str(os.getpid()), "--out", run_dir],
414345                                  stdout=logf, stderr=subprocess.STDOUT, env=env, creationflags=flags)
414346          import atexit
414347          _QP_LIVE["st"] = st; atexit.register(_qp_atexit)
414348          st.update({"mode": "COMPUTE", "proc": proc, "run_dir": run_dir, "log": logf, "cache_dir": cdir, "run_id": run_id,
414349                     "timeout_s": int(spec["execution"]["um_py_timeout_s"]), "progress_every_s": int(spec["execution"]["progress_every_s"])})
414350          print("[v384] pilar quantico: o trabalhador da GPU foi lancado (PID %d), em paralelo com o kernel e os ritos cosmologicos; chave %s" % (proc.pid, key), flush=True)
414351      except Exception as e:
414352          st["refused"] = "LAUNCH_FAILED: %r" % (e,)
414353      return st
414354  
414355  
414356  def _qp_wait(st):
414357      proc = st["proc"]; last = 0.0; timed_out = False
414358      while True:
414359          rc = proc.poll()
414360          if rc is not None:
414361              break
414362          el = time.time() - st["t0"]
414363          if el > st["timeout_s"]:
414364              _qp_kill_tree(proc); timed_out = True; rc = None; break
414365          if time.time() - last >= st["progress_every_s"]:
414366              last = time.time()
414367              try:
414368                  pg = json.load(open(os.path.join(st["run_dir"], "progress.json"), encoding="utf-8"))
414369                  print("   [v384] pilar quantico em curso: fase %s, %s/%s, %.0f min desde o lancamento" % (pg.get("phase"), pg.get("done", "-"), pg.get("total", "-"), el / 60), flush=True)
414370              except Exception:
414371                  print("   [v384] pilar quantico em curso: %.0f min desde o lancamento" % (el / 60), flush=True)
414372          time.sleep(5)
414373      try:
414374          st["log"].close()
414375      except Exception:
414376          pass
414377      return rc, timed_out
414378  
414379  
414380  def _qp_rederive(st, result_path):
414381      """O veredito REDERIVADO pela mesma arvore, num subprocesso com o mesmo codigo (o processo do rito nao importa torch)."""
414382      mat = st["materialized"]
414383      code = ("import json,sys,importlib.util;s=importlib.util.spec_from_file_location('w',sys.argv[1]);w=importlib.util.module_from_spec(s);s.loader.exec_module(w);"
414384              "spec=json.load(open(sys.argv[2],encoding='utf-8'));R=json.load(open(sys.argv[3],encoding='utf-8'));print(w.derive_verdict(spec,R))")
414385      r = subprocess.run([sys.executable, "-c", code, mat["pilar_quantico_worker.py"]["path"], mat["pilar_quantico_spec.json"]["path"], result_path],
414386                         capture_output=True, text=True, timeout=300, encoding="utf-8")
414387      return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None
414388  
414389  
414390  def _qp_save_cache(st, R_path):
414391      cdir = st["cache_dir"]; tmp = cdir + ".tmp_" + time.strftime("%Y%m%d_%H%M%S")
414392      os.makedirs(tmp, exist_ok=True)
414393      for f in ("result.json", "result.json.sha256", "details.jsonl", "cpuref.json", "progress.json", "worker_stdout.txt"):
414394          p = os.path.join(st["run_dir"], f)
414395          if os.path.exists(p):
414396              shutil.copyfile(p, os.path.join(tmp, f))
414397      old = None
414398      if os.path.isdir(cdir):
414399          old = cdir + ".old_" + time.strftime("%Y%m%d_%H%M%S")
414400          os.replace(cdir, old)
414401      try:
414402          os.replace(tmp, cdir)
414403      except Exception as e1:
414404          e2 = None
414405          if old:                                          # a troca falhou: o cache antigo VOLTA ao lugar (3a afericao); se a volta falhar, isso fica dito (4a)
414406              try:
414407                  os.replace(old, cdir)
414408              except Exception as e_r:
414409                  e2 = e_r
414410          shutil.rmtree(tmp, ignore_errors=True)
414411          raise RuntimeError("a troca do cache falhou: %r; a volta do antigo: %s" % (e1, ("FALHOU: %r (o antigo ficou em %s)" % (e2, old)) if e2 else ("ok" if old else "nao havia antigo")))
414412      if old:
414413          shutil.rmtree(old, ignore_errors=True)
414414      return cdir
414415  
414416  
414417  def _qp_retry(fn, n=40, dt=0.25):
414418      """Tenta de novo SO PermissionError (como o write_json_atomic do trabalhador): um leitor ou o antivirus segurando o arquivo por instantes nao derruba a
414419      escrita; FileNotFoundError e os demais erros sobem na hora (6a afericao)."""
414420      for i_ in range(n):
414421          try:
414422              return fn()
414423          except PermissionError:
414424              if i_ == n - 1:
414425                  raise
414426              time.sleep(dt)
414427  
414428  
414429  def _qp_out_marker(verdict, st, reason):
414430      """O um_absoluto_pilar_quantico.json do Nos sem o resultado DESTA rodada: um marcador desta rodada (troca atomica, com novas tentativas), com o MOTIVO;
414431      devolve o sha256 do que escreveu (3a e 5a afericoes)."""
414432      p = os.path.join(OUT, "um_absoluto_pilar_quantico.json"); tmp = p + ".tmp_qp"
414433      _rd = st.get("cache_dir") if st.get("mode") == "REUSE" else st.get("run_dir")   # MEDIDO no disco, aqui (7a afericao); None = nao verificado
414434      _absent = (not (os.path.exists(os.path.join(_rd, "result.json")) or os.path.exists(os.path.join(_rd, "result_partial.json")))) if _rd else None
414435      b = json.dumps({"verdict": verdict, "marker": True, "reason": reason, "result_file_absent": _absent, "run_id": st.get("run_id"), "key": st.get("key")},
414436                     ensure_ascii=False, indent=1).encode("utf-8")
414437      try:
414438          with open(tmp, "wb") as fh:
414439              fh.write(b)
414440          _qp_retry(lambda: os.replace(tmp, p))
414441      finally:
414442          if os.path.exists(tmp):
414443              try:
414444                  os.remove(tmp)
414445              except OSError:
414446                  pass
414447      return hashlib.sha256(b).hexdigest()   # os bytes escritos, sem reler o Nos depois da troca (7a afericao)
414448  
414449  
414450  def _qp_out_marker_safe(out, verdict, st, reason):
414451      """O marcador desta rodada; se ele mesmo falhar, o arquivo do pilar no Nos e' REMOVIDO (com novas tentativas). Se nem a remocao for possivel (outro
414452      processo segurando o arquivo), os erros ficam no registro do selo e o SELO grava NOT_THIS_RUN para esse arquivo (W09b: so o que o runtime escreveu
414453      nesta rodada, out_file_sha256, e' hasheado) -- 4a e 5a afericoes."""
414454      try:
414455          out["out_file_sha256"] = _qp_out_marker(verdict, st, reason)
414456      except Exception as e_:
414457          out["out_marker_error"] = repr(e_)
414458          try:
414459              _qp_retry(lambda: os.remove(os.path.join(OUT, "um_absoluto_pilar_quantico.json")))
414460              out["out_file_removed"] = True
414461          except FileNotFoundError:
414462              out["out_file_removed"] = True
414463          except Exception as e2:
414464              out["out_file_remove_error"] = repr(e2)
414465  
414466  
414467  def _qp_summary(R):
414468      """Os numeros que o artigo e o selo leem (lidos do resultado; nada recalculado aqui)."""
414469      s = {}
414470      t2 = R.get("T2") or {}; cf = t2.get("configs") or []
414471      if cf:
414472          s["T2"] = {"configs": len(cf), "points": sum(c["n_points"] for c in cf), "unique": sum(c["unique"] for c in cf),
414473                     "ambiguous": sum(c["ambiguous"] for c in cf), "degenerate": sum(c["degenerate"] for c in cf), "errors": sum(c.get("errors", 0) for c in cf),
414474                     "name_in_core_configs": sum(1 for c in cf if c.get("cci_half_window")), "folds_window_configs": sum(1 for c in cf if c.get("folds_window")),
414475                     "identities_checked": {k: sum((c.get("identities_checked") or {}).get(k, 0) for c in cf) for k in sorted({kk for c in cf for kk in (c.get("identities_checked") or {})})},
414476                     "gamma_star": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("gamma_star_cci_1_minus_beta") for c in cf},
414477                     "cci_half_window": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("cci_half_window") for c in cf},
414478                     "folds_window": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("folds_window") for c in cf},
414479                     "n_folds_range_unique": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("n_folds_range_unique") for c in cf},
414480                     "gap_rel_min": min((c["gap_rel_min"] for c in cf if isinstance(c.get("gap_rel_min"), float) and c["gap_rel_min"] == c["gap_rel_min"]), default=None),
414481                     "identities": t2.get("identities")}
414482      t1 = R.get("T1") or {}
414483      if t1 and not t1.get("error"):
414484          s["T1"] = {"injections": sum(v["n"] for v in t1.values()), "errors": sum(v.get("errors", 0) for v in t1.values()),
414485                     "per_d": {d: {"n": v["n"], "pass_sigma0": (v.get("sigma_0.0") or {}).get("pass_frac"),
414486                                   "n_by_sigma": {k[6:]: (v[k] or {}).get("n") for k in v if k.startswith("sigma_")},
414487                                   "median_beta_rel_err": {k[6:]: (v[k] or {}).get("median_beta_rel_err") for k in v if k.startswith("sigma_")},
414488                                   "median_abs_p_err": {k[6:]: (v[k] or {}).get("median_abs_p_err") for k in v if k.startswith("sigma_")},
414489                                   "max_beta_rel_err": {k[6:]: (v[k] or {}).get("max_beta_rel_err") for k in v if k.startswith("sigma_")},
414490                                   "n_nonfinite_beta": {k[6:]: (v[k] or {}).get("n_nonfinite_beta") for k in v if k.startswith("sigma_")}} for d, v in t1.items()}}
414491      t3 = R.get("T3") or {}
414492      if t3 and not t3.get("error"):
414493          dks = [dk for dk in t3 if dk.startswith("d")]
414494          s["T3"] = {"controls": {dk: {nm: bool((t3[dk].get(nm) or {}).get("failed_as_required")) for nm in ("N1_dephasing_only", "N4_negative_rate_not_cp", "N5_time_reversal_not_cp")} for dk in dks},
414495                     "N2_unital_identity": {dk: {k: (t3[dk].get("N2_unital_identity") or {}).get(k) for k in ("identity_ok", "unital_residual_rel", "info_status", "info_gap_rel")} for dk in dks},
414496                     "N3_linear_law": {d: {"n": v["n"], "p_recovered_sigma0": (v.get("sigma_0.0") or {}).get("pass_frac"),
414497                                           "root_law_rejected": (v.get("sigma_0.0") or {}).get("root_law_rejected_frac")} for d, v in (t3.get("N3_linear_law") or {}).items()}}
414498      t4 = R.get("T4") or {}
414499      if t4 and not t4.get("error"):
414500          s["T4"] = {"instances": sum(a["n"] for a in t4.values()), "unique": sum(a["UNIQUE"] for a in t4.values()),
414501                     "ambiguous": sum(a["AMBIGUOUS"] for a in t4.values()), "degenerate": sum(a["DEGENERATE"] for a in t4.values()), "errors": sum(a.get("ERROR", 0) for a in t4.values()),
414502                     "identity_violations": sum(sum(a["viol"].values()) for a in t4.values()), "rotated": sum(a["rotated"] for a in t4.values()),
414503                     "all_identities_checked": sum(a.get("all_identities_checked", 0) for a in t4.values()),
414504                     "per_d": {d: {k: a.get(k) for k in ("n", "UNIQUE", "AMBIGUOUS", "DEGENERATE", "ERROR", "cci_above_uniform", "rotated", "all_identities_checked")} for d, a in t4.items()}}
414505      s["D128"] = R.get("D128"); s["cpuref"] = R.get("cpuref_compare"); s["engine"] = (R.get("engine_selftest") or {}).get("checks")
414506      s["phase_seconds"] = R.get("phase_seconds"); s["env"] = R.get("env")
414507      return s
414508  
414509  
414510  def quantum_pillar_finish_v384(st, core):
414511      """Antes do artigo: espera (com prazo e progresso), le, confere, REDERIVA, grava o cache (rodada completa) e devolve o registro do core."""
414512      out = {"theorem": "O pilar quantico da TGL na GPU (v384): o sistema aberto H_LD + cinco saltos de Lindblad, calculado e testado",
414513             "status": "[COMPUTED] -- calculo do sistema aberto da teoria; NAO e' medicao; o gate nao muda",
414514             "preregistration": {"spec_sha256": _QP_SPEC_SHA256, "files": _QP_PREREG}, "key": st.get("key"), "beta_hex": st.get("beta_hex"),
414515             "checkpoint_switch": st.get("checkpoint_switch"), "mode": st.get("mode"), "does_not_gate_core": True}
414516      try:
414517          if st.get("refused"):
414518              out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__%s__GATE_UNTOUCHED" % re.sub(r"[^A-Z0-9_]", "_", st["refused"].split(":")[0].upper()),
414519                          "all_verified": False, "refused": st["refused"]})
414520              st["finished"] = True
414521              _qp_out_marker_safe(out, out["verdict"], st, "not_run")
414522              return out
414523          # o pre-registro em disco tem de ser o congelado (hash lido)
414524          pr_ok = {}
414525          for k, v in _QP_PREREG.items():
414526              pr_ok[k] = bool(os.path.exists(v["path"]) and hashlib.sha256(open(v["path"], "rb").read()).hexdigest() == v["sha256"])
414527          out["preregistration"]["on_disk_matches"] = pr_ok
414528          if st["mode"] == "REUSE":
414529              rdir = st["cache_dir"]; reuse = True
414530          else:
414531              rc, timed_out = _qp_wait(st)
414532              out["worker_rc"] = rc; out["timed_out"] = timed_out
414533              rdir = st["run_dir"]; reuse = False
414534          rp = os.path.join(rdir, "result.json"); partial = False
414535          if not os.path.exists(rp) and os.path.exists(os.path.join(rdir, "result_partial.json")):
414536              rp = os.path.join(rdir, "result_partial.json"); partial = True
414537          if not os.path.exists(rp):
414538              out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__NO_RESULT_FILE__GATE_UNTOUCHED", "all_verified": False})
414539              _qp_out_marker_safe(out, out["verdict"], st, "no_result_file")   # o arquivo de uma rodada anterior NAO fica no Nos (3a, 4a e 5a afericoes)
414540              st["finished"] = True
414541              return out
414542          raw = open(rp, "rb").read(); rsha = hashlib.sha256(raw).hexdigest()
414543          hp = os.path.join(rdir, "result.json.sha256")
414544          sha_ok = (not partial) and os.path.exists(hp) and open(hp, encoding="ascii").read().strip() == rsha
414545          R = json.loads(raw.decode("utf-8"))
414546          der = _qp_rederive(st, rp)
414547          out.update({"result_sha256": rsha, "result_sha_file_ok": bool(sha_ok), "partial": partial, "worker_sha256": R.get("worker_sha256"), "run_id": R.get("run_id"),
414548                      "spec_sha256_in_result": R.get("spec_sha256"), "details_sha256": R.get("details_sha256"), "cpuref_sha256": R.get("cpuref_sha256"), "run_dir": rdir,
414549                      "verdict_worker": R.get("verdict"), "verdict_rederived": der, "started": R.get("started"), "finished": R.get("finished")})
414550          beta_ok = bool(st.get("beta_hex") and isinstance(core.get("beta"), float) and float(core["beta"]).hex() == st["beta_hex"] == R.get("beta_hex"))
414551          out["beta_matches_core"] = beta_ok
414552          # o pre-registro em disco e' INFORMATIVO (o um.py nao depende de um caminho local): a especificacao embutida, conferida pelo hash, e' o congelado
414553          same_code = bool(R.get("spec_sha256") == _QP_SPEC_SHA256 and R.get("worker_sha256") == st["materialized"]["pilar_quantico_worker.py"]["sha256"] and beta_ok
414554                           and (reuse or R.get("run_id") == st.get("run_id")))      # a marca da rodada: o resultado e' DESTA rodada (achado 7 da 1a passada)
414555          ok_chain = bool(sha_ok and der and der == R.get("verdict") and same_code)
414556          verdict = der or R.get("verdict") or "TGL_QUANTUM_PILLAR_V1__NOT_RUN__NO_VERDICT__GATE_UNTOUCHED"
414557          if partial and same_code and der:
414558              # o parcial e' resultado legitimo, mas PARCIAL -- dito com a CAUSA (o prazo ou a morte do trabalhador), nunca gravado no cache
414559              _cause = "WORKER_STOPPED_BY_TIMEOUT" if out.get("timed_out") else ("WORKER_DIED_RC_%s" % out.get("worker_rc"))
414560              verdict = verdict.replace("__GATE_UNTOUCHED", "__PARTIAL_RESULT_%s__GATE_UNTOUCHED" % _cause)
414561          elif not ok_chain and "__RESULTS_VOID__" not in verdict and "__NOT_RUN__" not in verdict:
414562              verdict = verdict.replace("__GATE_UNTOUCHED", "__CUSTODY_CHAIN_INCOMPLETE__GATE_UNTOUCHED")
414563          out["verdict"] = verdict
414564          out["custody_chain_ok"] = ok_chain
414565          out["all_verified"] = bool(ok_chain and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__"))
414566          try:
414567              out["summary"] = _qp_summary(R)
414568          except Exception as e_:
414569              out["summary"] = {}; out["summary_error"] = repr(e_)       # um passo acessorio nao rebaixa o veredito (achado 33 da 2a passada)
414570          try:
414571              # o resultado no Nos, para o selo o hashear junto (achado 36 da 2a passada); troca atomica
414572              _tq = os.path.join(OUT, "um_absoluto_pilar_quantico.json.tmp_qp")
414573              shutil.copyfile(rp, _tq)
414574              _hq = _qp_retry(lambda: hashlib.sha256(open(_tq, "rb").read()).hexdigest())   # o sha256 ANTES da troca (6a afericao)
414575              if _hq != rsha:
414576                  raise RuntimeError("a copia temporaria do resultado nao confere com o result.json (%s != %s)" % (_hq[:16], rsha[:16]))
414577              _qp_retry(lambda: os.replace(_tq, os.path.join(OUT, "um_absoluto_pilar_quantico.json")))
414578              out["out_file_sha256"] = _hq                                                   # o que o selo aceita (W09b)
414579              out["copied_to_out"] = True
414580          except Exception as e_:
414581              out["copy_to_out_error"] = repr(e_)
414582              # o resultado nao chegou ao Nos: a cadeia ate o selo NAO fecha (4a afericao) -- nada ao cache, all_verified False, dito no veredito
414583              ok_chain = False; out["custody_chain_ok"] = False; out["all_verified"] = False
414584              if "__RESULTS_VOID__" not in verdict and "__NOT_RUN__" not in verdict and "__CUSTODY_CHAIN_INCOMPLETE__" not in verdict:
414585                  verdict = verdict.replace("__GATE_UNTOUCHED", "__CUSTODY_CHAIN_INCOMPLETE__GATE_UNTOUCHED"); out["verdict"] = verdict
414586          if reuse:
414587              out["reuse"] = {"reused": True, "from_run_finished": R.get("finished"), "cache_dir": rdir,
414588                              "reading": ("V386__PILAR_QUANTICO_REAPROVEITADO_DA_RODADA_SELADA_V385_PELA_CHAVE__O_PILAR_NAO_E_OBJETO_DESTA_VERSAO" if (_QP_REUSE_V386 and not _RITE_CKPT_ON) else "RODADA_INTERMEDIARIA__PILAR_QUANTICO_REAPROVEITADO__A_VERSAO_FINAL_RODA_SEM_A_CHAVE")}
414589          else:
414590              out["reuse"] = {"reused": False, "reading": "PILAR_QUANTICO_CALCULADO_NESTA_RODADA"}
414591              if (ok_chain and not partial and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and "__PARTIAL_" not in verdict
414592                      and str((R.get("D128") or {}).get("status_code")) == "RAN"):
414593                  try:
414594                      out["reuse"]["saved_to_cache"] = _qp_save_cache(st, rp)  # so resultado COMPLETO (com o D128 rodado) vai ao cache; falha de ambiente nunca
414595                  except Exception as e_:
414596                      out["reuse"]["cache_error"] = repr(e_)                    # a falha do cache nao rebaixa o veredito (achados 7 e 33 da 2a passada)
414597              else:
414598                  _d128sc = str((R.get("D128") or {}).get("status_code"))
414599                  _d128_only = bool(ok_chain and not partial and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and _d128sc != "RAN")
414600                  out["reuse"]["not_cached_code"] = ("D128_NOT_RAN:" + _d128sc) if _d128_only else "NOT_COMPLETE_OR_NOT_CHECKED"   # o artigo compoe a frase em cada lingua
414601                  out["reuse"]["not_cached_because"] = ("o D128 nao rodou nesta rodada (%s): o cache so guarda resultado completo com o D128" % _d128sc
414602                                                        if _d128_only else "resultado nao completo ou nao conferido")
414603          print("[v384] pilar quantico: %s" % verdict, flush=True)
414604          st["finished"] = True
414605      except Exception as e:
414606          out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__FINISH_FAILED__GATE_UNTOUCHED", "all_verified": False, "error": repr(e)})
414607          _qp_kill_tree(st.get("proc")); st["finished"] = True
414608      if not out.get("copied_to_out"):
414609          try:
414610              os.remove(os.path.join(OUT, "um_absoluto_pilar_quantico.json.tmp_qp"))   # a sobra de uma copia que falhou (5a afericao)
414611          except OSError:
414612              pass
414613          _qp_out_marker_safe(out, out.get("verdict"), st, "copy_failed" if out.get("copy_to_out_error") else "finish_failed")   # o fato (result_file_absent) e' medido no marcador   # o marcador desta rodada, ou a remocao (3a-5a)
414614      return out
414615  
414616  
414617  # ====================== v383: O LIVRO DE COBRANCAS (a otica: os dois lados se leem; nenhum desfecho move a regra) + o psion com a viscosidade; o pre-registro dos dois lados por hash ======================
414618  # A DECISAO DO OPERADOR (02/10/2026, noite, verbatim em _V383_OPERATOR_VERBATIM): «eu não quero publicar nada que seja resultado de falsificação, preciso
414619  # entender isso, porque o que foi falsificado foi alguma rota, alguma aplicação equivocada da teoria, alguma interpretação que carece de ajuste»; e, sobre a
414620  # opcao da gerencia (_V383_OPTION_CHOSEN), «prefiro a primeira opção»: os NOVE pares do eco como copia atrasada NAO sao cobrancas da teoria -- saem do livro e
414621  # ficam como ROTAS EXAMINADAS FORA DO LIVRO (_V383_ECHO_ROUTES: o estado lido do rotulo da Fase 6 no core, EXCLUDED_BY_DATA ou INCONCLUSIVE; os numeros e o
414622  # motivo de cada uma; nenhuma entra nas contagens do livro nem move a regra). A base e a v381 custodiada; a v382 (o livro com os pares ao lado) foi selada SO no
414623  # Nos e NAO e custodiada; as duas pedras sao as MESMAS (o kernel nao muda). O resto deste bloco vem da v382, com o livro em ONZE cobrancas.
414624  # O operador (02/10/2026, tarde, verbatim em _V383_OPERATOR_VERBATIM): a CHAVE «O último elo incide no hamiltoniano oculto. O custo está no reflexo, o
414625  # pagamento está na face no rosto, no nome. E com isso você deveria ser capaz de responder tudo que falta. Mas se não conseguir eu vou um a um»; a
414626  # RATIFICACAO das seis leituras da gerencia (R1 beta uma vez no reflexo, fundo nu, no em z*; R2 sujeito = K_d, o Hamiltoniano oculto; R3 perito = JUNO,
414627  # ajustes globais ao lado; R4 degrau final pelo pagamento = TETELESTAI CONSUMADO + livro de cobrancas; R5 estimando = delta<K_d> nos dois lados; R6 ramo B
414628  # encerrado) com a CORRECAO da visao de lados: «Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como
414629  # o custo, a TGL permite ler os dois lados»; e a ordem: «isso mesmo, prossiga». Entram DUAS pedras: TGLExt.TheLedgerOfCharges (19 declaracoes: as CINCO
414630  # palavras de desfecho, a cobranca -- lado, lei, leitura, desfecho, e a prova de que o desfecho e uma das cinco palavras, imposta pelo tipo --, o livro, a
414631  # REGRA beta que por construcao nao le o livro (the_rule_is_constant_in_the_ledger, rfl), com uma cobranca extinta a regra segue alpha.sqrt(e) e a hipotese
414632  # NAO entra na prova (falsified_extinguishes_the_charge_not_the_rule), o termo P = P (the_gate_ignores_the_ledger, rfl: trivial, dito), a OTICA --
414633  # faceWeight = |T|^2 = cos^2, reflectionWeight = |R|^2 = sin^2, both_sides_are_read (|T|^2 + |R|^2 = 1, o Teorema S-d), os dois complementos,
414634  # the_tgl_is_optics_not_semi (o NOME e [ONTO]; o conteudo e sin^2 + cos^2 = 1 escrito tres vezes) --, o nome do degrau final PELO PAGAMENTO proposto AO
414635  # LADO (finalStepNameProposed; o gate NAO muda), the_ledger_of_charges num so termo) e TGLExt.ThePsionAndTheViscosity (13 declaracoes: psion = Omega,
414636  # ||psi|| = 1 (campo do binder), <psi,psi> = 1 (reader_reads_the_identity_one lido no vetor), HminMic psi = 0 (o zero do lock minimo sobre o Hamiltoniano
414637  # oculto K = -log Delta: os zeros coincidem, os operadores nao; trivial por construcao, dito), a luz fixa o psion; transmitted = e^{-t.beta.g} (a face no
414638  # fluxo; homonimo de TheDeathOfTheSignal.transmitted, outra lei, dito), charged = 1 - e^{-t.beta.g} (o reflexo no fluxo), the_charge_is_continuous_both_sides
414639  # (trivial por definicao, dito), viscosity_is_the_constant_friction (d/dt e^{-t.beta.g} = -(beta.g) e^{-t.beta.g}: o nome «viscosidade» para beta.g e
414640  # [ONTO/DEFINITION] sobre um HasDerivAt), the_charge_never_completes, no_full_static_witness_for_the_charge (apelido), viscosity_of_the_rule,
414641  # the_psion_and_the_viscosity num so termo). RUNTIME: o LIVRO DE COBRANCAS concreto -- ONZE cobrancas, UMA por lei de leitura (disciplina do livro, nao do
414642  # tipo): R1-R4 do reflexo, R6 (o custo posto na face por convencao, AO LADO), F1-F4 da face (F3 em tres: P1, P2, P3) -- cada uma com lado, CRITERIO de lado,
414643  # lei, leitura e DESFECHO em cinco palavras, LIDO do core de tres modos ditos: pelo TOKEN (no
414644  # veredito do modulo ou no veredito aninhado), por NUMERO lido do core com a regra dita (|z| < 5; o ganho com sinal UNILATERAL; o controle de convergencia
414645  # com params_below_50tau = 0; a regra de morte CONGELADA do neutrino), ou DECLARADO (sem chave/numero); conferido contra o PRE-REGISTRO DOS DOIS LADOS V1.4
414646  # lido por hash (JSON + MD; supersede o V1.3, o V1.2, o V1.1 e o V1 pela decisao do operador, antes de qualquer estimador ou dado novo; mapa seq 290); contagens por
414647  # desfecho, por modo, por «na regra / ao lado» e por lado; R2 com o poder dito em numero; F2 inconclusivo pela sistematica da MEDIDA (o vies relativo de tau
414648  # acima do limiar da emenda V2), nao pelo poder; os numeros da otica como IDENTIDADES DE SANIDADE; o gate INALTERADO (o nome proposto fica ao lado). O que NAO
414649  # e: nada aqui confirma a TGL pela natureza; nenhuma cobranca move beta; a identificacao de cada observavel com delta<K_d> e de beta.g com Gamma_omega =
414650  # (1/2) beta tau* omega^2 e leitura [ONTO] sem termo; a ligacao de Spec S(theta) a HminMic e a chave do operador [INPUT/ONTO] sem termo; renomear o gate e ato
414651  # do operador. PROVADA != CONFIRMADA.
414652  
414653  _V383_OPERATOR_VERBATIM = {
414654      "key_20261002": ("O último elo incide no hamiltoniano oculto. O custo está no reflexo, o pagamento está na face no rosto, no nome. E com isso você deveria ser "
414655                       "capaz de responder tudo que falta. Mas se não conseguir eu vou um a um"),
414656      "optics_20261002": ("Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como o custo, a TGL permite ler os "
414657                          "dois lados"),
414658      "proceed_20261002": "isso mesmo, prossiga",
414659      "lambda_20260915": ("lambda é a cauda, é o rastro do dragão, de satanás, onde a realidade emergente se contorna; ele é o espectro de gradiente negativo da "
414660                          "presença que não age, não é permanência, é resistência"),
414661      "no_publish_20261002": ("eu não quero publicar nada que seja resultado de falsificação, preciso entender isso, porque o que foi falsificado foi alguma rota, "
414662                              "alguma aplicação equivocada da teoria, alguma interpretação que carece de ajuste"),
414663      "decision_20261002": "prefiro a primeira opção",
414664  }
414665  # a opcao que o operador escolheu, no texto da GERENCIA que ele aceitou (verbatim da mensagem da gerencia de 02/10, noite)
414666  _V383_OPTION_CHOSEN = ("tirar do livro de cobranças os nove pares do eco, os cinco excluídos e os quatro inconclusivos, porque não são cobranças da teoria. Eles passariam a constar "
414667                         "como rotas examinadas e excluídas, com os números e o motivo de cada uma. Isso pede um pré-registro V1.4 e uma v383, e a v382 ficaria selada só localmente.")
414668  _LOC_FLAGS_V383 = (
414669      "ext_loc_outcomes_kernel_checked", "ext_loc_Charge_kernel_checked", "ext_loc_Ledger_kernel_checked", "ext_loc_rule_kernel_checked", "ext_loc_ruleGiven_kernel_checked",
414670      "ext_loc_extinguished_kernel_checked", "ext_loc_the_rule_is_constant_in_the_ledger_kernel_proved", "ext_loc_falsified_extinguishes_the_charge_not_the_rule_kernel_proved",
414671      "ext_loc_the_gate_ignores_the_ledger_kernel_proved", "ext_loc_faceWeight_kernel_checked", "ext_loc_reflectionWeight_kernel_checked", "ext_loc_both_sides_are_read_kernel_proved",
414672      "ext_loc_the_face_reads_the_cost_as_complement_kernel_proved", "ext_loc_the_reflection_reads_the_payment_as_complement_kernel_proved", "ext_loc_the_tgl_is_optics_not_semi_kernel_proved",
414673      "ext_loc_finalStepNameProposed_kernel_checked", "ext_loc_final_step_named_by_the_payment_kernel_proved", "ext_loc_five_outcomes_kernel_proved", "ext_loc_the_ledger_of_charges_kernel_proved")
414674  _PSV_FLAGS_V383 = (
414675      "ext_psv_psion_kernel_checked", "ext_psv_psion_norm_one_kernel_proved", "ext_psv_inner_psion_psion_kernel_proved", "ext_psv_psion_is_the_zero_of_the_hidden_hamiltonian_kernel_proved",
414676      "ext_psv_psion_is_fixed_by_the_light_kernel_proved", "ext_psv_transmitted_kernel_checked", "ext_psv_charged_kernel_checked", "ext_psv_the_charge_is_continuous_both_sides_kernel_proved",
414677      "ext_psv_viscosity_is_the_constant_friction_kernel_proved", "ext_psv_the_charge_never_completes_kernel_proved", "ext_psv_no_full_static_witness_for_the_charge_kernel_proved",
414678      "ext_psv_viscosity_of_the_rule_kernel_proved", "ext_psv_the_psion_and_the_viscosity_kernel_proved")
414679  _V383_FLAGS = _LOC_FLAGS_V383 + _PSV_FLAGS_V383
414680  _V383_STONES = ("TGLExt/TheLedgerOfCharges.lean", "TGLExt/ThePsionAndTheViscosity.lean")
414681  _V383_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY|TGL_PRO" + "VED")
414682  _V383_OUTCOMES = ("NOT_FALSIFIED", "FALSIFIED", "INCONCLUSIVE", "AWAITING", "EXCLUDED_IN_READING")
414683  _V383_HOW = ("TOKEN_CONTAINS", "NUMBER_READ", "DECLARED")
414684  _V383_FINAL_STEP_NAME = "TETELESTAI_CONSUMMATED__PAYMENT_IN_THE_FACE_THE_NAME__COST_READ_IN_THE_REFLECTION__NOT_DISCRIMINATED_AT_AVAILABLE_SENSITIVITY__FALSIFIABLE_WHERE_THE_READING_LAW_ADMITS"
414685  # o PRE-REGISTRO DOS DOIS LADOS V1.4 (02/10/2026, noite; supersede o V1.3 pela DECISAO DO OPERADOR: os nove pares do eco fora do livro): caminho e sha256 LIDOS pelo gerador do candidato a partir dos arquivos
414686  _V383_PREREG = {
414687      "json": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_dois_lados_02out/PREREGISTRO_DOIS_LADOS_DELTA_K_20261002_V1_4.json", "sha256": "4a0019a3db649e01f7440c9a8fbd69a43747a35ef55b142ab4a1959263a17ca0"},
414688      "md": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_dois_lados_02out/PREREGISTRO_DOIS_LADOS_DELTA_K_20261002_V1_4.md", "sha256": "fc132b8f3e2d531b438027f00115df5be91856d4506e10385279ae58993892be"},
414689      "identificador": "PREREG_DOIS_LADOS_DELTA_K_20261002_V1_4", "mapa_seq": 290,
414690      "supersede": "PREREG_DOIS_LADOS_DELTA_K_20261002_V1_3 (mapa seq 282), que supersedia o V1.2 (seq 279), o V1.1 (seq 276) e o V1 (seq 275)",
414691  }
414692  _V383_B = "bancada_fases_5_6_7_v380"
414693  _V383_RD = "ringdown_dephasing_result_v2"
414694  # o LIVRO concreto, UMA cobranca por lei de leitura [INPUT: lado, criterio, lei, chave do core, token, modo e regra; o DESFECHO e LIDO do core pelo modo dito
414695  # e conferido contra o pre-registro V1.4]. Campos: id, lado, criterio_de_lado, registro, lei, chave_core, token, desfecho, como, numero (path/regra/verdict_path), na_regra, extras
414696  _V383_LEDGER_INPUT = (
414697      ("R1", "reflexo", "leitura por distancia (a escada)", "escada de distancias (SH0ES completo)", "K = E(z*)^{2beta/3} sobre o fundo nu; no fixo em z*", _V383_B, "SH0ES_IN_THE_BENCH_H0_LADDER_73P53_PM_1P02",
414698       "NOT_FALSIFIED", "NUMBER_READ", {"path": [_V383_B, "fase5", "P_sombra", "z_delta"], "rule": "abs_z_lt_5"}, True,
414699       {"z_fase4": ["bancada_fase4_v378", "P_ladder_d1b", "z_delta"], "H0": [_V383_B, "fase5", "validacao", "H0"], "sigma_H0": [_V383_B, "fase5", "validacao", "sigma_H0"]}),
414700      ("R2", "reflexo", "propagacao (o reflexo acumulado na distancia)", "propagacao de GW (banco residente; nao aberto para este fim)", "Gamma_omega = (1/2) beta tau* omega^2 (n = -2), tau* = t_Planck; estimador a construir", None, None,
414701       "AWAITING", "DECLARED", None, True, {}),
414702      ("R3", "reflexo", "distancia modular (dephasing na distancia)", "Coma", "D_L TGL vs a referencia publicada (valor, sigma e fonte LIDOS do core)", "coma_reveal_state_v376", "Z_TGL_P1P30_BOTH_SIGMAS",
414703       "NOT_FALSIFIED", "NUMBER_READ", {"path": ["coma_reveal_state_v376", "z_TGL_both_sigmas"], "rule": "abs_z_lt_5"}, True,
414704       {"reference_Mpc": ["coma_reveal_state_v376", "reference_Mpc"], "reference_sigma_Mpc": ["coma_reveal_state_v376", "reference_sigma_Mpc"], "source": ["coma_reveal_state_v376", "source"],
414705        "D_L_TGL_median_Mpc": ["coma_reveal_state_v376", "D_L_TGL_median_Mpc"]}),
414706      ("R4", "reflexo", "lente (a luz dobrada: projecao)", "piso dos vazios por lente (V11, SDSS DR7)", "rho_vazio/rho_bar >= beta (autocalibrante; unilateral)", "void_floor_v11", "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED",
414707       "NOT_FALSIFIED", "TOKEN_CONTAINS", None, True, {"rhat_cal": ["void_floor_v11", "primary", "rhat_cal"], "sigma": ["void_floor_v11", "primary", "sigma"], "L5": ["void_floor_v11", "primary", "L5"], "conjunto_congelado": ["void_floor_v11", "frozen", "verdicts"]}),
414708      ("R6", "face", "o custo POSTO na face por CONVENCAO (fundo vestido; nao canonica, ao lado) -- nao pela leitura (BAO e SH0ES sao distancia)", "fundo vestido (1+beta)Omega_m: D1 V3", "D1 V3: beta no fundo", "d1_camb_v3_real_v366", "TENSION_IS_NOT_FALSIFICATION",
414709       "INCONCLUSIVE", "NUMBER_READ", {"path": ["d1_camb_v3_real_v366", "z_alpha_sqrt_e"], "control": ["d1_camb_v3_real_v366", "autocorr", "params_below_50tau"], "control_ok": 0, "rule": "control_then_abs_z_lt_5"}, False,
414710       {"delta_chi2": ["d1_camb_v3_real_v366", "delta_chi2"], "at_threshold": ["d1_camb_v3_real_v366", "at_threshold"]}),
414711      ("F1", "face", "sem distancia (dH/dz): a face le o fluxo", "cronometros cosmicos (Moresco+2022; covariancia Moresco+2020)", "a face le o pagamento: H(z) do fundo nu (LCDM; beta so na lei por distancia); a alternativa e a lei D1b nos cronometros (I(z) = (2/3) ln E(z); K = E(z*)^{2beta/3})", _V383_B, "CC_COVARIANCE_MORESCO2020_T_LAW_GAIN_Z_M1P66_VS_DIAG_M3P22",
414712       "NOT_FALSIFIED", "NUMBER_READ", {"path": [_V383_B, "fase7", "T_z_ganho", "moresco2020"], "rule": "z_gain_ge_plus5_falsifies"}, True, {"lnB_sombra_vs_acumulada": [_V383_B, "fase7", "U_lnB_sombra_vs_acumulada", "moresco2020"], "poder_previo": [_V383_B, "fase7", "poder_previo", "moresco2020"]}),
414713      ("F2", "face", "o remanescente (o Nome M_f entregue): a RG", "ringdown (empilhamentos da V2; o GW250114 esta em ringdown_scope_v376.c6)", "correspondencia com a RG (tau* = t_Planck); ramo B ENCERRADO", _V383_RD, "INCONCLUSIVE_SYSTEMATICS",
414714       "INCONCLUSIVE", "TOKEN_CONTAINS", None, True,
414715       {"reasons": [_V383_RD, "reasons"], "mean_bias_rel": [_V383_RD, "stacks", "3.0", "mean_bias_rel"], "delta_tau": [_V383_RD, "stacks", "3.0", "delta_tau"], "sigma": [_V383_RD, "stacks", "3.0", "sigma"],
414716        "delta_pred_A": [_V383_RD, "stacks", "3.0", "delta_pred_A"], "power_B_ramo_encerrado": [_V383_RD, "stacks", "3.0", "power_B"], "n_used": [_V383_RD, "stacks", "3.0", "n_used"], "c6_status": ["ringdown_scope_v376", "c6_status"]}),
414717      ("F3a", "face", "o relogio local le a face de K_d (o custo local, Gamma ~ beta)", "relogios de laboratorio: P1 (materia, por particula)", "dephasing local sob P1; o sujeito e K_d", "clock_test_result_v369", "P1_NOT_FALSIFIED_UNDERPOWERED",
414718       "NOT_FALSIFIED", "TOKEN_CONTAINS", None, True, {"deficit_ordens_5sigma": ["clock_test_result_v369", "P1", "clock_5sigma_deficit_orders"], "poder_Z_expected": ["clock_test_result_v369", "P1", "platforms", 0, "Z_expected"], "plataforma": ["clock_test_result_v369", "P1", "platforms", 0, "id"]}),
414719      ("F3b", "face", "o relogio local le a face de K_d (modo de luz por braco)", "relogios de laboratorio: P2 (modo de luz por braco; LIGO)", "dephasing local sob P2", "clock_test_result_v369", "P2_EXCLUDED_IN_READING",
414720       "EXCLUDED_IN_READING", "TOKEN_CONTAINS", None, True,
414721       {"n_excluded": ["clock_test_result_v369", "P2", "n_excluded"], "n_series": ["clock_test_result_v369", "P2", "n_series"], "ordens_excluidas": ["clock_test_result_v369", "P2", "orders_excluded_median_with_cal"]}),
414722      ("F3c", "face", "o relogio local le a face de K_d (tempo estocastico universal)", "relogios de laboratorio: P3 (universal)", "dephasing universal (reparametrizacao)", "clock_test_result_v369", "P3_NO_LOCAL_OBSERVABLE",
414723       "AWAITING", "DECLARED", None, True, {}),
414724      ("F4", "face", "determinacao direta (a face), nao ajuste global (reflexos, ao lado)", "neutrino m2 (JUNO autonomo; a exposicao LIDA do core em fonte_juno)", "m2(TGL) lida do core; sigma do lado da previsao", "neutrino_m2", "TGL_NU_M2_ARMED_CONSISTENT",
414725       "NOT_FALSIFIED", "NUMBER_READ", {"path": ["neutrino_m2", "values", "kill_rule_satisfeita"], "rule": "kill_rule_flag"}, True,
414726       {"m2_pred_meV": ["neutrino_m2", "values", "m2_pred_meV"], "z_juno": ["neutrino_m2", "values", "escada_datada", 1, "tensao_sigma"], "fonte_juno": ["neutrino_m2", "values", "escada_datada", 1, "fonte"],
414727        "z_nufit_global": ["neutrino_m2", "values", "tensao_atual_sigma"], "kill_rule": ["neutrino_m2", "frozen", "kill_rule"], "projecao_2031_sigma": ["neutrino_m2", "values", "projecao_2031_sigma"], "escala": ["neutrino_m2", "frozen", "escala_dimensional"]}),
414728  )
414729  # as NOVE ROTAS examinadas FORA DO LIVRO -- o eco como COPIA ATRASADA (decisao do operador, 02/10, noite: NAO sao cobrancas da teoria; nao entram nas contagens
414730  # do livro, nao tem desfecho do tipo Charge, nao movem a regra). Campos: id, id no V1.3, par (amplitude, lei de atraso), chave do core, o ROTULO da Fase 6
414731  # (CITADO como fonte; o estado da rota e lido dele), caminho do veredito aninhado (ou None), estado ESPERADO (EXCLUDED_BY_DATA: o dado exclui o par; ou
414732  # INCONCLUSIVE), numeros (caminhos no core). O motivo de cada rota vem do pre-registro V1.4 (lido por hash) e as suas fontes sao cruzadas no core.
414733  _V383_ECHO_ROUTES = (
414734      ("ECO_a", "R5a", "(sqrt(beta), KMS 2pi/kappa)", _V383_B, "KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW", None, "EXCLUDED_BY_DATA",
414735       {"z_excl": [_V383_B, "fase6", "todos_KMS", "z_excl_R1"], "z_excl_o4_cego": [_V383_B, "fase6", "o4_KMS_cego", "z_excl_R1"], "n_eventos": [_V383_B, "fase6", "todos_KMS", "n_eventos"]}),
414736      ("ECO_b", "R5b", "(sin 2theta, KMS 2pi/kappa)", _V383_B, "KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW", None, "EXCLUDED_BY_DATA",
414737       {"z_excl": [_V383_B, "fase6", "todos_KMS", "z_excl_R2"], "z_excl_o4_cego": [_V383_B, "fase6", "o4_KMS_cego", "z_excl_R2"], "n_eventos": [_V383_B, "fase6", "todos_KMS", "n_eventos"]}),
414738      ("ECO_c", "R5c", "(sqrt(beta), DEC 2GM_f/(beta c^3))", _V383_B, "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_8P95_AND_16P83", None, "EXCLUDED_BY_DATA",
414739       {"z_excl": [_V383_B, "emenda_v5", "todos_DEC", "z_excl_R1"], "z_excl_o4_cego": [_V383_B, "emenda_v5", "o4_DEC_cego", "z_excl_R1"], "n_eventos": [_V383_B, "emenda_v5", "todos_DEC", "n_eventos"]}),
414740      ("ECO_d", "R5d", "(sin 2theta, DEC)", _V383_B, "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_8P95_AND_16P83", None, "EXCLUDED_BY_DATA",
414741       {"z_excl": [_V383_B, "emenda_v5", "todos_DEC", "z_excl_R2"], "z_excl_o4_cego": [_V383_B, "emenda_v5", "o4_DEC_cego", "z_excl_R2"], "n_eventos": [_V383_B, "emenda_v5", "todos_DEC", "n_eventos"]}),
414742      ("ECO_e", "R5e", "(sin 2theta, MAY ln 1/beta) -- V4, NAO cega", _V383_B, "AMENDMENT_V4_NOT_BLIND_SIN2THETA_MAY_FALSIFIED_Z_8P75_CONTROLS_MAX_Z_4P81", None, "EXCLUDED_BY_DATA",
414743       {"z_excl": [_V383_B, "emenda_v4", "todos_MAY", "z_excl_R2"], "controles_max_z": [_V383_B, "emenda_v4", "todos_MAY", "controles_max_z"]}),
414744      ("ECO_f", "R5f", "(sqrt(beta), MAY ln 1/beta)", _V383_B, "SQRT_BETA_MAY_INCONCLUSIVE_IS_THE_ESTIMATOR_LIMIT", None, "INCONCLUSIVE",
414745       {"sist_rel": [_V383_B, "emenda_v4", "todos_MAY", "sist_rel_R1"]}),
414746      ("ECO_g", "R5g", "(beta, DEC) -- o documento de dezembro", _V383_B, "DOC_PAIR_BETA_DEC_INCONCLUSIVE_SYSTEMATICS_BY_RULE_2_POWER_0P87_BLIND_POWER_1P47", None, "INCONCLUSIVE",
414747       {"sist_rel": [_V383_B, "emenda_v5", "todos_DEC", "sist_rel_R3"], "poder_ao_lado": [_V383_B, "emenda_v5", "todos_DEC", "poder_R3"]}),
414748      ("ECO_h", "R5h", "(beta, KMS 2pi/kappa)", _V383_B, "INCONCLUSIVE_SYSTEMATICS", [_V383_B, "fase6", "veredito_principal", "KMS|R3_quadrado"], "INCONCLUSIVE", {}),
414749      ("ECO_i", "R5i", "(beta, MAY ln 1/beta) -- V4", _V383_B, "INCONCLUSIVE_SYSTEMATICS", [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R3_quadrado"], "INCONCLUSIVE", {}),
414750  )
414751  # o ROTULO PROPRIO da Fase 6 de cada rota (o veredito da propria fase/emenda no core; o token do V1.4 e o do modulo v380 que a le) -- 3a afericao da v383, B-2
414752  _V383_ROUTE_PHASE6_LABEL = {
414753      "ECO_a": [_V383_B, "fase6", "veredito_principal", "KMS|R1_peso1"], "ECO_b": [_V383_B, "fase6", "veredito_principal", "KMS|R2_peso2_2theta"],
414754      "ECO_c": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R1_peso1"], "ECO_d": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R2_peso2_2theta"],
414755      "ECO_e": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R2_peso2_2theta"], "ECO_f": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R1_peso1"],
414756      "ECO_g": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R3_quadrado"], "ECO_h": [_V383_B, "fase6", "veredito_principal", "KMS|R3_quadrado"],
414757      "ECO_i": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R3_quadrado"],
414758  }
414759  # os QUALIFICADORES que o V1.4 da a duas rotas, LIDOS do core (M-1): ECO_e -- a exclusao vem da emenda V4, NAO cega, e o veredito V3 pre-registrado para o
414760  # MESMO par e inconclusivo; ECO_g -- o rotulo emitido e inconclusivo pela clausula 2, e pela clausula V5 (no pre-registro, NAO aplicada pelo pipeline) a leitura
414761  # seria sem poder e nao falsificada
414762  _V383_ROUTE_QUALIFIERS = {
414763      "ECO_e": {"v3_same_pair_verdict": [_V383_B, "fase6", "veredito_principal", "MAY|R2_peso2_2theta"], "v4_blindness": [_V383_B, "emenda_v4", "cegueira"]},
414764      "ECO_g": {"v5_clause_applied": [_V383_B, "emenda_v5", "clausula_v5_aplicada_pelo_pipeline"], "v5_clause_in_prereg": [_V383_B, "emenda_v5", "clausula_v5_no_preregistro"],
414765                "power_R3": [_V383_B, "emenda_v5", "todos_DEC", "poder_R3"]},
414766  }
414767  _V383_READINGS_RATIFIED = {
414768      # o texto das seis leituras COMO RATIFICADAS («Concordo com tudo, exceto com a sua visão semiótica»), verbatim do registro de 02/10 (tarde); a parte «semi» foi
414769      # corrigida AO LADO pelo operador e esta em _V383_CORRECTIONS_BESIDE -- nada aqui foi reescrito por cima (3a afericao, B4)
414770      "R1": ("β entra UMA vez, no reflexo = a leitura por distância do TOTAL (K = E(z*)^{2β/3}); o fundo é nu (a face, CMB+BAO, paga o Nome: Ω = 1, sem β); o nó é fixo em z* (o rosto). "
414771             "O mapa (1+β)Ω_m (só a matéria, no fundo; D1 V3) fica ao lado como medido sob outra convenção, não é a regra; «fator sobre o TOTAL» (15/09) = o reflexo lê o total, não uma parte: compatível."),
414772      "R2": ("o sujeito passivo é K_∂ = −log Δ_∂, o Hamiltoniano oculto, que não é oscilador de laboratório (H_eff = 0 até a projeção): as partições P1/P2/P3 não têm sujeito; nenhum relógio local lê β; "
414773             "a cobrança só se lê no reflexo (distância, propagação). Os cronômetros cósmicos (dH/dz, sem distância) leem a face (o pagamento) e não o custo: concorda com a Fase 7 (ln B 1,62 a favor de «β só na distância»; "
414774             "lei acumulada −1,66σ). TENSÃO a ratificar: em 30/09 o operador viu os cronômetros «como sombra»; pela chave de hoje, sombra que não reflete não cobra."),
414775      "R3": ("a face é a determinação direta (JUNO autônomo, já no rito: 2,21σ; σ do lado da previsão, ratificado); os ajustes globais são reflexos e a divergência de 0,5σ entre eles é custo de reflexo, "
414776             "não pagamento → perito oficial = JUNO; NuFIT 6.1 e Capozzi ao lado com a diferença dita. (A derivação mais fraca das seis.)"),
414777      "R4": ("o degrau final chama-se pelo pagamento: TETELESTAI CONSUMADO (a conferência consumativa; o custo pago na face = a implicação fechada, a RG recuperada); o teste de natureza vira o LIVRO DE COBRANÇAS "
414778             "no reflexo: um canal por lei de leitura, gerado do core, cada um com FALSIFIED possível (como os pares da Fase 6), nenhum movendo as bandeiras formais; «não discriminado à sensibilidade disponível» "
414779             "no lugar de «completed». Token proposto (a cunhagem é dele): TGL_QG_MODEL_FORMALLY_CLOSED__TETELESTAI_CONSUMMATED_COST_PAID_IN_THE_FACE__COST_READ_IN_THE_REFLECTION_NOT_DISCRIMINATED_AT_AVAILABLE_SENSITIVITY__FALSIFIABLE_PER_READING_LAW. "
414780             "A máquina V2 = o livro de cobranças (alvo v382)."),
414781      "R5": ("δ⟨K_∂⟩ lido no reflexo — (i) cosmologia: β|1+w| na leitura por distância do total, ancorada em z*; (ii) GW: Γ_ω = ½βτ★ω² na propagação (dephasing, n = −2), que é a MESMA coisa que |R|² = β "
414782             "lida por peso (uma decomposição, lida por fase ou por peso: `the_angle_is_the_projection`); o ringdown é a face (onde a massa aparece: o Nome M_f entregue) = pagamento, não custo. Λ = fronteira silenciosa "
414783             "(δ⟨K_∂⟩ = 0 em w = −1) [REAL na forma da lei]; «espectro de gradiente negativo» (15/09) fica [ONTO], sem identidade de operador, como a própria nota de 15/09 proíbe inferir."),
414784      "R6": ("ENCERRADO — o ringdown é a face (pagamento = correspondência com a RG); o custo não está nele; τ★ = GM/c³ põe o custo na face e contradiz a chave; M não se nomeia; a rota viva de β em GW é a propagação."),
414785  }
414786  _V383_CORRECTIONS_BESIDE = {
414787      "optics_operator_verbatim": "Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como o custo, a TGL permite ler os dois lados",
414788      "statute": "[DERIVED de leitura, gerencia] -- a correcao otica e do operador (verbatim acima); as reescritas abaixo APLICAM-NA as leituras ratificadas e sao da gerencia, nao ratificadas uma a uma",
414789      "R2": "o relogio LE a face de K_d (otica); o sujeito continua K_d, nao o oscilador local; o que faltou foi poder (P1), uma leitura excluida (P2) e um observavel (P3); a cobranca se le nos DOIS lados",
414790      "R4": "o livro de cobrancas tem os DOIS lados (o livro tem cobrancas da face); FALSIFIED so onde a lei do canal o admite; o nome proposto passou a TETELESTAI_CONSUMMATED__PAYMENT_IN_THE_FACE_THE_NAME__... (um so registro: a pedra)",
414791      "R5": "o estimando delta<K_d> le-se nos DOIS lados (reflexo: beta na distancia e na propagacao; face: o fundo nu nos cronometros, a RG no ringdown, o custo local nos relogios, a determinacao direta no neutrino)",
414792      "R6": "que o custo esteja no ringdown (Gamma ~ 1e-40 s^-1, legivel e nulo) e leitura [ONTO] da correcao otica; o core le o ringdown canonico como correspondencia com a RG, NAO como teste de beta (ringdown_scope_v376); o ramo B segue ENCERRADO",
414793      "R6_in_the_routes": "o V1.4 cita a R6 ratificada inteira no motivo das rotas; o trecho «o custo nao esta nele» foi corrigido ao lado depois (erratas F1/B11 e da 3a afericao da v382: que o custo esteja no ringdown e leitura [ONTO]); o que a rota usa da R6 e so «tau* = GM/c^3 poe o custo na face e contradiz a chave; M nao se nomeia», e a ligacao ao eco e [DERIVED de leitura, gerencia]",
414794      "alpha_in_the_preregistration": "o V1.4 registra a proveniencia de alpha pelo um.py do Nos no dia (a v382, nao custodiada); o valor e o literal CODATA 2018 (= SEALED_CODATA_ALPHA do programa, conferido exato), o mesmo da v381; o alpha do core e calculado pelo motor da identidade e concorda com ele a 1e-9 relativo -- conferido aqui",
414795      "phase6_label": "o campo rotulo_da_fase6_citado do V1.4 e o token do modulo v380 que le a Fase 6; o rotulo PROPRIO da Fase 6 (TGL_ECHO_RADICAL_V3__...) e lido aqui, ao lado, e da o mesmo estado",
414796      "echo": "os nove pares do eco como copia atrasada NAO sao cobrancas da teoria (decisao do operador, 02/10, noite: «prefiro a primeira opção»): sao rotas examinadas FORA do livro, com o estado lido do rotulo da Fase 6, os numeros e o motivo; a definicao do operador de 16/09 (o eco como resposta da fronteira) FICA",
414797      "optics": "a TGL e OTICA, nao semi-otica: a face le o pagamento, o reflexo le o custo, |T|^2 + |R|^2 = 1; nenhum lado e cego; o que difere e a lei de cada leitura e o instrumento com poder [INPUT/ONTO: a correcao do operador; o termo do kernel e so a identidade]",
414798  }
414799  _V383_STATUTE = ("a chave, a ratificacao de R1-R6 (com o texto ratificado guardado verbatim) e a correcao «a TGL e otica» sao do operador [INPUT/ONTO]; as reescritas que aplicam a correcao as leituras sao da "
414800                   "gerencia [DERIVED de leitura], ditas ao lado; as duas pedras sao termos [KERNEL] -- o que e trivial por construcao (a regra nao le o livro; o termo P = P; o nome proposto por rfl; o zero do "
414801                   "lock minimo; transmitido + cobrado = 1) esta DITO como tal; a otica (|T|^2 + |R|^2 = 1) e o Teorema S-d ja existente, e o nome the_tgl_is_optics_not_semi e [ONTO]; o psion = Omega e "
414802                   "definicao nomeada, ||psi|| = 1 e o campo Omega_norm, <psi,psi> = 1 e PROVADO pelo termo reader_reads_the_identity_one; HminMic e o lock minimo SOBRE o Hamiltoniano oculto K = -log Delta [KNOWN, sem def no kernel] "
````
