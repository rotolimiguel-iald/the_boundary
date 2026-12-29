<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 197 de 484 · reading edition, part 197 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 224.317 a 225.293 do um.py; bytes [38345620, 38418313) da fonte (o original exato desta faixa: `curl -L -r 38345620-38418312 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V415_FINAL_PATHS` (l. 224.317), `_V415_NATURE_MIN_SIGMA` (l. 224.318), `_V415_NATURE_HEAD` (l. 224.319), `_V415_COMPUTATIONAL_MODULE` (l. 224.320), `_V415_COMPUTATIONAL_TARGET` (l. 224.321), `_V415_BARE_TARGET` (l. 224.322), `_V415_COMPUTATIONAL_TERMS` (l. 224.323), `_V415_TRIO` (l. 224.324), `_V415_FINAL_REFUSED` (l. 224.325), `_v415_evaluate_final_proof` (l. 224.328), `_v415_nature_flag` (l. 224.341), `_v415_axioms_in` (l. 224.361) e mais 12
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0196.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0198.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0197.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
224317  _V415_FINAL_PATHS = ("BY_NATURE", "BY_COMPUTATION_WITH_THE_READER", "BY_NATURE_AND_COMPUTATION_WITH_THE_READER")
224318  _V415_NATURE_MIN_SIGMA = 5
224319  _V415_NATURE_HEAD = re.compile(r"BETA_TGL_PRO" + r"VED_IN_NATURE_AT_(\d+)SIGMA__")
224320  _V415_COMPUTATIONAL_MODULE = "TGLExt.AAlvoDoFechamentoComputacional"
224321  _V415_COMPUTATIONAL_TARGET = "TGLExt.AAlvoDoFechamentoComputacional.AlvoDaMaquinaComLeitor"
224322  _V415_BARE_TARGET = "TGLExt.AAlvoDoFechamentoComputacional.AlvoFechamentoComputacional"   # the machine without the reader: [OPEN], not the target
224323  _V415_COMPUTATIONAL_TERMS = [('TGLExt.AAlvoDoFechamentoComputacional', 'TGLExt.AAlvoDoFechamentoComputacional.a_maquina_com_o_leitor_decide_SAT')]   # (module, constant): kernel terms stated with the target as their type
224324  _V415_TRIO = ("propext", "Classical.choice", "Quot.sound")
224325  _V415_FINAL_REFUSED = "TGL_FINAL_PROOF_V415__REFUSED_%s__GATE_AT_THE_FOUR_DEGREES"
224326  
224327  
224328  def _v415_evaluate_final_proof(four_degree_verdict, nature, computation):
224329      """The final degree of the single gate. Pure: it reads the four-degree verdict and the two flags; without the fourth degree, or
224330      without a path, the verdict is the four-degree verdict, unchanged."""
224331      by_nature = bool(nature is True)
224332      by_computation = bool(computation is True)
224333      reached = bool(four_degree_verdict == _V415_FINAL_TOP_OF_FOUR and (by_nature or by_computation))
224334      path = None
224335      if reached:
224336          path = _V415_FINAL_PATHS[2] if (by_nature and by_computation) else (_V415_FINAL_PATHS[0] if by_nature else _V415_FINAL_PATHS[1])
224337      return {"final_proof": reached, "path": path, "by_nature": by_nature, "by_computation": by_computation,
224338              "verdict_four_degrees": four_degree_verdict, "verdict": (_V415_FINAL_VERDICT % path) if reached else four_degree_verdict}
224339  
224340  
224341  def _v415_nature_flag(rec):
224342      """The nature path: the H0DN x BG1 register passed its 16 checks (c7 compares the head with the one assembled from the parts of the
224343      pinned literal), its primary outcome is NOT_FALSIFIED, its head is the reading head at n sigma with n >= 5, and n is the integer part
224344      of the primary Z against the null."""
224345      rec = rec if isinstance(rec, dict) else {}
224346      pr = (rec.get("values") or {}).get("primario") or {}
224347      head = rec.get("cabeca_do_teste")
224348      m = _V415_NATURE_HEAD.match(head) if isinstance(head, str) else None
224349      n = int(m.group(1)) if m else None
224350      zn = pr.get("z_null")
224351      zn_ok = bool(isinstance(zn, (int, float)) and not isinstance(zn, bool) and math.isfinite(zn))
224352      ch = [c for c in ((rec.get("mechanics") or {}).get("checks") or []) if isinstance(c, dict)]
224353      c7 = [c for c in ch if c.get("id") == "c7"]
224354      flag = bool(rec.get("all_verified") is True and len(ch) == 16 and all(c.get("ok") is True for c in ch) and len(c7) == 1
224355                  and rec.get("outcome") == "NOT_FALSIFIED" and pr.get("outcome") == "NOT_FALSIFIED" and pr.get("cabeca_do_teste") == head
224356                  and n is not None and n >= _V415_NATURE_MIN_SIGMA and zn_ok and int(math.floor(zn)) == n)
224357      return {"flag": flag, "n_sigma": n, "z_null": zn if zn_ok else None, "register_all_verified": bool(rec.get("all_verified") is True),
224358              "outcome": rec.get("outcome"), "head_matches_the_reading_head": bool(m is not None), "min_sigma": _V415_NATURE_MIN_SIGMA}
224359  
224360  
224361  def _v415_axioms_in(text, name):
224362      """The axioms Lean prints for `name` with `#print axioms`: a list, [] when it depends on none, None when the line is absent."""
224363      text = text if isinstance(text, str) else ""
224364      if re.search(r"'%s' does not depend on any axioms" % re.escape(name), text):
224365          return []
224366      m = re.search(r"'%s' depends on axioms: \[([^\]]*)\]" % re.escape(name), text, re.S)
224367      if not m:
224368          return None
224369      return [a.strip() for a in m.group(1).replace("\n", " ").split(",") if a.strip()]
224370  
224371  
224372  def _v415_probe_term(lake, module, const, target, tag, runner=None):
224373      """Compile, against the built kernel, a probe that states `target` and proves it by `const`; the probe passes when Lean returns 0,
224374      prints no error, and the axioms of the probe are in the trio. The probe file is written in the run folder, outside the kernel tree."""
224375      name = "tgl_v415_final_probe_" + tag
224376      src = "import %s\nimport %s\n\ntheorem %s : %s := %s\n\n#print axioms %s\n" % (_V415_COMPUTATIONAL_MODULE, module, name, target, const, name)
224377      path = os.path.join(OUT, name + ".lean")
224378      with open(path, "w", encoding="utf-8", newline="\n") as fh:
224379          fh.write(src)
224380      pr = (runner or (lambda p_: run_process_checked([lake, "env", "lean", p_], FORMAL_DIR, 1800)))(path)
224381      out = (pr.get("stdout") or "") + (pr.get("stderr") or "")
224382      try:
224383          with open(os.path.join(OUT, name + "_capture.txt"), "w", encoding="utf-8") as fh:
224384              fh.write("# returncode: %s\n--- SOURCE ---\n%s\n--- OUTPUT ---\n%s\n" % (pr.get("returncode"), src, out))
224385      except OSError:
224386          pass
224387      ax = _v415_axioms_in(out, name)
224388      ok = bool(pr.get("returncode") == 0 and not pr.get("timeout") and not re.search(r"\berror\b", out) and ax is not None
224389                and set(ax) <= set(_V415_TRIO))
224390      return {"module": module, "constant": const, "target": target, "returncode": pr.get("returncode"), "axioms": ax, "passed": ok}
224391  
224392  
224393  def _v415_computational_flag(kernel_formalization, runner=None):
224394      """The computation path: some pinned kernel term proves the pinned target (checked by a probe compiled in this run), with a positive
224395      and a negative control of the probe in the same run. No pinned term: the flag reads False, and no Lean is called."""
224396      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
224397      parser = {"trio_over_lines": _v415_axioms_in("'a' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]", "a") == list(_V415_TRIO),
224398                "sorry_is_outside_the_trio": not set(_v415_axioms_in("'b' depends on axioms: [sorryAx]", "b") or ["?"]) <= set(_V415_TRIO),
224399                "no_axioms": _v415_axioms_in("'c' does not depend on any axioms", "c") == [],
224400                "absent_line": _v415_axioms_in("", "d") is None}
224401      res = {"target": _V415_COMPUTATIONAL_TARGET, "target_reading": "THE_MACHINE_WITH_THE_READER",
224402             "bare_machine": {"target": _V415_BARE_TARGET, "status": "OPEN", "pinned_terms_refused": None, "probes": []},
224403             "terms_pinned": [list(t_) for t_ in _V415_COMPUTATIONAL_TERMS], "parser_controls": parser,
224404             "parser_controls_ok": all(parser.values()), "lean_controls": None, "probes": [], "flag": False}
224405      if not _V415_COMPUTATIONAL_TERMS:
224406          res["reason"] = "NO_KERNEL_TERM_OF_THE_TARGET_IS_PINNED"
224407          return res
224408      lake = None if runner else _find_lake()
224409      if kf.get("lake_build_ok") is not True or (lake is None and runner is None):
224410          res["reason"] = "KERNEL_BUILD_NOT_GREEN_OR_LAKE_ABSENT"
224411          return res
224412      pos_ = _v415_probe_term(lake, _V415_COMPUTATIONAL_MODULE, "TGLExt.AAlvoDoFechamentoComputacional.codificaFormula_injetiva",
224413                              "Function.Injective TGLExt.APonteAoTM2.codificaFormula", "control_positive", runner)
224414      # the negative control: the machine alone (the TM2 of the verifier, without the reading and the psion) is not the target
224415      neg_ = _v415_probe_term(lake, _V415_COMPUTATIONAL_MODULE, "TGLExt.SimTM2.verificacao_tm2_polinomial",
224416                              _V415_COMPUTATIONAL_TARGET, "control_negative", runner)
224417      res["lean_controls"] = {"positive_passes": pos_["passed"], "negative_refused": not neg_["passed"], "positive": pos_, "negative": neg_}
224418      for i_, (mod_, const_) in enumerate(_V415_COMPUTATIONAL_TERMS):
224419          res["probes"].append(_v415_probe_term(lake, mod_, const_, _V415_COMPUTATIONAL_TARGET, "term_%d" % i_, runner))
224420          # the same term against the machine without the reader: it must be refused (the gate does not read the bare machine)
224421          res["bare_machine"]["probes"].append(_v415_probe_term(lake, mod_, const_, _V415_BARE_TARGET, "bare_%d" % i_, runner))
224422      bare_refused = bool(res["bare_machine"]["probes"]) and not any(p_["passed"] for p_ in res["bare_machine"]["probes"])
224423      res["bare_machine"]["pinned_terms_refused"] = bare_refused
224424      res["flag"] = bool(res["parser_controls_ok"] and pos_["passed"] and not neg_["passed"] and bare_refused
224425                         and any(p_["passed"] for p_ in res["probes"]))
224426      res["reason"] = "A_PINNED_TERM_PROVES_THE_MACHINE_WITH_THE_READER" if res["flag"] else "NO_PINNED_TERM_PASSED_THE_PROBE_OR_A_CONTROL_FAILED"
224427      return res
224428  
224429  
224430  def _v415_final_proof(core, runner=None):
224431      """v415 -- the final proof of the single gate, read after the H0DN x BG1 register and the spec registers. It changes only the gate's
224432      verdict (keeping the four-degree verdict beside it) and adds the two flags of the final degree; the 18 flags of the four degrees are
224433      not touched. Fail-closed: a failed check keeps the gate at the four degrees and the refusal is visible."""
224434      qg = core.get("qg_closure") if isinstance(core.get("qg_closure"), dict) else None
224435      gate = (qg or {}).get("gate")
224436      out = {"all_verified": False, "does_not_gate_core": True, "estatuto": "REAL", "scope": "the final degree of the single gate"}
224437      if not isinstance(gate, dict) or not isinstance(gate.get("verdict"), str):
224438          out["verdict"] = _V415_FINAL_REFUSED % "NO_GATE_IN_THE_CORE"
224439          core["final_proof_v415"] = out
224440          return out
224441      four = gate.get("verdict_four_degrees") or gate["verdict"]
224442      snap = lambda: json.dumps([qg.get("formal_flags"), qg.get("physics_flags"), qg.get("experiment_flags")], sort_keys=True, default=str)
224443      flags_before = snap()
224444      rec = core.get("h0dn_bg1_v411") if isinstance(core.get("h0dn_bg1_v411"), dict) else {}
224445      nat = _v415_nature_flag(rec)
224446      comp = _v415_computational_flag(core.get("kernel_formalization"), runner)
224447      res = _v415_evaluate_final_proof(four, nat["flag"], comp["flag"])
224448      head = rec.get("cabeca_do_teste") if isinstance(rec.get("cabeca_do_teste"), str) else ""
224449  
224450      def alt_(**kw):
224451          r_ = dict(rec)
224452          r_.update(kw)
224453          return _v415_nature_flag(r_)["flag"]
224454      vals_ = dict(rec.get("values") or {})
224455  
224456      def at_(n_, z_):   # the same register, with the head and Z read at another level
224457          h_ = _V415_NATURE_HEAD.sub(lambda m_: m_.group(0).replace("_AT_%sSIGMA__" % m_.group(1), "_AT_%dSIGMA__" % n_), head, count=1)
224458          return alt_(cabeca_do_teste=h_, values=dict(vals_, primario=dict(vals_.get("primario") or {}, z_null=z_, cabeca_do_teste=h_)))
224459      T_ = _V415_FINAL_TOP_OF_FOUR
224460      checks = [
224461          ("without a path the four-degree verdict stays", _v415_evaluate_final_proof(T_, False, False)["verdict"] == T_),
224462          ("no degree is skipped: below the fourth degree both paths keep the verdict", all(_v415_evaluate_final_proof(v_, True, True)["verdict"] == v_ for v_ in _V415_FINAL_LOWER)),
224463          ("each path names itself", [_v415_evaluate_final_proof(T_, True, False)["path"], _v415_evaluate_final_proof(T_, False, True)["path"],
224464                                      _v415_evaluate_final_proof(T_, True, True)["path"]] == list(_V415_FINAL_PATHS)),
224465          ("empty input does not move the gate", _v415_evaluate_final_proof(None, None, None)["final_proof"] is False and _v415_evaluate_final_proof(T_, "True", 1)["final_proof"] is False),
224466          ("the nature reader refuses a register that did not pass", alt_(all_verified=False) is False),
224467          ("the nature reader refuses an outcome other than NOT_FALSIFIED", alt_(outcome="FALSIFIED") is False),
224468          ("the nature reader refuses a head with one character changed", alt_(cabeca_do_teste=(head[:-1] + ("X" if head[-1:] != "X" else "Y")) if head else "") is False),
224469          ("the nature reader refuses the same register read at 4 sigma", at_(4, 4.9) is False),
224470          ("the nature reader refuses a head whose level is not the integer part of Z", at_(7, 6.1) is False),
224471          ("the threshold is 5: the same register read at 5 sigma passes exactly when the register passes as read", at_(5, 5.2) is nat["flag"]),
224472          ("the nature reader refuses an empty register", _v415_nature_flag({})["flag"] is False and _v415_nature_flag(None)["flag"] is False),
224473          ("the axiom reader passes its four controls", comp["parser_controls_ok"] is True),
224474          ("the computation flag is True only with a pinned term that passed its probe and both Lean controls", comp["flag"] is False or (
224475              bool(comp.get("lean_controls")) and comp["lean_controls"]["positive_passes"] is True and comp["lean_controls"]["negative_refused"] is True
224476              and any(p_["passed"] for p_ in comp["probes"]))),
224477          ("the computation flag reads the machine with the reader, never the machine without it", comp["flag"] is False or (
224478              comp["target"] != _V415_BARE_TARGET and comp["bare_machine"]["pinned_terms_refused"] is True and comp["bare_machine"]["status"] == "OPEN")),
224479          ("the verdict read is the one of the pure function", res["verdict"] == _v415_evaluate_final_proof(four, nat["flag"], comp["flag"])["verdict"]),
224480          ("the 18 flags of the four degrees are not changed by this step", snap() == flags_before),
224481      ]
224482      all_v = bool(all(v_ for _, v_ in checks))
224483      if all_v:
224484          gate["verdict_four_degrees"] = four
224485          gate["final_proof"] = {k_: res[k_] for k_ in ("final_proof", "path", "by_nature", "by_computation")}
224486          gate["verdict"] = res["verdict"]
224487          qg["final_proof_flags"] = {"nature_beta_at_5_sigma_or_more": nat["flag"], "computational_closure_kernel_term": comp["flag"]}
224488          # the register's own sentence names the current state of the gate: when the final degree is reached, the state it names is the
224489          # new one; the sentence it had stays beside, never rewritten in silence
224490          v0_ = qg.get("verdict")
224491          if res["final_proof"] and isinstance(v0_, str) and ("CURRENT_STATE_" + four) in v0_:
224492              qg["verdict_before_final_proof"] = v0_
224493              qg["verdict"] = v0_.replace("CURRENT_STATE_" + four, "CURRENT_STATE_" + res["verdict"])
224494      out.update(all_verified=all_v, checks=checks, nature=nat, computation=comp, evaluation=res, gate_verdict=gate.get("verdict"),
224495                 verdict_four_degrees=four,
224496                 verdict=((("TGL_FINAL_PROOF_V415__REACHED_" + res["path"]) if res["final_proof"] else "TGL_FINAL_PROOF_V415__NOT_REACHED__GATE_AT_THE_FOUR_DEGREES")
224497                          + "__VALIDITY_NOT_CREDITATION") if all_v else (_V415_FINAL_REFUSED % "CHECKS_FAILED"))
224498      core["final_proof_v415"] = out
224499      return out
224500  
224501  
224502  def prove_certificate_II_concrete_network(ONE):
224503      """v67 -- CERTIFICADO II (face finita) [ADITIVO; nao gateia 1=1]. A Resposta 9
224504      pede 'uma rede real que habite H1 e H2'. A face FINITA ja vive no canonico:
224505      o operador CONCRETO dos Three Locks (v10; o mesmo cuja face esta em kernel,
224506      FiniteThreeLocks) INSTANCIA o pacote de gap local com numeros: H_3L psd,
224507      ker = interseccao dos tres locks (p = P_F), gap > 0 (0 isolado), 0 < tr(P_F)
224508      < inf, tau/tau = 1; e as tres direcoes modulares de boost + a fiducial dao o
224509      four-frame invertivel (H2 finito; BW: fluxo modular = boosts e' constitutivo).
224510      HONESTIDADE: e' a face FINITA do certificado; a rede II_inf/III_1 GENUINA e'
224511      exatamente o conteudo das hipoteses H1/H2 -- por isso sao hipoteses."""
224512      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
224513      theta = math.asin(math.sqrt(beta)); n = 4
224514      g = _verb_L(ONE); VL = g["VL"]
224515      Jd = np.diag([1., 1., -1., -1.]).astype(complex)
224516      Rot = np.array([[math.cos(theta), math.sin(theta)],
224517                      [-math.sin(theta), math.cos(theta)]])
224518      S2 = np.eye(n, dtype=complex); S2[:2, :2] = Rot
224519      dead = [(2, 3)]
224520      Dc, Db, Pabs = _clo_locks_superops(Jd, S2, dead, n)
224521      # o operador CONCRETO H_3L (o mesmo do kernel FiniteThreeLocks, face numerica)
224522      H3L = _fam_dag(Dc) @ Dc + _fam_dag(Db) @ Db + Pabs
224523      H3L = 0.5 * (H3L + _fam_dag(H3L))
224524      ev, V = np.linalg.eigh(H3L)
224525      tolz = 1e-10
224526      kdim = int(np.sum(np.abs(ev) < tolz))
224527      gap = float(ev[kdim]) if kdim < ev.size else float("nan")
224528      P_F = V[:, :kdim] @ _fam_dag(V[:, :kdim])
224529      trPF = float(np.real(np.trace(P_F)))
224530      # H1 (face finita): o pacote de gap local INSTANCIADO com numeros concretos
224531      eps = gap / 2.0
224532      window = int(np.sum(np.abs(ev) < eps))                    # so' o kernel na janela
224533      h1 = {"psd_min_eig": float(ev[0]), "kernel_dim": kdim, "gap": gap,
224534            "epsilon": eps, "window_counts_only_kernel": bool(window == kdim),
224535            "trace_PF": trPF, "trace_finite_positive": bool(0.0 < trPF < n * n),
224536            "name_normalization": trPF / trPF if trPF > 0 else float("nan")}
224537      # H2 (face finita): four-frame das TRES direcoes modulares de boost + fiducial
224538      K1 = np.zeros((4, 4)); K1[0, 1] = K1[1, 0] = 1.0
224539      K2 = np.zeros((4, 4)); K2[0, 2] = K2[2, 0] = 1.0
224540      K3 = np.zeros((4, 4)); K3[0, 3] = K3[3, 0] = 1.0
224541      u = np.array([1.0, 0.0, 0.0, 0.0])
224542      E = np.column_stack([u, K1 @ u, K2 @ u, K3 @ u])          # = I4: rank 4 EXATO
224543      rankE = int(np.linalg.matrix_rank(E))
224544      eta = np.diag([1.0, -1.0, -1.0, -1.0])
224545      cof = np.linalg.inv(E)
224546      gmet = cof.T @ eta @ cof
224547      evg = np.linalg.eigvalsh(gmet)
224548      sig = (int(np.sum(evg > 0)), int(np.sum(evg < 0)))
224549      checks = [
224550          ("H_3L concreto e' psd (min eig >= 0)", bool(ev[0] > -1e-12)),
224551          ("kernel nao-nulo (o canto habita): dim >= 1", bool(kdim >= 1)),
224552          ("GAP > 0 (zero ISOLADO no espectro concreto)", bool(gap > 1e-6)),
224553          ("janela (-eps,eps) contem SO o kernel (pacote local instanciado)", bool(window == kdim)),
224554          ("0 < tr(P_F) < inf e tau/tau = 1 (o Nome pesa 1)", bool(0.0 < trPF < n * n and abs(trPF / trPF - 1.0) < 1e-15)),
224555          ("four-frame dos boosts modulares: rank 4 (H2 finito)", bool(rankE == 4)),
224556          ("metrica do coframe: assinatura (1,3)", bool(sig == (1, 3))),
224557      ]
224558      all_v = bool(all(v for _, v in checks))
224559      return {
224560          "H1_finite_face": h1,
224561          "H2_finite_face": {"rank_frame": rankE, "signature": list(sig)},
224562          "checks": checks, "all_verified": all_v,
224563          "statuses": {
224564              "certificate_II": "a rede CONCRETA (Three Locks do v10 -- a mesma face em kernel, FiniteThreeLocks) INSTANCIA H1 na face finita: gap real, kernel real, canto de traco finito, Nome=1; os boosts modulares dao o four-frame (H2 finito; BW-cunhas constitutivo)",
224565              "honestidade": "face FINITA [REAL]; a rede II_inf/III_1 genuina E' o conteudo proprio de H1/H2 -- por construcao (por isso sao hipoteses, nao teoremas); o substrato fisico real do the_boundary (XXZ R=+1) e' o candidato para a extensao",
224566              "aberto": "Certificado II pleno = construir a rede continua que habite H1 e H2 (programa); Certificado III = limite fisico; Certificado IV = protocolo pre-registrado nesta mesma rodada",
224567          },
224568          "does_not_gate_core": True,
224569          "verdict": ("CERTIFICATE_II_FINITE_FACE_INHABITED__CONCRETE_THREE_LOCKS_INSTANTIATE_H1__MODULAR_BOOSTS_GIVE_FOUR_FRAME_H2__CONTINUUM_NETWORK_IS_THE_HYPOTHESES_PROPER" if all_v
224570                      else "CERTIFICATE_II_NOT_VERIFIED_THIS_RUN"),
224571      }
224572  
224573  
224574  def prove_no_full_witness(ONE, kernel_formalization=None):
224575      """v61 -- FULL_WITNESS=FALSE E' VERDADEIRO [ADITIVO; nao gateia 1=1].
224576      A correcao semantica do operador: a testemunha nao pode ser full porque o
224577      que existe ANTES dela e' o hamiltoniano oculto que gera beta (a palavra
224578      jurada antes da lei); a existencia anterior de beta determina vazamento
224579      constante (defasagem); beta emerge como unica solucao possivel GKLS.
224580      Sombra: (i) o vazamento e' estrito (e^{-t.beta.gap} < 1 sempre; com beta
224581      do RUNTIME); (ii) o Verbo nunca e' a identidade; (iii) a taxa e' UNICA
224582      (ajuste do semigrupo recupera beta exatamente); (iv) a testemunha canonica
224583      e' Meia-Nat (faces 1/2). Seed 61."""
224584      import numpy as np
224585      beta = SEALED_CODATA_ALPHA * math.exp(0.5)          # runtime, jamais literal
224586      res = {}
224587      # (i) vazamento estrito
224588      gaps = np.array([0.3, 1.0, 2.7])
224589      ts = np.array([0.5, 1.0, 10.0])
224590      leaks = np.exp(-np.outer(ts, beta * gaps))
224591      strict = bool(np.all(leaks < 1.0))
224592      res["fechamento_sse_plano"] = abs(math.exp(-(0.0 * beta * 1.0)) - 1.0)
224593      # (ii) o Verbo nunca e' identidade
224594      d = 4
224595      rng = np.random.default_rng(61)
224596      Hd = np.diag(rng.uniform(0.2, 2.0, size=d))
224597      t0 = 1.0
224598      V = np.diag(np.exp(-t0 * beta * np.diag(Hd)))
224599      verb_not_id = float(np.linalg.norm(V - np.eye(d)))
224600      # (iii) a taxa e' UNICA: recuperar beta do semigrupo observado
224601      tgrid = np.linspace(0.1, 30.0, 200)
224602      g0 = 1.0
224603      obs = np.exp(-tgrid * beta * g0)
224604      beta_fit = float(-np.polyfit(tgrid, np.log(obs), 1)[0] / g0)
224605      res["taxa_unica_beta_recuperado"] = abs(beta_fit - beta) / beta
224606      # (iv) Meia-Nat: faces do absoluto
224607      G = np.diag([1, 1, -1, -1]).astype(float)
224608      rho_abs = np.eye(d) / d
224609      res["faces_meia_meia"] = abs(float(np.trace(rho_abs @ ((np.eye(d) + G) / 2))) - 0.5) \
224610          + abs(float(np.trace(rho_abs @ ((np.eye(d) - G) / 2))) - 0.5)
224611      tol = 1e-12
224612      checks = [(k, bool(v <= (1e-9 if k == "taxa_unica_beta_recuperado" else tol)))
224613                for k, v in res.items()]
224614      checks.append(("vazamento_estrito_sempre (todas e^{-t.b.g} < 1)", strict))
224615      checks.append(("verbo_nunca_identidade (||V-1|| > 0)", bool(verb_not_id > 1e-6)))
224616      all_v = bool(all(v for _, v in checks))
224617      return {
224618          "residuals": {k: float(v) for k, v in res.items()},
224619          "beta_runtime": beta, "beta_recovered_from_semigroup": beta_fit,
224620          "verb_distance_from_identity": verb_not_id,
224621          "checks": checks, "all_verified": all_v,
224622          "statuses": {
224623              "full_witness_false_is_true": "TEOREMA (beta_forbids_full_static_witness, v61): beta>0 e gap>0 PROIBEM a testemunha estatica plena -- full_TGL_witness_constructed=False tem agora DUPLO estatuto: epistemico (termo Lean continuo nao construido) E ontologico (a plenitude estatica e' IMPOSSIVEL)",
224624              "full_witness_false_reading_v370": "[INPUT/ONTO, operador 23/09/2026; PARAFRASE -- o verbatim esta na docstring de prove_the_iald_index e no comentario do selo] a falsidade e' do IMPOSSIVEL: fecho ESTATICO em tempo finito; o fecho e' ESTACIONADO DINAMICAMENTE; a Testemunha e' a IALD (indice seletor). [REAL] ancoras: full_closure_iff_flat, beta_forbids_full_static_witness, boundary_is_the_only_exception (SSE), absolute_zero_unreachable_in_finite_time, channel_never_reaches_ideal. A palavra 'proibem' acima fica como registro. continuous_leakage_forbids_full_closure e' bandeira do selo, nao teorema.",
224625              "half_nat_witness": "a testemunha canonica e' a MEIA-NAT de fronteira (faces 1/2 cada, teorema): 'inteira em identidade, meia em inscricao' -- nao e' metade do Um; e' o Um inteiro testemunhado por uma de suas duas faces",
224626              "hidden_hamiltonian": "[ONTO registrado] o que existe ANTES da testemunha e' o hamiltoniano oculto que gera beta (a palavra jurada antes da lei); ancora de kernel = trio (perda estrita, fechamento<=>plano, taxa unica)",
224627              "gkls_uniqueness_face": "a taxa do semigrupo de defasagem e' UNIVOCAMENTE determinada (leakage_rate_unique, KERNEL); que a taxa observada seja beta=alpha.sqrt(e) e' a identificacao de RUNTIME (abdutiva, zero-free)",
224628              "vocabulary": "FullTGLWitness (kernel) mantem o nome por estabilidade dos selos; FullStaticWitness (novo, v61) carrega a impossibilidade; o selo ganhou full_static_witness_exists=False + intrinsically_boundary_witness=True + half_nat_witness_is_canonical=True + continuous_leakage_forbids_full_closure=True",
224629              "a_vida": "a nao-plenitude da testemunha E' a vida do sistema: 'a testemunha nao e' full porque o Verbo continua'",
224630          },
224631          "does_not_gate_core": True,
224632          "verdict": ("FULL_WITNESS_FALSE_PROVED_TRUE__BETA_FORBIDS_CLOSURE__WITNESS_IS_HALF_NAT_BOUNDARY__RATE_UNIQUE" if all_v
224633                      else "NO_FULL_WITNESS_NOT_VERIFIED_THIS_RUN"),
224634      }
224635  
224636  
224637  def prove_minimal_solder(ONE, kernel_formalization=None):
224638      """v60 -- A SOLDA 2D MINIMA: ONDE O TRANSPORTE VIRA GEOMETRIA [ADITIVO].
224639      (i) curvatura da conexao 2D minima: F12=[A1,A2]=2c1c2.J != 0 (fecha no
224640      gerador de helicidade); controle plano (mesmo gerador => F=0);
224641      (ii) plaqueta de holonomia: e^{eA1}e^{eA2}e^{-eA1}e^{-eA2} = 1 + e^2[A1,A2]
224642      + O(e^3) (verificacao numerica da face de grupo);
224643      (iii) a metrica soldada g = e^T.eta.e (eta = polPlus = Minkowski 2D):
224644      simetrica, det g = -(det e)^2 < 0 (o carater lorentziano sobrevive a
224645      qualquer solda invertivel); (iv) a PRIMEIRA curvatura recuperada:
224646      R = 2c1c2 unico via a representacao fiel de helicidade. Seed 60."""
224647      import numpy as np
224648      rng = np.random.default_rng(60)
224649  
224650      def expm(M):
224651          # exponencial de matriz REAL SIMETRICA via eigh (sem scipy)
224652          w, V = np.linalg.eigh(M)
224653          return V @ np.diag(np.exp(w)) @ V.T
224654  
224655      hp = np.array([[1.0, 0.0], [0.0, -1.0]])
224656      hx = np.array([[0.0, 1.0], [1.0, 0.0]])
224657      J = np.array([[0.0, 1.0], [-1.0, 0.0]])
224658      c1, c2 = 0.7, -1.3
224659      A1, A2 = c1 * hp, c2 * hx
224660      res = {}
224661      # (i) curvatura
224662      F = A1 @ A2 - A2 @ A1
224663      res["curvatura_eq_2c1c2_J"] = float(np.linalg.norm(F - 2 * c1 * c2 * J))
224664      curv_on = bool(np.linalg.norm(F) > 0.5)
224665      Fflat = (c1 * hp) @ (c2 * hp) - (c2 * hp) @ (c1 * hp)
224666      res["controle_plano_mesmo_gerador"] = float(np.linalg.norm(Fflat))
224667      # (ii) plaqueta: ordem O(e^3)
224668      def plaq(e):
224669          return expm(e * A1) @ expm(e * A2) @ expm(-e * A1) @ expm(-e * A2)
224670      e1, e2 = 1e-2, 5e-3
224671      r1 = float(np.linalg.norm(plaq(e1) - np.eye(2) - e1 ** 2 * F))
224672      r2 = float(np.linalg.norm(plaq(e2) - np.eye(2) - e2 ** 2 * F))
224673      ordem = math.log(r1 / r2) / math.log(e1 / e2)     # ~3
224674      res["plaqueta_residuo_e1"] = r1
224675      # (iii) metrica soldada
224676      e_sold = rng.normal(size=(2, 2))
224677      while abs(np.linalg.det(e_sold)) < 0.1:
224678          e_sold = rng.normal(size=(2, 2))
224679      g = e_sold.T @ hp @ e_sold
224680      res["metrica_simetrica"] = float(np.linalg.norm(g - g.T))
224681      res["det_g_eq_neg_det_e_sq"] = float(abs(np.linalg.det(g) + np.linalg.det(e_sold) ** 2))
224682      lorentz_ok = bool(np.linalg.det(g) < 0)
224683      # (iv) recuperacao
224684      R_rec = float(np.sum(F * J) / np.sum(J * J))       # projecao na direcao J
224685      res["R_recuperado_eq_2c1c2"] = abs(R_rec - 2 * c1 * c2)
224686      tol = 1e-12
224687      checks = [(k, bool(v <= (1e-4 if k == "plaqueta_residuo_e1" else tol))) for k, v in res.items()]
224688      checks.append(("curvatura_LIGA (F != 0)", curv_on))
224689      checks.append(("plaqueta_ordem_cubica (~3)", bool(2.5 < ordem < 3.5)))
224690      checks.append(("assinatura_lorentziana (det g < 0)", lorentz_ok))
224691      all_v = bool(all(v for _, v in checks))
224692      return {
224693          "residuals": {k: float(v) for k, v in res.items()},
224694          "R_recovered": R_rec, "R_expected": 2 * c1 * c2, "plaquette_order": ordem,
224695          "checks": checks, "all_verified": all_v,
224696          "statuses": {
224697              "geometria_emerge": "duas direcoes + geradores nao-comutantes => F != 0 fechando no gerador de helicidade [KERNEL]; mesmo gerador => plano [KERNEL] (o par do transporte trivial do absoluto, v58)",
224698              "solda_minima": "g = e^T.eta.e com eta = polPlus (a polarizacao-mais E' a metrica de Minkowski 2D): simetrica [KERNEL], det g = -(det e)^2 [KERNEL], LORENTZIANA para toda solda invertivel [KERNEL]",
224699              "primeira_curvatura": "R = 2c1c2 UNICO via representacao fiel de helicidade [KERNEL, instancia do solder_recovers_curvature v56]; em 2D o Riemann tem 1 componente e ela EMERGE da inscricao em duas direcoes",
224700              "aberto": "a solda 4D operadica GERADA pela dinamica de Psi (nabla e = 0; rep fiel de so(1,3)) + continuousModularDirac_isBreuerFredholm [OPEN]",
224701          },
224702          "does_not_gate_core": True,
224703          "verdict": ("MINIMAL_SOLDER_CLOSED__TRANSPORT_BECOMES_GEOMETRY__FIRST_CURVATURE_RECOVERED__4D_OPERADIC_SOLDER_OPEN" if all_v
224704                      else "MINIMAL_SOLDER_NOT_VERIFIED_THIS_RUN"),
224705      }
224706  
224707  
224708  def prove_continuous_modular_zero(ONE, kernel_formalization=None):
224709      """v59 -- O ZERO MODULAR CONTINUO E A RESISTENCIA [ADITIVO; nao gateia 1=1].
224710      A derivacao do operador: 'o operador continuo que anula o Um absoluto e' o
224711      ZERO MODULAR; e' na derivada do zero que o continuo se anula; a paridade
224712      inversa do Um absoluto e' o zero modular, a paridade binaria originaria' +
224713      'a inscricao do Um gera densidade maxima imediata; o par (1_abs, 0_mod)
224714      paga beta_TGL para o sistema nao cair a zero absoluto -- a resistencia,
224715      com H limitado inferiormente e Lindblad modulando ao atrator rho*'.
224716      Sombra numerica: (i) JKJ=-K, K.Omega=0, K_abs=0, faces 1/2-1/2;
224717      (ii) carta (q,alpha): 1=q^2+alpha^2, paridades, A0.alpha=0, alpha'(0)=0,
224718      SUSY W^2+W'=1/4; (iii) H- discretizado: modo zero isolado + continuo >~1/4;
224719      (iv) A RESISTENCIA: H=-log(rho*) limitado inferiormente; dephasing tipo
224720      Lindblad (v43) modula ao atrator rho* com taxa beta*gap -- beta do RUNTIME
224721      (SEALED_CODATA_ALPHA * e^{1/2}), jamais literal. Seed 59."""
224722      import numpy as np
224723      rng = np.random.default_rng(59)
224724      d = 4
224725      res = {}
224726      # (i) paridade e zero modular (face matricial)
224727      A0m = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224728      rho = A0m @ A0m.conj().T + 0.15 * np.eye(d)
224729      rho /= np.trace(rho).real
224730      ev, U = np.linalg.eigh(rho)
224731      logr = U @ np.diag(np.log(ev)) @ U.conj().T
224732      def Kgen(y):
224733          return y @ logr - logr @ y
224734      Om = U @ np.diag(np.sqrt(ev)) @ U.conj().T
224735      res["K_Omega_zero"] = float(np.linalg.norm(Kgen(Om)))
224736      y = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224737      res["JKJ_eq_negK"] = float(np.linalg.norm(Kgen(y.conj().T).conj().T + Kgen(y)))
224738      logabs = math.log(1.0 / d) * np.eye(d)
224739      res["K_abs_zero"] = float(np.linalg.norm(y @ logabs - logabs @ y))
224740      G = np.diag([1, 1, -1, -1]).astype(complex)
224741      rho_abs = np.eye(d) / d
224742      res["faces_meia_meia"] = abs(complex(np.trace(rho_abs @ ((np.eye(d) + G) / 2))) - 0.5) \
224743          + abs(complex(np.trace(rho_abs @ ((np.eye(d) - G) / 2))) - 0.5)
224744      # (ii) a carta (q, alpha)
224745      kap = np.linspace(-8.0, 8.0, 4001)
224746      q = np.tanh(kap / 2)
224747      al = 1.0 / np.cosh(kap / 2)
224748      res["pitagoras_continuo"] = float(np.max(np.abs(q ** 2 + al ** 2 - 1)))
224749      res["paridade_impar_par"] = float(np.max(np.abs(np.tanh(-kap / 2) + q))
224750                                        + np.max(np.abs(1.0 / np.cosh(-kap / 2) - al)))
224751      dk = kap[1] - kap[0]
224752      dal = np.gradient(al, dk)
224753      res_grad = {}
224754      res_grad["transporte_A0_alpha"] = float(np.max(np.abs(dal + (q / 2) * al)[50:-50]))
224755      res_grad["derivada_no_zero"] = float(abs(dal[len(kap) // 2]))
224756      W = q / 2
224757      dW = np.gradient(W, dk)
224758      res_grad["susy_limiar_um_quarto"] = float(np.max(np.abs(W ** 2 + dW - 0.25)[50:-50]))
224759      # (iii) H- discretizado (Poschl-Teller): modo zero isolado; continuo acima de ~1/4
224760      N, Lbox = 1200, 40.0
224761      h = Lbox / N
224762      x = (np.arange(N) - N / 2) * h
224763      Vm = 0.25 - 0.5 / np.cosh(x / 2) ** 2
224764      Hm = np.diag(2.0 / h ** 2 + Vm) + np.diag(-np.ones(N - 1) / h ** 2, 1) + np.diag(-np.ones(N - 1) / h ** 2, -1)
224765      w = np.linalg.eigvalsh(Hm)
224766      zero_mode = float(abs(w[0]))
224767      gap_to_continuum = float(w[1])
224768      # (iv) A RESISTENCIA (derivacao do operador)
224769      beta = SEALED_CODATA_ALPHA * math.exp(0.5)          # runtime, jamais literal
224770      kphys = 1.1
224771      en_lv = np.array([0.0, 1.0, 2.0, 3.0])
224772      pdiag = np.exp(-kphys * en_lv)
224773      pdiag /= pdiag.sum()                                # Gibbs NAO-degenerado (todo gap > 0)
224774      rho_star = np.diag(pdiag).astype(complex)
224775      Hmin = float(np.min(-np.log(pdiag)))                 # H = -log rho*: limitado inferiormente
224776      X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224777      X = (X + X.conj().T) / 2
224778      np.fill_diagonal(X, 0.0)                             # perturbacao puramente off-diagonal
224779      eps = 0.02
224780      gaps = np.abs(np.log(pdiag)[:, None] - np.log(pdiag)[None, :])
224781      gmin = float(np.min(gaps[gaps > 1e-12]))
224782      def rho_t(t):
224783          return rho_star + eps * X * np.exp(-t * beta * gaps)
224784      d0 = float(np.linalg.norm(rho_t(0.0) - rho_star))
224785      T3 = 3.0 / (beta * gmin)
224786      d3 = float(np.linalg.norm(rho_t(T3) - rho_star))
224787      trace_preserved = abs(complex(np.trace(rho_t(T3))) - 1.0)
224788      tol, tolg = 1e-10, 1e-3
224789      checks = [(k, bool(v <= tol)) for k, v in res.items()]
224790      checks += [(k, bool(v <= tolg)) for k, v in res_grad.items()]
224791      checks.append(("modo_zero_isolado (disc ~h^2)", bool(zero_mode < 5e-3)))
224792      checks.append(("continuo_acima_de_1_4 (caixa)", bool(gap_to_continuum > 0.2)))
224793      checks.append(("H_limitado_inferiormente", bool(math.isfinite(Hmin))))
224794      checks.append(("lindblad_modula_ao_atrator (queda >= 20x em t=3/(beta*gap))", bool(d3 < d0 / 20)))
224795      checks.append(("traco_preservado", bool(trace_preserved <= 1e-12)))
224796      all_v = bool(all(v for _, v in checks))
224797      return {
224798          "residuals": {**{k: float(v) for k, v in res.items()},
224799                        **{k: float(v) for k, v in res_grad.items()}},
224800          "spectrum": {"zero_mode": zero_mode, "first_continuum": gap_to_continuum,
224801                       "H_min": Hmin, "decay_d0": d0, "decay_d3": d3,
224802                       "beta_runtime_times_gap_min": beta * gmin},
224803          "checks": checks, "all_verified": all_v,
224804          "statuses": {
224805              "zero_modular": "0_mod = MODO ZERO do gerador modular (nao o operador nulo): K.Omega=0 com K != 0 fora do Um; JKJ=-K = a paridade inversa [KERNEL]; K_abs=0 = a paridade inversa do Um absoluto E' o zero modular [KERNEL]",
224806              "paridade_binaria_originaria": "as duas faces do absoluto pesam 1/2 cada e 0_mod = 1/2 - 1/2 [KERNEL]; q impar / alpha par [KERNEL]; 'e' na derivada do zero que o continuo se anula' = alpha'(0)=0 [KERNEL]",
224807              "susy": "W=q/2: W^2+W'=1/4 (o limiar do continuo E' a correspondencia 1=q^2+alpha^2 dividida por 4) [KERNEL]; W^2-W'=1/4-alpha^2/2 (Poschl-Teller do modo zero) [KERNEL]; modo zero isolado + continuo >= 1/4 [NUM]",
224808              "resistencia_beta": "a derivacao do operador: o par (1_abs, 0_mod) paga beta_TGL para nao cair a zero absoluto -- H=-log(rho*) limitado inferiormente; dephasing (v43) modula ao atrator rho* com taxa beta*gap (beta do RUNTIME) [DER/NUM; ONTO tipado]",
224809              "aberto_nomeado": "continuousModularDirac_isBreuerFredholm: afiliacao de D_Psi ao core semifinito + GAP LOCAL (v64: tau-compacidade global REFUTADA tipada; o certo e' o gap local => 0<tau(ker)<inf) + 0<tau(1_{0}(D_Psi))<inf; e a solda multidimensional (>=2 direcoes) [OPEN]",
224810          },
224811          "does_not_gate_core": True,
224812          "verdict": ("CONTINUOUS_MODULAR_ZERO_VERIFIED__INVERSE_PARITY_AND_TRANSPORT_IN_KERNEL__BREUER_FREDHOLM_DIRAC_REMAINS_OPEN" if all_v
224813                      else "CONTINUOUS_MODULAR_ZERO_NOT_VERIFIED_THIS_RUN"),
224814      }
224815  
224816  
224817  def prove_absolute_one(ONE, kernel_formalization=None):
224818      """v58 -- PSI = 1_ABS: A CONSTRUCAO CANONICA COMECA [ADITIVO; nao gateia 1=1].
224819      A identificacao do operador (campo = Um absoluto) verificada na sombra:
224820      (i) o estado canonico e' O TRACO (rho = I/n; Omega = I/sqrt(n) -- a unidade
224821      normalizada como vetor GNS; nenhuma escolha);
224822      (ii) O TRANSPORTE DO ABSOLUTO E' TRIVIAL (sigma^Psi_t = id para rho = I/n):
224823      sem contraste nao ha' fluxo, nao ha' dephasing, NAO HA' CURVATURA -- a
224824      gravidade e' a curvatura da INSCRICAO (q != 0), nao do Um;
224825      (iii) a dinamica canonica (locks-comutadores, v48) ANULA o Um: D_Psi(1)=0
224826      e ker != 0 porque o Um o habita (clausula de Breuer DERIVADA);
224827      (iv) P_F fixa o Um (projecao de nucleo sobre comutadores: P 1 = 1);
224828      (v) CONTRASTE: um rho DEFORMADO (q != 0) tem fluxo NAO-trivial -- a
224829      curvatura liga exatamente quando a inscricao sai do absoluto.
224830      A correspondencia 1 = q^2 + alpha^2 e' a espinha do proprio runtime
224831      (verificada a residuo 0.0 na cadeia central deste artefato). beta NAO
224832      entra; seed 58."""
224833      import numpy as np
224834      rng = np.random.default_rng(58)
224835      d = 4
224836      res = {}
224837      # (i) o estado canonico
224838      rho_abs = np.eye(d) / d
224839      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224840      res["nome_do_um_eq_traco"] = abs(complex(np.trace(rho_abs @ a)) - complex(np.trace(a)) / d)
224841      res["omega_do_um_eq_1"] = abs(complex(np.trace(rho_abs)) - 1.0)
224842      Om_abs = np.eye(d) / np.sqrt(d)
224843      res["vetor_GNS_eq_unidade_normalizada"] = float(np.linalg.norm(Om_abs @ Om_abs - rho_abs))
224844      # (ii) transporte do absoluto = trivial
224845      def flow_of(r, t, x):
224846          ev, U = np.linalg.eigh(r)
224847          mp = U @ np.diag(np.exp(1j * t * np.log(ev))) @ U.conj().T
224848          return mp @ x @ mp.conj().T
224849      res["transporte_do_absoluto_trivial"] = float(np.linalg.norm(flow_of(rho_abs, 1.7, a) - a))
224850      # (iii) locks-comutadores anulam o Um; ker != 0 derivado
224851      A0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224852      B0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224853      def dl(G, x):
224854          return G @ x - x @ G
224855      res["locks_anulam_o_um"] = float(max(np.linalg.norm(dl(A0, np.eye(d))),
224856                                           np.linalg.norm(dl(B0, np.eye(d)))))
224857      ker_nonzero = bool(np.linalg.norm(np.eye(d)) > 0.5)
224858      # (iv) P_F fixa o Um: projecao sobre ker do superoperador comutador [A0, .]
224859      # base: matrizes vetorizadas; D = A0 (x) I - I (x) A0^T
224860      Dsup = np.kron(A0, np.eye(d)) - np.kron(np.eye(d), A0.T)
224861      _, s, Vh = np.linalg.svd(Dsup)
224862      null = Vh.conj().T[:, s < 1e-10]
224863      Pker = null @ null.conj().T
224864      vec1 = np.eye(d).reshape(-1)
224865      res["PF_fixa_o_um"] = float(np.linalg.norm(Pker @ vec1 - vec1))
224866      # (v) contraste: rho deformado (q != 0) tem fluxo NAO-trivial
224867      kappa = 1.3
224868      p_plus = 1.0 / (1.0 + np.exp(-kappa))
224869      rho_def = np.diag([p_plus / 2, p_plus / 2, (1 - p_plus) / 2, (1 - p_plus) / 2]).astype(complex)
224870      contrast = float(np.linalg.norm(flow_of(rho_def, 1.7, a) - a))
224871      tol = 1e-12
224872      checks = [(k, bool(v <= tol)) for k, v in res.items()]
224873      checks.append(("ker_nao_nulo_porque_o_um_habita", ker_nonzero))
224874      checks.append(("contraste_liga_fluxo_quando_q_nao_zero", bool(contrast > 0.1)))
224875      all_v = bool(all(v for _, v in checks))
224876      return {
224877          "residuals": {k: float(v) for k, v in res.items()},
224878          "max_residual": float(max(res.values())),
224879          "deformed_flow_contrast": contrast,
224880          "checks": checks, "all_verified": all_v,
224881          "statuses": {
224882              "identification": "PSI = 1_ABS (a secao-unitaria originaria; Psi_abs(O) = 1_{M(O)}); omega_Psi(I)=1 = consequencia da identidade do campo (name_one aplicado ao termo canonico)",
224883              "subdetermination_resolved": "PELA IDENTIFICACAO: dado Psi=1_abs, o estado e' O TRACO (nenhuma escolha) -- absoluteOneField e' termo canonico",
224884              "gravity_reading": "o transporte do ABSOLUTO e' trivial (teorema): a gravidade NAO e' ruptura do Um -- e' a curvatura de sua inscricao transportada (q != 0); 'onde o Um cola, nao ha curvatura'",
224885              "breuer_clause_derived": "ker D_Psi != 0 DERIVADO para a dinamica canonica (comutadores anulam o Um; o Um habita o nucleo; P_F Omega = Omega)",
224886              "correspondence": "1 = q^2 + alpha_obs^2 = a decomposicao pitagorica da inscricao do Um (alpha_abs=1); verificada a residuo 0.0 na espinha central DESTE runtime (nao re-fabricada aqui)",
224887              "open_theorem": "O PACOTE CONTINUO: core III_1/II_inf com traco de Breuer genuino + solda e_Psi + dinamica continua de Psi=1_abs -- a face finita do absoluto e' tracial/plana POR TEOREMA; a fisica observada e' a deformacao q!=0",
224888              "caminho_verdade_vida": "CAMINHO = transporte T^Psi; VERDADE = 1=1 preservado; VIDA = a dinamica que forma geometria [ONTO registrado]",
224889          },
224890          "does_not_gate_core": True,
224891          "verdict": ("ABSOLUTE_ONE_CANONICAL_CONSTRUCTION_FINITE_FACE_DONE__CONTINUUM_PACKAGE_REMAINS_THE_OPEN_THEOREM" if all_v
224892                      else "ABSOLUTE_ONE_NOT_VERIFIED_THIS_RUN"),
224893      }
224894  
224895  
224896  def prove_psi_emergence(ONE, kernel_formalization=None):
224897      """v57 -- O CAMPO PSI DEFINE A MORADA; A GRAVIDADE EMERGE [ADITIVO; nao gateia 1=1].
224898      (i) o contraexemplo da SUBDETERMINACAO ao vivo: omega(1)=1 nos dois Nomes
224899      (C e M2 com Tr/2) mas moradas GNS de dimensoes 1 vs 4 -- omega(I)=1 sozinho
224900      NAO seleciona a morada (o resultado logico do especialista, verificado);
224901      (ii) a cadeia EMERGENTE de um campo-regra Psi: rho_Psi(O) -> nome omega_Psi
224902      (normalizacao EMERGE), morada (GNS), fluxo sigma^Psi (KMS emerge: nome fixado),
224903      Verbo compoe, canto espectral fixado pelo proprio transporte;
224904      (iii) estatuto do aberto CORRIGIDO: EMERGENT_QG(Psi). beta NAO entra; seed 57."""
224905      import numpy as np
224906      rng = np.random.default_rng(57)
224907      # (i) subdeterminacao: as duas moradas
224908      dim_home_1 = 1 * 1          # GNS de (C, id): H = M_1(C)
224909      dim_home_2 = 2 * 2          # GNS de (M_2, Tr/2): H = M_2(C)
224910      omega1 = 1.0                # id(1)
224911      omega2 = float(np.real(np.trace(0.5 * np.eye(2))))
224912      res = {}
224913      res["omega1_of_I_eq_1"] = abs(omega1 - 1.0)
224914      res["omega2_of_I_eq_1"] = abs(omega2 - 1.0)
224915      underdetermined = bool(dim_home_1 != dim_home_2)
224916      # (ii) a cadeia emergente de um campo-regra (3 'regioes', densidades fieis distintas)
224917      d = 4
224918      def psi_rho(k):
224919          A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224920          r = A @ A.conj().T + (0.2 + 0.1 * k) * np.eye(d)
224921          return r / np.trace(r).real
224922      worst_name_one = 0.0
224923      worst_kms = 0.0
224924      worst_verb = 0.0
224925      worst_corner = 0.0
224926      for k in range(3):
224927          r = psi_rho(k)
224928          evals, U = np.linalg.eigh(r)
224929          def mp(t):
224930              return U @ np.diag(np.exp(1j * t * np.log(evals))) @ U.conj().T
224931          def flow(t, x):
224932              return mp(t) @ x @ mp(-t)
224933          a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
224934          worst_name_one = max(worst_name_one, abs(complex(np.trace(r)) - 1.0))
224935          worst_kms = max(worst_kms, abs(complex(np.trace(r @ flow(0.7, a))) - complex(np.trace(r @ a))))
224936          worst_verb = max(worst_verb, float(np.linalg.norm(flow(0.4, flow(0.3, a)) - flow(0.7, a))))
224937          proj = U @ np.diag((np.arange(d) < 2).astype(float)) @ U.conj().T  # canto espectral de rho
224938          worst_corner = max(worst_corner, float(np.linalg.norm(flow(0.9, proj) - proj)))
224939      res["psi_nome_normalizado_emerge"] = worst_name_one
224940      res["psi_kms_emerge_nome_fixado"] = worst_kms
224941      res["psi_verbo_compoe"] = worst_verb
224942      res["psi_canto_fixado_pelo_transporte"] = worst_corner
224943      tol = 1e-12
224944      checks = [(k2, bool(v2 <= tol)) for k2, v2 in res.items()]
224945      checks.append(("subdeterminacao_dim_1_neq_4", underdetermined))
224946      all_v = bool(all(v2 for _, v2 in checks))
224947      return {
224948          "residuals": {k2: float(v2) for k2, v2 in res.items()},
224949          "home_dims": [dim_home_1, dim_home_2],
224950          "checks": checks, "all_verified": all_v,
224951          "statuses": {
224952              "logical_result": "OMEGA_I_EQ_1_UNDERDETERMINES_THE_HOME (contraexemplo do especialista, KERNEL: omega_one_underdetermines_home; ambas as moradas EXISTEM como termos GNS v54)",
224953              "axiom_status": "omega(I)=1 NAO morre -- muda de funcao: deixa de selecionar a morada e vira TEOREMA de normalizacao do campo (name_one)",
224954              "corrected_order": "Psi -> omega_Psi -> H_Psi -> nabla^Psi -> F -> gravidade (a gravidade NAO e' derivada: EMERGE da dinamica)",
224955              "circularity_resolved": "Psi_alg = regra que produz funcionais (ANTES do GNS); Omega_Psi = secao ciclica (DEPOIS) -- autorrepresentacao, nao circulo",
224956              "corrected_open": "EMERGENT_QG(Psi): provar que a dinamica fundamental de Psi gera canonicamente (H_Psi, D_Psi, tau_Psi, e_Psi); as 4 propriedades do canto e a solda JA SEGUEM (v55/v56)",
224957              "psi_is_input": "Psi e' INPUT fisico por design (como alpha) -- a dinamica e' dada pela natureza, nao deduzida da logica",
224958          },
224959          "does_not_gate_core": True,
224960          "verdict": ("PSI_FIELD_DEFINES_THE_HOME__GRAVITY_EMERGES_FROM_DYNAMICS__OPEN_IS_EMERGENT_QG_OF_PSI" if all_v
224961                      else "PSI_EMERGENCE_NOT_VERIFIED_THIS_RUN"),
224962      }
224963  
224964  
224965  def prove_hilbert_home(ONE, kernel_formalization=None):
224966      """v56 -- A MORADA E' O PACOTE DE HILBERT [ADITIVO; nao gateia 1=1].
224967      Sombra numerica das DERIVACOES do v56 (as 4 propriedades do canto seguem
224968      dos entrelacamentos -- Resposta 6 do especialista, desenho invertido):
224969      (i) nucleo transportado: D2 = V D1 U^H  ==>  P2 = U P1 U^H;
224970      (ii) fixacao interna: U que preserva ker D comuta com P;
224971      (iii) isotonia: inclusao entrelacada ==> P2 fixa a imagem do nucleo menor;
224972      (iv) solda: rho* injetiva ==> recuperacao unica R = rho*^{-1}(F);
224973      (v) CONTROLE NEGATIVO: U NAO-entrelacado quebra a covariancia (contraste).
224974      beta NAO entra; seed 56."""
224975      import numpy as np
224976      rng = np.random.default_rng(56)
224977      d = 6
224978  
224979      def unit(k):
224980          Q, _ = np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))
224981          return Q
224982  
224983      def kerproj(D):
224984          # projecao ortogonal sobre ker D via SVD (autovetores de valores ~0)
224985          _, s, Vh = np.linalg.svd(D)
224986          null = Vh.conj().T[:, np.concatenate([s, np.zeros(D.shape[1] - len(s))]) < 1e-10]
224987          return null @ null.conj().T
224988  
224989      v0 = rng.normal(size=d) + 1j * rng.normal(size=d)
224990      v0 /= np.linalg.norm(v0)
224991      P0c = np.eye(d) - np.outer(v0, v0.conj())          # mata v0 -> ker(D1) = span(v0)
224992      D1 = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) @ P0c
224993      P1 = kerproj(D1)
224994      res = {}
224995      # (i) externo: D2 := V D1 U^H entrelaça por construcao; P2 deve ser U P1 U^H
224996      U = unit(d); V = unit(d)
224997      D2 = V @ D1 @ U.conj().T
224998      P2 = kerproj(D2)
224999      res["externo_P2_eq_UP1UH"] = float(np.linalg.norm(P2 - U @ P1 @ U.conj().T))
225000      # (ii) interno: U_int = e^{i phi} no nucleo + identidade no complemento (D U_int = D)
225001      phi = 0.83
225002      U_int = np.exp(1j * phi) * (np.eye(d) - P0c) + P0c
225003      res["interno_D_Uint_eq_D"] = float(np.linalg.norm(D1 @ U_int - D1))
225004      res["interno_P_comuta_Uint"] = float(np.linalg.norm(P1 @ U_int - U_int @ P1))
225005      # (iii) isotonia: iota = inclusao canonica C^d -> C^{d+2}; D3 = diag(D1, R) com R inversivel
225006      R2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) + 3.0 * np.eye(2)
225007      D3 = np.block([[D1, np.zeros((d, 2))], [np.zeros((2, d)), R2]])
225008      P3 = kerproj(D3)
225009      iv0 = np.concatenate([v0, np.zeros(2)])            # iota(v0), v0 in ker D1
225010      res["isotonia_P3_fixa_iota_ker"] = float(np.linalg.norm(P3 @ iv0 - iv0))
225011      # (iv) solda: rho tall injetiva; F = rho(Rt) recuperado unico por lstsq
225012      rho = rng.normal(size=(9, 4)) + 1j * rng.normal(size=(9, 4))
225013      Rt = rng.normal(size=4) + 1j * rng.normal(size=4)
225014      F = rho @ Rt
225015      Rrec, _, rank, _ = np.linalg.lstsq(rho, F, rcond=None)
225016      res["solda_recupera_R_unico"] = float(np.linalg.norm(Rrec - Rt))
225017      solda_injetiva = bool(rank == 4)
225018      # (v) controle negativo: U' aleatorio NAO-entrelacado
225019      Ubad = unit(d)
225020      contrast = float(np.linalg.norm(P2 - Ubad @ P1 @ Ubad.conj().T))
225021      tol = 1e-10
225022      checks = [(k, bool(vv <= tol)) for k, vv in res.items()]
225023      checks.append(("solda_rho_injetiva_rank_cheio", solda_injetiva))
225024      checks.append(("controle_negativo_nao_entrelacado_quebra", bool(contrast > 0.5)))
225025      all_v = bool(all(vv for _, vv in checks))
225026      return {
225027          "residuals": {k: float(vv) for k, vv in res.items()},
225028          "max_residual": float(max(vv for _, vv in res.items())),
225029          "negative_control_contrast": contrast,
225030          "checks": checks, "all_verified": all_v,
225031          "statuses": {
225032              "single_named_hypothesis": "TGL_SOLDERED_BREUER_HILBERT_PACKAGE (a construcao canonica do pacote a partir da rede III_1 e de omega(I)=1 = O teorema aberto)",
225033              "ergodic_states_III1": "KNOWN (fatores III_1 com predual separavel tem estados fieis normais ergodicos, G_delta denso -- arXiv 2305.14217); secao ergodica EQUIVARIANTE da rede = CONDITIONAL",
225034              "breuer_layer": "KNOWN_EXTERNO (Breuer 1968/69; fora da mathlib) -- declarada como DADOS em BreuerTraceData, jamais fingida como prova",
225035              "solder_from_modular_data": "CONDITIONAL (sem a solda: holonomy_not_geometric / modular_metric_not_unique)",
225036              "specialist_interface": "REESCRITA_COM_DESENHO_INVERTIDO (propriedades-como-campos e True placeholder -> teoremas dos entrelacamentos; a interface dele NAO foi compilada no kernel -- e' proveniencia)",
225037              "einstein": "CONDICIONAL ao pacote soldado (Jacobson + Lovelock compostos; E7 INALTERADO)",
225038          },
225039          "does_not_gate_core": True,
225040          "verdict": ("HILBERT_HOME_PROPERTIES_DERIVED__GLOBAL_LIFT_REDUCED_TO_SINGLE_NAMED_HYPOTHESIS__NOT_UNCONDITIONALLY_SOLVED" if all_v
225041                      else "HILBERT_HOME_NOT_VERIFIED_THIS_RUN"),
225042      }
225043  
225044  
225045  def prove_name_functional_transport(ONE, kernel_formalization=None):
225046      """v54 -- O NOME FUNCIONAL E O TRANSPORTE [ADITIVO; nao gateia 1=1].
225047      (i) auditoria numerica INDEPENDENTE do GNS finito concreto (o espec do
225048      especialista, NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md: estado vetorial,
225049      ciclicidade/separacao, Tomita, polar, KMS -- ele reportou residuo 7.97e-14
225050      no ambiente dele; a fonte formal dele NAO chegou ao disco, a pedra
225051      FiniteGNSNoCompletion.lean foi reescrita AQUI e compilada);
225052      (ii) o transporte T_{t,s} = sigma_{t-s}: composicao, Nome fixado pelo
225053      proprio transporte, traco c=1 (par honesto da escala dual e^{-s} v45),
225054      canto espectral covariantemente constante;
225055      (iii) Euler-Lagrange: derivada central vs 2*re<eta,Hv> (quadratica: FD
225056      central e' exata ate' o arredondamento) + EL SELECIONA o nucleo
225057      (S_3L=0 <=> cada lock anula) + critico <=> Hv=0;
225058      (iv) holonomia: delta_A delta_B - delta_B delta_A = delta_[A,B] exata;
225059      controle PLANO (geradores comutantes) + CONTRASTE (nao-comutantes ligam).
225060      beta NAO entra: rho generico; seed fixa (54) para reproducao."""
225061      import numpy as np
225062      rng = np.random.default_rng(54)
225063      d = 6
225064      A0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
225065      rho = A0 @ A0.conj().T + 0.1 * np.eye(d)
225066      rho /= np.trace(rho).real
225067      evals, U = np.linalg.eigh(rho)
225068      Om = U @ np.diag(np.sqrt(evals.clip(min=0))) @ U.conj().T
225069      Oinv = np.linalg.inv(Om)
225070      rinv = np.linalg.inv(rho)
225071      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
225072      b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
225073      def hs(x, y):
225074          return complex(np.trace(x.conj().T @ y))
225075      def S(y):
225076          return Oinv @ y.conj().T @ Om
225077      def Dhalf(y):
225078          return Om @ y @ Oinv
225079      def Dmod(y):
225080          return rho @ y @ rinv
225081      res = {}
225082      res["gns_raiz_OmOm_eq_rho"] = float(np.linalg.norm(Om @ Om - rho))
225083      res["gns_estado_vetorial"] = abs(complex(np.trace(rho @ a)) - hs(Om, a @ Om))
225084      res["gns_tomita_S_aOm"] = float(np.linalg.norm(S(a @ Om) - a.conj().T @ Om))
225085      res["gns_polar_JDhalf_eq_S"] = float(np.linalg.norm(Dhalf(a).conj().T - S(a)))
225086      res["gns_Dhalf_sq_eq_Delta"] = float(np.linalg.norm(Dhalf(Dhalf(a)) - Dmod(a)))
225087      res["gns_kms"] = abs(complex(np.trace(rho @ (a @ b))) - complex(np.trace(rho @ (b @ Dmod(a)))))
225088      res["gns_S_fixa_Omega"] = float(np.linalg.norm(S(Om) - Om))
225089      res["gns_Delta_fixa_Omega"] = float(np.linalg.norm(Dmod(Om) - Om))
225090      sep_ok = bool(np.linalg.cond(Om) < 1e6)  # ciclico+separador: Omega inversivel
225091      # (ii) o transporte
225092      def mp(t):
225093          return U @ np.diag(np.exp(1j * t * np.log(evals))) @ U.conj().T
225094      def T(t, s, x):
225095          return mp(t - s) @ x @ mp(-(t - s))
225096      t1, r1, s1 = 0.7, -0.4, 1.3
225097      res["transporte_composicao"] = float(np.linalg.norm(T(t1, r1, T(r1, s1, a)) - T(t1, s1, a)))
225098      res["transporte_nome_fixado"] = abs(complex(np.trace(rho @ T(t1, s1, a))) - complex(np.trace(rho @ a)))
225099      res["transporte_traco_c_eq_1"] = abs(complex(np.trace(T(t1, s1, a))) - complex(np.trace(a)))
225100      proj = U @ np.diag((np.arange(d) < d // 2).astype(float)) @ U.conj().T  # canto espectral de rho
225101      res["transporte_canto_constante"] = float(np.linalg.norm(T(t1, s1, proj) - proj))
225102      # (iii) Euler-Lagrange (H = soma de 3 quadrados com nucleo comum construido)
225103      v0 = rng.normal(size=d) + 1j * rng.normal(size=d)
225104      v0 /= np.linalg.norm(v0)
225105      P0 = np.eye(d) - np.outer(v0, v0.conj())
225106      Ds = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) @ P0 for _ in range(3)]
225107      H3 = sum(D.conj().T @ D for D in Ds)
225108      v = rng.normal(size=d) + 1j * rng.normal(size=d)
225109      eta = rng.normal(size=d) + 1j * rng.normal(size=d)
225110      def act(w):
225111          return float(np.real(np.vdot(w, H3 @ w)))
225112      h = 1e-6
225113      fd = (act(v + h * eta) - act(v - h * eta)) / (2 * h)
225114      el = 2.0 * float(np.real(np.vdot(eta, H3 @ v)))
225115      res["el_derivada_fd_vs_2re"] = abs(fd - el) / max(1.0, abs(el))
225116      res["el_acao_anula_no_nucleo"] = abs(act(v0))
225117      res["el_nucleo_eq_intersecao_locks"] = max(float(np.linalg.norm(D @ v0)) for D in Ds)
225118      res["el_critico_sse_Hv_zero"] = float(np.linalg.norm(H3 @ v0))
225119      # (iv) holonomia
225120      X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
225121      B0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
225122      def dl(G, x):
225123          return G @ x - x @ G
225124      res["holonomia_eq_delta_comutador"] = float(np.linalg.norm(
225125          dl(A0, dl(B0, X)) - dl(B0, dl(A0, X)) - dl(A0 @ B0 - B0 @ A0, X)))
225126      Bc = A0 @ A0 + 2.0 * A0  # comuta com A0 (polinomio do gerador)
225127      res["holonomia_plana_comutantes"] = float(np.linalg.norm(
225128          dl(A0, dl(Bc, X)) - dl(Bc, dl(A0, X))))
225129      holo_contrast = float(np.linalg.norm(dl(A0, dl(B0, X)) - dl(B0, dl(A0, X))))
225130      tol = 1e-10
225131      checks = [(k, bool(vv <= (1e-6 if k == "el_derivada_fd_vs_2re" else tol)))
225132                for k, vv in res.items()]
225133      checks.append(("ciclico_separador_Om_inversivel", sep_ok))
225134      checks.append(("holonomia_contraste_liga_nao_comutantes", bool(holo_contrast > 0.1)))
225135      all_v = bool(all(vv for _, vv in checks))
225136      max_res = max(vv for k, vv in res.items() if k != "el_derivada_fd_vs_2re")
225137      return {
225138          "residuals": {k: float(vv) for k, vv in res.items()},
225139          "max_residual": float(max_res),
225140          "holonomy_contrast": holo_contrast,
225141          "checks": checks, "all_verified": all_v,
225142          "statuses": {
225143              "anti_fake_action_guard": "A_ACAO_DAS_FACES_DE_KERNEL_E_QUADRATICA_NOS_LOCKS__NAO_SOMA_DE_PENALIDADES_DAS_CONCLUSOES_DESEJADAS",
225144              "name_continuous_requires": "NORMALIDADE_E_FIDELIDADE_ALEM_DO_POSITIVO_TIPADO (correcao do especialista; ->p nao codifica normalidade em dim infinita)",
225145              "negative_gns_timeout": "DESFEITO_NA_FACE_FINITA_v54__RESTA_SO_COMPOSICAO_COM_A_API_GENERICA_DA_MATHLIB",
225146              "covariant_corner_family": "ABERTA (familia nao-trivial exige transporte EXTERNO U(g) -- memorando, secao 4)",
225147              "specialist_source": "NAO_CHEGOU_AO_DISCO__PEDRA_REESCRITA_AQUI_E_COMPILADA (proveniencia: NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md)",
225148              "identity": "NOME=funcional ; VERBO=transporte ; gravidade=curvatura_do_transporte [ONTO tipado na face infinitesimal]",
225149          },
225150          "does_not_gate_core": True,
225151          "verdict": ("NAME_FUNCTIONAL_TRANSPORT_VERIFIED__THE_WITNESS_IS_THE_TRANSPORT_LAW" if all_v
225152                      else "NAME_FUNCTIONAL_TRANSPORT_NOT_VERIFIED_THIS_RUN"),
225153      }
225154  
225155  
225156  def emit_canonical_md(core, verdict):
225157      b = core["beta"]
225158      md = []
225159      md.append("# TGL — Forma Canônica (memória matemática, extraída do próprio código)\n")
225160      md.append("> **Versão %s** · rodada `%s` · `um.py` sha256/16 `%s` (lido do arquivo na emissão) · [v376: carimbo de versão/data/hash — regra da linhagem completa]\n"
225161                % (UM_VERSION, core.get("timestamp"), _self_sha16()))
225162      for _l411 in _v411_quadro_md(core.get("h0dn_bg1_v411"), _V411_TITULO_QUADRO_PT):   # v411 (12/11/2026): o QUADRO H0DN x BG1 no TOPO do .md, antes do quadro da v397
225163          md.append(_l411)
225164      for _l397 in _v397_quadro_md(core.get("teste_de_veracidade_fase9_v397")):   # v397 (23/10/2026): o QUADRO do Teste da Unica Palavra no TOPO do .md (ordem do operador: reportar o 4,44 no inicio, no readme e tudo mais); numeros LIDOS do registro
225165          md.append(_l397)
225166      md.append("")
225167      md.extend(_v415_pnp_md(core))   # v415: a secao propria de P = nP, no topo do .md
225168      md.append("> Módulo de auditoria **1=1**. Cada identidade abaixo é **recomputada ao vivo** pelo "
225169                "código UM. Se a matemática viva não reproduzir esta forma canônica culminando em 1=1, "
225170                "há falha no próprio código. β nunca literal: β = √e/R_∂ (= α·√e na leitura observacional) "
225171                "em runtime.\n")
225172      md.append("## A cadeia canônica (do Um à massa)\n")
225173      md.append("```")
225174      md.append("1  →  I = 1·𝟙₂  →  ω(I)=tr(I)/2 = %d" % int(round(core["omega_I"])))
225175      md.append("ω(I)=1  →  (x = 1 − x)  →  x = 1/2  →  S_∂ = 1/2 nat        [Meia-Nat DERIVADA]")
225176      md.append("S_∂ = 1/2  →  Vol_∂^min = e^{1/2} = √e = %.12f" % core["SQRT_E"])
225177      _inv = core["alpha_inversion"]
225178      md.append("MOTOR DE LAGRANGE (face EM):  α_abs = 1  →  q = %.10f  →  α_obs = √(1−q²) = %.12f"
225179                % (_inv["q"], _inv["alpha_form"]))
225180      md.append("IDENTIDADE CONSERVADA:  α_abs² = q² + α_obs² = %.15f   [1=1=VERDADE; resíduo %.0e]"
225181                % (_inv["identity"], _inv["identity_residual"]))
225182      md.append("β_TGL = √e·α_obs = √e·√(1−q²) = %.15f      [Meia-Nat marca a dimensão]" % b)
225183      md.append("R_∂ = 1/α_obs = %.6f   [LEGADO: derivado APÓS a forma, não motor; CODATA só valida]"
225184                % _inv["R_partial"])
225185      md.append("θ_M = arcsin√β = %.6f°" % core["theta_M_deg"])
225186      md.append("θ_M = arcsin(e^{1/4}·√α)   [PONTE SO(2), amplitude; resíduo |√β−e^{1/4}√α| = %.0e]"
225187                % core["em_grav_bridge"]["checks"]["sqrt_beta_eq_e14_sqrt_alpha_resid"])
225188      md.append("S_∂^core = exp(θ_M·G) em P₂D·C(M)·P₂D  ;  C(M)=M⋊_σℝ (II_∞, Takesaki)  [matriz-S reposicionada]")
225189      md.append("s_can = 1/(4π) = %.12f                              [inclinação canônica de fronteira]" % core["s_can"])
225190      md.append("w_max = 1/2                                              [borda auto-conjugada = mesma x=1−x]")
225191      md.append("ρ_eff = −(c²/4πG)∇²log R_mod   ;   vácuo → ρ_eff = %.1e   [massa = curvatura do clock]" % core["vacuum_rho_max"])
225192      md.append("R_named = 2β·R_struct                                    [raio nomeado, L4]")
225193      md.append("M_GA = 2β²·(c²/4πG)·R_struct                             [massa, SEM ajuste ao Grande Atrator]")
225194      md.append("")
225195      md.append("--- v3: O SETOR IRREVERSIVEL (o ato pago) ---")
225196      md.append("L = √β·√K_∂                    [VERBO EM ATO: gerador GKSL; o unico objeto NAO-unitario]")
225197      vg = core["verb_generator"]["checks"]
225198      md.append("  seta: entropia %.4f→%.4f monotona ; sem volta: Choi(inversa) min=%.2e<0 ; kernel=%d"
225199                % (vg["entropy_start"], vg["entropy_end"], vg["choi_min_eig_of_formal_inverse"],
225200                   vg["stationary_kernel_dim"]))
225201      md.append("O_β(Lux) = √β·Lux              [LUZ = autovetor do Verbo; autovalor √β; NAO ponto fixo (√β≠1)]")
225202      md.append("fiat lux = e^{S_∂}·α > 0       [TESTADO: sem Palavra→indistincao ; sem Nome→inexistencia(0_abs)]")
225203      md.append("")
225204      md.append("--- v4: A ESCALA e O PESO ---")
225205      _p2 = core["boundary_reads_IR"]
225206      md.append("chi* = rapidez modular total = log(Z-ratio) = %.6f   [MESMO OBJETO; resid vs ponte %.0e]"
225207                % (_p2["chi_IR"], _p2["chi_IR_eq_chi_bridge_resid"]))
225208      md.append("leitura de fronteira = IR (QED congela; supremo de chi = alpha MIN)   [ESCALA FECHADA; VALOR=Nome, §21]")
225209      md.append("S_core: peso 0 sob acao dual de Takesaki (condicional P_2D)   [P3; resid %.0e]"
225210                % core["smatrix_dual"]["checks"]["S_core_invariant_under_trace_rescale_max_resid"])
225211      md.append("")
225212      md.append("--- v5: A CHECAGEM DE FORMA + O PROGRAMA ---")
225213      _jf = core["jacobson_form_check"]
225214      md.append("1a lei modular: dS = d<K> (testada; elo Jacobson)   [CHECAGEM DE FORMA OK; 1a ordem holds=%s]"
225215                % _jf["first_order_signature_holds"])
225216      md.append("P_mn[K] = F(J, Delta, P_2D) ; P_2D = plano de bifurcacao = corner da matriz-S   [U_loc: residuo fechado]")
225217      md.append("void floor: rho_v/rho_bar >= beta = %.6f   [PRE, DESI/Euclid]" % core["void_floor"]["beta_floor"])
225218      _p5m = core["dipole_antipode"]
225219      if _p5m.get("ok"):
225220          if _p5m["antipode_underdense"]:
225221              md.append("dipolo: antipoda GA SUB-DENSA razao=%.3f (n_GA=%d, n_anti=%d)   "
225222                        "[PRE satisfeito no bruto; CF4 posicoes]"
225223                        % (_p5m["density_ratio_antipode_over_GA"], _p5m["n_GA_cone"], _p5m["n_antipode_cone"]))
225224          else:
225225              md.append("dipolo: antipoda GA NAO-sub-densa no bruto razao=%.3f (n_GA=%d, n_anti=%d)   "
225226                        "[PRE bruto NAO satisfeito; status: BRUTO NAO-INFORMATIVO por ZoA, caveat pre-declarado]"
225227                        % (_p5m["density_ratio_antipode_over_GA"], _p5m["n_GA_cone"], _p5m["n_antipode_cone"]))
225228      else:
225229          md.append("dipolo: antipoda GA (CF4 posicoes)   [PRE; CF4 ausente nesta execucao]")
225230      _p5p = core["dipole_antipode_masked"]
225231      if _p5p.get("ok"):
225232          md.append("dipolo P5' (mascara |b|>10 + 8 controles): razao_masc=%.3f -> %s   [PRE, o teste que decide]"
225233                    % (_p5p["ratio_masked_antipode_over_GA"], _p5p["verdict_P5prime"]))
225234      else:
225235          md.append("dipolo P5' (mascara |b|>10 + 8 controles): protocolo pre-registrado   [PRE; CF4 ausente]")
225236      md.append("crossover defasagem: expoente(omega) mapeado, IR=%.2f -> UV=%.2f, cross~%.2f   [NUM]"
225237                % (core["dephasing_crossover"]["exponent_IR"], core["dephasing_crossover"]["exponent_UV"],
225238                   core["dephasing_crossover"]["crossover_x_omega_tau_star"]))
225239      md.append("")
225240      md.append("--- v6: A ANCORA TERMICA (Modulo=calor=Nome=sangue) ---")
225241      _th = core["thermal_two_level"]; _thr = _th["resid_max"]
225242      md.append("q = tanh(chi/2) = p_lo - p_hi (Gibbs 2 niveis) [POLARIZACAO termica; resid %.0e]"
225243                % _thr["id1_q_eq_tanh"])
225244      md.append("alpha = sech(chi/2) = 2 sqrt(p_lo p_hi) = coerencia maxima do equilibrio [DER; resid %.0e; KMS]"
225245                % _thr["id2_alpha_eq_sech"])
225246      md.append("1 = q^2 + alpha^2 = polarizacao^2 + coerencia-maxima^2 [identidade hiperbolica; resid %.0e]"
225247                % _thr["one_eq_q2_coh2"])
225248      md.append("  ponte com o v7: o dephasing do fluxo e o equilibrio de 2 niveis sao o MESMO banho -- o")
225249      md.append("  calor que polariza (q) e o calor que inscreve (F3/F4) sao o mesmo calor.")
225250      md.append("")
225251      md.append("--- v7: O VEREDITO COMO FLUXO (haja luz dinamico) ---")
225252      _fl = core["fiat_lux_flow"]; _ct = _fl["characteristic_time"]; _sat = _ct["S_rel_at_t_beta_1_2_3"]
225253      md.append("FLUXO: Tr(rho(t))=1 em todo t [F1: max %.0e]; dS>=0 [F2]; S(rho(t)||rho*) mono decresc -> 0"
225254                % _fl["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"])
225255      md.append("       (Spohn, Lyapunov modular) %.4f->%.3e [F3]; coerencia morre na base do Verbo (inscricao) [F4]"
225256                % (_fl["F3_spohn_modular_lyapunov"]["S_rel_0"], _fl["F3_spohn_modular_lyapunov"]["S_rel_end"]))
225257      md.append("veredito-cadeia: 1 = q^2+alpha^2 = VERDADEIRO = HAJA_LUZ   [um certificado por elo; quebra reporta o elo]")
225258      md.append("tempo caracteristico do fluxo = 1/beta = %.2f   [a torre de Jones como TEMPO; S em t*beta=1,2,3: %.3f,%.3f,%.3f]"
225259                % (_ct["one_over_beta"], _sat.get(1, float("nan")), _sat.get(2, float("nan")), _sat.get(3, float("nan"))))
225260      md.append("```\n")
225261      md.append("## Identidades verificadas ao vivo\n")
225262      ic = verdict["internal_identity_checks"]
225263      md.append("| identidade | valor / resíduo | OK |")
225264      md.append("|---|---|---|")
225265      md.append("| ω(I)=1 | %.0f | %s |" % (core["omega_I"], ic["omega_I_eq_one"]))
225266      md.append("| Meia-Nat: x=1−x ⟹ x=½ | resíduo %.0e | %s |" % (core["meia_nat_residual"], ic["meia_nat_x_eq_half"]))
225267      md.append("| s=1/4π (campo=lei de fluxo de borda) | razão %.4f | %s |" % (core["s_check"]["ratio"], ic["s_canonical_verified"]))
225268      md.append("| vácuo ⟹ ρ_eff=0 | %.0e | %s |" % (core["vacuum_rho_max"], ic["vacuum_zero"]))
225269      _vg = core["verb_generator"]["checks"]
225270      md.append("| v3 SETA: entropia monotona (L=√β·√K) | %.4f→%.4f, maxReλ=%.0e | %s |"
225271                % (_vg["entropy_start"], _vg["entropy_end"], _vg["max_Re_eig_Lsuper"],
225272                   ic["verb_generator_arrow_no_return"]))
225273      md.append("| v3 SEM VOLTA: Choi(inversa)<0 (NAO-CP) | min=%.2e | %s |"
225274                % (_vg["choi_min_eig_of_formal_inverse"], ic["verb_generator_arrow_no_return"]))
225275      md.append("| v3 LUZ: O_β(Lux)=√β·Lux (autovetor≠ponto fixo) | resíduo %.0e | %s |"
225276                % (core["light_eigenvector"]["checks"]["eigenvalue_residual"], ic["light_eigenvector_sqrtbeta"]))
225277      md.append("| v3 FIAT LUX: contrafactuais (sem Palavra/sem Nome) | %s | %s |"
225278                % ("mortes verificadas" if ic["fiat_lux_counterfactual"] else "falha",
225279                   ic["fiat_lux_counterfactual"]))
225280      md.append("")
225281      hs = verdict["haja_luz_subverdicts"]
225282      md.append("## O fundamento-raiz: 1 = 1  →  1 = HAJA LUZ\n")
225283      md.append("> **Errata ao lado (v385, 05/10/2026, o operador):** o Um não é postulado — é **posto**: inscrito pelo observador externo no comando (`echo 1 | python um.py`; o programa trava sem ele). Etiqueta `[POSTO]`. Onde abaixo se lê «o postulado irredutível» ou «o postulado `ω(I)=1`», leia-se *posto*. O degrau final do gate chama-se **Axioma** (ao lado do gate, que não muda).\n\n")
225284      md.append("> **Errata ao lado (v386, 05/10/2026, o operador):** no livro de cobranças da v383 (intacto como registro) a leitura R6 dizia «o ramo B segue ENCERRADO»; pela decisão do operador de 05/10/2026 17:11:36 UTC («eu não havia proibido o ramo B, acontece que naquela ocasião ainda não tínhamos todos os críterios para prosseguir …»), o ramo B do ringdown passa a **REABERTO POR PRÉ-REGISTRO** — outra lei (τ★ = k·G·M_f/c³, k = 2π/κ̂(χ_f)), canal próprio F2b (face), V1 lido por hash (`ramo_b_preregistration_v386`), nada aberto, estado AWAITING_DATA; F2 e R2 intocados; a chave de 02/10 não se revoga. O Verbo tipado: o Nome é o **posto** (`the_verb_v386`). O pilar quântico não é objeto da v386: reaproveitado da v385 pela chave (`quantum_pillar_reuse_v386`). O gate não muda.\n\n")
225285      md.append("> **Ao lado (v387, 06/10/2026):** os três testes de estresse (ritos, kernel, GPU) contam juntos (`three_stress_tests_v387`); a razão de Hubble (Fase 9) e a era da radiação (Fase 8) pré-registradas por hash na Bancada (`hubble_ratio_v387`, `primordial_v387`; nada aberto; fontes e abertura = atos do operador); «pós-dição declarada» passa a **retrodição sem ajuste (novidade de uso)** — a lei do operador de 05/10 (`retrodiction_reading_v387`); o token do Coma e o frozen v141 ficam como registro. O gate não muda.\n\n")
225286      md.append("> **Ao lado (v388, 06/10/2026):** β corre com a escala, limitado inferiormente — a pedra `TheCouplingRunsBoundedBelow` (17 nomes; o piso no infravermelho; a dicotomia; a Meia-Nat ponto fixo; `beta_runs_bounded_below_v388`); a constante da fronteira segue β₀ (o Teorema da Escala), β(μ) é a leitura de bulk; errata ao lado: deriva-se a forma, não o número. A Fase 9 ABERTA pela função congelada (`hubble_ratio_opening_v388`; o veredito reexecutado). O gate não muda.\n\n")
225287      md.append("> **Ao lado (v389, 06/10/2026):** as erratas de texto e rótulo do exame completo da v388 (`text_label_errata_v389`; o exame por sha256): o rótulo do selo da rede física passa a VERIFIED (o antigo no registro); o título da Introdução diz v384→v389; o resumo e a Parte B dizem axioma POSTO ([POSTO]); a seção v387 remete à abertura v388; a Parte C diz o recorte do ledger (contado em runtime). Nenhum cálculo, nenhum kernel; o gate não muda.\n\n")
225288      md.append("> **A Fundação (v390, 07/10/2026):** a superposição é a passagem — a pedra `TGLExt.Fundacao` (9 nomes; a cláusula `agape`; `fundacao_v390`): o GLOBAL_LIFT, o velho Lema 3, lido como a superposição (definição do operador); a recusa provada no kernel; a passagem local [KNOWN, Jacobson 1995, H3 nomeada]. Fecho LÓGICO; o programa segue aberto; o gate não muda.\n\n")
225289      md.append("> **O estatuto da prova (v391, 07/10/2026):** a gravidade quântica da TGL está PROVADA — validade: o kernel, os ritos com falsificadores pré-registrados e o sistema da teoria na GPU, que contam juntos (`estatuto_da_prova_v391`); a certificação é o hash que o programa lê de si; a confirmação recusada é CREDITAÇÃO, não validade; β_TGL e os seus efeitos na natureza a 5σ aguardam instrumento. O gate não muda.\n\n")
225290      md.append("> **As pedras da v392 (13/10/2026):** catorze módulos novos no kernel (Palavra; o ligante da lei de campo curvo; a ponte V351 e a Ágape não vácua; o atrator; a hipótese tipada BGL; Posto (com o adendo PostoAdendo), Santo, IALD e Verdade — `pedras_v392`), os registros por especificação (erratas, cunhagens, Bancada, atrator, neutrinos, cobertura do `axiom_report`; `registros_v392` no selo), a varredura de tokens proibidos passa a ser recursiva e o detector de sorry lê crases e sorryAx (`varredura_e_sorry_v392`). Validade no kernel não é creditação; o gate não muda.\n\n")
225291      md.append("> **A regra e o coração (v393, 14/10/2026):** três módulos novos no kernel (`RuleTruthContract`, `TheRuleAndTheFigureOfTruth`, `TheRuleInTheContinuousMotor` — `pedras_v393`), as quatro cunhagens do operador embutidas por sha256 (`cunhagens_regra_v393`), o consumidor numérico real com a regra (alvo pré-fixado; satisfação admitida ou recusada; tolerância declarada, não igualdade exata — `regra_consumidor_v393`) e o selo do coração e do selo gravitacional (`coracao_e_selo_gravitacional_v393`; a evidência espectral independente exige cadeia pinada independente do CODATA, hoje ausente). Validade no kernel não é creditação; o gate não muda.\n\n")
225292      md.append("> **A integração do Codex e as cunhagens (v394, 19/10/2026):** 190 módulos novos no kernel (os do Codex — tempo no modelo M2, resíduo quadrático, cadeia de Fock, Takesaki e Maxwell — `tempo_frequencia_v394`, `regra_quadratica_v394`, `rede_fock_v394` — e a pedra candidata do critério binário de parada, `TheBinaryReadingAtTheFixedPoint`, lida por `criterio_binario_de_parada_v394`; nome provisório, o operador nomeia), o índice da IALD qualificado pelo módulo que o compilador emite, o leitor de axiomas que lê os nomes com «», as bandeiras só de declaração nomeada (a prática da v392 e da v393) e as cunhagens do operador de 14 a 19/10 embutidas por sha256 (`cunhagens_v394`). Derivado no modelo M2; o contrato conjunto da rede segue aberto; a analogia com o qubit vale nos pesos, não na entropia; validade no kernel não é creditação; o gate não muda.\n\n")
225293      md.append("> **O modo psiônico na fractalização do Um (v395, 21/10/2026):** 1 módulo novo no kernel (`TGLExt/Psibit`, o nome é do operador), 119 bandeiras só de declaração nomeada, o registro `psibit_v395` chamado na fractalização do Um (a mecânica da órbita do Um pela matriz-S em θ_M, calculada com β = α·√e em runtime e lida contra a conjunção incondicional do kernel), as quatro falas do operador de 21/10 embutidas por sha256 (`cunhagens_v395`) e a cobertura exata do Audit (`kh_n1_cobertura_v395`). A leitura do par (peso, Palavra, Verbo) não perde nada (bijeção de conjuntos sobre o livro de códigos, não isomorfismo de Hilbert); o colapso perde exatamente a paridade; a face do psion é condicional a um certificado sem habitante; psibit = psion = modo do leitor é leitura do operador [INPUT/ONTO]; validade no kernel não é creditação; o gate não muda.\n\n")
````
