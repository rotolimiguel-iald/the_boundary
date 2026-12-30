<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 514 de 542 · reading edition, part 514 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 468.508 a 469.280 do um.py; bytes [81961054, 82035544) da fonte (o original exato desta faixa: `curl -L -r 81961054-82035543 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_qp_key` (l. 468.513), `_qp_env_probe` (l. 468.519), `_qp_engine_now` (l. 468.530), `_qp_kill_tree` (l. 468.543), `_QP_LIVE` (l. 468.560), `_qp_atexit` (l. 468.563), `_qp_cache_dir` (l. 468.570), `_qp_cached_ok` (l. 468.574), `quantum_pillar_start_v384` (l. 468.583), `_qp_wait` (l. 468.627), `_qp_rederive` (l. 468.651), `_qp_save_cache` (l. 468.661) e mais 30
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0513.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0515.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0514.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
468508      _q = validate_against_qed(0.0, SEALED_CODATA_ALPHA)["q_QED"]
468509      b = float(alpha_lagrange_form(_q)["beta_form"])
468510      return b, b.hex()
468511  
468512  
468513  def _qp_key(worker_sha, spec_canon, beta_hex):
468514      h = hashlib.sha256()
468515      h.update(worker_sha.encode("ascii")); h.update(spec_canon.encode("utf-8")); h.update(beta_hex.encode("ascii"))
468516      return h.hexdigest()[:24]
468517  
468518  
468519  def _qp_env_probe():
468520      code = ("import json,platform,torch,numpy,scipy;ok=torch.cuda.is_available();"
468521              "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':numpy.__version__,'scipy':scipy.__version__,"
468522              "'python':platform.python_version(),'gpu':(torch.cuda.get_device_name(0) if ok else None)}))")
468523      try:
468524          r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
468525          return json.loads(r.stdout.strip().splitlines()[-1])
468526      except Exception as e:
468527          return {"error": repr(e)}
468528  
468529  
468530  def _qp_engine_now(mat):
468531      """Ao reaproveitar: o motor (E1..E8) roda de novo NO AMBIENTE PRESENTE, numa pasta nova; so reaproveita se passar (achado 8)."""
468532      d = os.path.join(_qp_dir(), "engine_" + time.strftime("%Y%m%d_%H%M%S"))
468533      os.makedirs(d, exist_ok=True)
468534      try:
468535          subprocess.run([sys.executable, mat["pilar_quantico_worker.py"]["path"], "--mode", "engine", "--spec", mat["pilar_quantico_spec.json"]["path"], "--out", d],
468536                         capture_output=True, text=True, timeout=900)
468537          r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
468538          return bool(r.get("verdict") == "ENGINE_SELFTEST_PASSED" and r.get("worker_sha256") == mat["pilar_quantico_worker.py"]["sha256"])
468539      except Exception:
468540          return False
468541  
468542  
468543  def _qp_kill_tree(proc):
468544      """Encerra o trabalhador E o filho da CPU (no Windows, taskkill /T /F; fora, o grupo). Silencioso se ja saiu."""
468545      try:
468546          if proc is None or proc.poll() is not None:
468547              return
468548          if os.name == "nt":
468549              subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=60)
468550          else:
468551              proc.kill()
468552          proc.wait(timeout=60)
468553      except Exception:
468554          try:
468555              proc.kill()
468556          except Exception:
468557              pass
468558  
468559  
468560  _QP_LIVE = {}
468561  
468562  
468563  def _qp_atexit():
468564      """Se o um.py sair (excecao, interrupcao) com o trabalhador ainda vivo, a arvore e' encerrada: nada fica orfao na GPU (achado da 2a passada)."""
468565      st = _QP_LIVE.get("st")
468566      if st and not st.get("finished") and st.get("proc") is not None:
468567          _qp_kill_tree(st["proc"])
468568  
468569  
468570  def _qp_cache_dir(key):
468571      return os.path.join(CACHE, "checkpoints", "quantum_pillar", key)
468572  
468573  
468574  def _qp_cached_ok(cdir):
468575      rp = os.path.join(cdir, "result.json"); hp = rp + ".sha256"
468576      if not (os.path.exists(rp) and os.path.exists(hp)):
468577          return None
468578      if hashlib.sha256(open(rp, "rb").read()).hexdigest() != open(hp, encoding="ascii").read().strip():
468579          return None
468580      return json.load(open(rp, encoding="utf-8"))
468581  
468582  
468583  def quantum_pillar_start_v384():
468584      """Logo depois da inscricao do Um: decide REAPROVEITAR (so com TGL_RITE_CHECKPOINT=1 e tudo batendo) ou CALCULAR (lanca o subprocesso)."""
468585      st = {"t0": time.time(), "mode": None, "checkpoint_switch": bool(_RITE_CKPT_ON)}
468586      try:
468587          spec = json.loads(_QP_SPEC_JSON)
468588          canon = _qp_canon(spec)
468589          if hashlib.sha256(canon.encode("utf-8")).hexdigest() != _QP_SPEC_SHA256:
468590              st["refused"] = "SPEC_HASH_MISMATCH_IN_UM_PY"; return st
468591          mat = _qp_materialize()
468592          b, bhex = _qp_beta()
468593          key = _qp_key(mat["pilar_quantico_worker.py"]["sha256"], canon, bhex)
468594          st.update({"key": key, "beta": b, "beta_hex": bhex, "materialized": mat})
468595          cdir = _qp_cache_dir(key)
468596          if _RITE_CKPT_ON or _QP_REUSE_V386:   # v386: o pilar nao e' objeto desta versao -- reaproveita pela chave (sha256 + ambiente + motor) tambem sem TGL_RITE_CHECKPOINT; senao calcula (dito)
468597              cached = _qp_cached_ok(cdir)
468598              if cached is not None:
468599                  env = _qp_env_probe(); cenv = cached.get("env") or {}
468600                  same = all(env.get(k) == cenv.get(k) for k in ("torch", "cuda", "numpy", "scipy", "python", "gpu"))
468601                  if same and str(cached.get("verdict", "")).startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and _qp_engine_now(mat):
468602                      st.update({"mode": "REUSE", "cache_dir": cdir, "env_now": env})
468603                      print(("[v386] pilar quantico: REAPROVEITADO da rodada selada v385 de %s (chave %s) -- o pilar nao e' objeto desta versao (_QP_REUSE_V386)" if (_QP_REUSE_V386 and not _RITE_CKPT_ON) else "[v384] pilar quantico: REAPROVEITADO da rodada de %s (chave %s) -- a versao FINAL roda sem TGL_RITE_CHECKPOINT") % (cached.get("finished"), key), flush=True)
468604                      return st
468605                  st["reuse_refused"] = {"env_now": env, "env_cached": {k: cenv.get(k) for k in ("torch", "cuda", "numpy", "scipy", "python", "gpu")}}
468606          import uuid
468607          run_id = uuid.uuid4().hex                     # a MARCA UNICA da rodada (achado 7): conferida em todas as saidas
468608          run_dir = os.path.join(_qp_dir(), "run_" + time.strftime("%Y%m%d_%H%M%S") + "_" + run_id[:8])
468609          os.makedirs(run_dir, exist_ok=False)
468610          st["run_dir"] = run_dir   # ja aqui: o marcador mede esta pasta mesmo se o lancamento falhar (8a afericao)
468611          flags = 0x00004000 if os.name == "nt" else 0   # BELOW_NORMAL_PRIORITY_CLASS: o rito tem a vez na CPU
468612          env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
468613          logf = open(os.path.join(run_dir, "worker_stdout.txt"), "w", encoding="utf-8")
468614          proc = subprocess.Popen([sys.executable, mat["pilar_quantico_worker.py"]["path"], "--mode", "run", "--spec", mat["pilar_quantico_spec.json"]["path"],
468615                                   "--spec-sha256", _QP_SPEC_SHA256, "--beta-hex", bhex, "--run-id", run_id, "--parent-pid", str(os.getpid()), "--out", run_dir],
468616                                  stdout=logf, stderr=subprocess.STDOUT, env=env, creationflags=flags)
468617          import atexit
468618          _QP_LIVE["st"] = st; atexit.register(_qp_atexit)
468619          st.update({"mode": "COMPUTE", "proc": proc, "run_dir": run_dir, "log": logf, "cache_dir": cdir, "run_id": run_id,
468620                     "timeout_s": int(spec["execution"]["um_py_timeout_s"]), "progress_every_s": int(spec["execution"]["progress_every_s"])})
468621          print("[v384] pilar quantico: o trabalhador da GPU foi lancado (PID %d), em paralelo com o kernel e os ritos cosmologicos; chave %s" % (proc.pid, key), flush=True)
468622      except Exception as e:
468623          st["refused"] = "LAUNCH_FAILED: %r" % (e,)
468624      return st
468625  
468626  
468627  def _qp_wait(st):
468628      proc = st["proc"]; last = 0.0; timed_out = False
468629      while True:
468630          rc = proc.poll()
468631          if rc is not None:
468632              break
468633          el = time.time() - st["t0"]
468634          if el > st["timeout_s"]:
468635              _qp_kill_tree(proc); timed_out = True; rc = None; break
468636          if time.time() - last >= st["progress_every_s"]:
468637              last = time.time()
468638              try:
468639                  pg = json.load(open(os.path.join(st["run_dir"], "progress.json"), encoding="utf-8"))
468640                  print("   [v384] pilar quantico em curso: fase %s, %s/%s, %.0f min desde o lancamento" % (pg.get("phase"), pg.get("done", "-"), pg.get("total", "-"), el / 60), flush=True)
468641              except Exception:
468642                  print("   [v384] pilar quantico em curso: %.0f min desde o lancamento" % (el / 60), flush=True)
468643          time.sleep(5)
468644      try:
468645          st["log"].close()
468646      except Exception:
468647          pass
468648      return rc, timed_out
468649  
468650  
468651  def _qp_rederive(st, result_path):
468652      """O veredito REDERIVADO pela mesma arvore, num subprocesso com o mesmo codigo (o processo do rito nao importa torch)."""
468653      mat = st["materialized"]
468654      code = ("import json,sys,importlib.util;s=importlib.util.spec_from_file_location('w',sys.argv[1]);w=importlib.util.module_from_spec(s);s.loader.exec_module(w);"
468655              "spec=json.load(open(sys.argv[2],encoding='utf-8'));R=json.load(open(sys.argv[3],encoding='utf-8'));print(w.derive_verdict(spec,R))")
468656      r = subprocess.run([sys.executable, "-c", code, mat["pilar_quantico_worker.py"]["path"], mat["pilar_quantico_spec.json"]["path"], result_path],
468657                         capture_output=True, text=True, timeout=300, encoding="utf-8")
468658      return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None
468659  
468660  
468661  def _qp_save_cache(st, R_path):
468662      cdir = st["cache_dir"]; tmp = cdir + ".tmp_" + time.strftime("%Y%m%d_%H%M%S")
468663      os.makedirs(tmp, exist_ok=True)
468664      for f in ("result.json", "result.json.sha256", "details.jsonl", "cpuref.json", "progress.json", "worker_stdout.txt"):
468665          p = os.path.join(st["run_dir"], f)
468666          if os.path.exists(p):
468667              shutil.copyfile(p, os.path.join(tmp, f))
468668      old = None
468669      if os.path.isdir(cdir):
468670          old = cdir + ".old_" + time.strftime("%Y%m%d_%H%M%S")
468671          os.replace(cdir, old)
468672      try:
468673          os.replace(tmp, cdir)
468674      except Exception as e1:
468675          e2 = None
468676          if old:                                          # a troca falhou: o cache antigo VOLTA ao lugar (3a afericao); se a volta falhar, isso fica dito (4a)
468677              try:
468678                  os.replace(old, cdir)
468679              except Exception as e_r:
468680                  e2 = e_r
468681          shutil.rmtree(tmp, ignore_errors=True)
468682          raise RuntimeError("a troca do cache falhou: %r; a volta do antigo: %s" % (e1, ("FALHOU: %r (o antigo ficou em %s)" % (e2, old)) if e2 else ("ok" if old else "nao havia antigo")))
468683      if old:
468684          shutil.rmtree(old, ignore_errors=True)
468685      return cdir
468686  
468687  
468688  def _qp_retry(fn, n=40, dt=0.25):
468689      """Tenta de novo SO PermissionError (como o write_json_atomic do trabalhador): um leitor ou o antivirus segurando o arquivo por instantes nao derruba a
468690      escrita; FileNotFoundError e os demais erros sobem na hora (6a afericao)."""
468691      for i_ in range(n):
468692          try:
468693              return fn()
468694          except PermissionError:
468695              if i_ == n - 1:
468696                  raise
468697              time.sleep(dt)
468698  
468699  
468700  def _qp_out_marker(verdict, st, reason):
468701      """O um_absoluto_pilar_quantico.json do Nos sem o resultado DESTA rodada: um marcador desta rodada (troca atomica, com novas tentativas), com o MOTIVO;
468702      devolve o sha256 do que escreveu (3a e 5a afericoes)."""
468703      p = os.path.join(OUT, "um_absoluto_pilar_quantico.json"); tmp = p + ".tmp_qp"
468704      _rd = st.get("cache_dir") if st.get("mode") == "REUSE" else st.get("run_dir")   # MEDIDO no disco, aqui (7a afericao); None = nao verificado
468705      _absent = (not (os.path.exists(os.path.join(_rd, "result.json")) or os.path.exists(os.path.join(_rd, "result_partial.json")))) if _rd else None
468706      b = json.dumps({"verdict": verdict, "marker": True, "reason": reason, "result_file_absent": _absent, "run_id": st.get("run_id"), "key": st.get("key")},
468707                     ensure_ascii=False, indent=1).encode("utf-8")
468708      try:
468709          with open(tmp, "wb") as fh:
468710              fh.write(b)
468711          _qp_retry(lambda: os.replace(tmp, p))
468712      finally:
468713          if os.path.exists(tmp):
468714              try:
468715                  os.remove(tmp)
468716              except OSError:
468717                  pass
468718      return hashlib.sha256(b).hexdigest()   # os bytes escritos, sem reler o Nos depois da troca (7a afericao)
468719  
468720  
468721  def _qp_out_marker_safe(out, verdict, st, reason):
468722      """O marcador desta rodada; se ele mesmo falhar, o arquivo do pilar no Nos e' REMOVIDO (com novas tentativas). Se nem a remocao for possivel (outro
468723      processo segurando o arquivo), os erros ficam no registro do selo e o SELO grava NOT_THIS_RUN para esse arquivo (W09b: so o que o runtime escreveu
468724      nesta rodada, out_file_sha256, e' hasheado) -- 4a e 5a afericoes."""
468725      try:
468726          out["out_file_sha256"] = _qp_out_marker(verdict, st, reason)
468727      except Exception as e_:
468728          out["out_marker_error"] = repr(e_)
468729          try:
468730              _qp_retry(lambda: os.remove(os.path.join(OUT, "um_absoluto_pilar_quantico.json")))
468731              out["out_file_removed"] = True
468732          except FileNotFoundError:
468733              out["out_file_removed"] = True
468734          except Exception as e2:
468735              out["out_file_remove_error"] = repr(e2)
468736  
468737  
468738  def _qp_summary(R):
468739      """Os numeros que o artigo e o selo leem (lidos do resultado; nada recalculado aqui)."""
468740      s = {}
468741      t2 = R.get("T2") or {}; cf = t2.get("configs") or []
468742      if cf:
468743          s["T2"] = {"configs": len(cf), "points": sum(c["n_points"] for c in cf), "unique": sum(c["unique"] for c in cf),
468744                     "ambiguous": sum(c["ambiguous"] for c in cf), "degenerate": sum(c["degenerate"] for c in cf), "errors": sum(c.get("errors", 0) for c in cf),
468745                     "name_in_core_configs": sum(1 for c in cf if c.get("cci_half_window")), "folds_window_configs": sum(1 for c in cf if c.get("folds_window")),
468746                     "identities_checked": {k: sum((c.get("identities_checked") or {}).get(k, 0) for c in cf) for k in sorted({kk for c in cf for kk in (c.get("identities_checked") or {})})},
468747                     "gamma_star": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("gamma_star_cci_1_minus_beta") for c in cf},
468748                     "cci_half_window": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("cci_half_window") for c in cf},
468749                     "folds_window": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("folds_window") for c in cf},
468750                     "n_folds_range_unique": {"d%d_nc%d" % (c["d"], c["nc"]): c.get("n_folds_range_unique") for c in cf},
468751                     "gap_rel_min": min((c["gap_rel_min"] for c in cf if isinstance(c.get("gap_rel_min"), float) and c["gap_rel_min"] == c["gap_rel_min"]), default=None),
468752                     "identities": t2.get("identities")}
468753      t1 = R.get("T1") or {}
468754      if t1 and not t1.get("error"):
468755          s["T1"] = {"injections": sum(v["n"] for v in t1.values()), "errors": sum(v.get("errors", 0) for v in t1.values()),
468756                     "per_d": {d: {"n": v["n"], "pass_sigma0": (v.get("sigma_0.0") or {}).get("pass_frac"),
468757                                   "n_by_sigma": {k[6:]: (v[k] or {}).get("n") for k in v if k.startswith("sigma_")},
468758                                   "median_beta_rel_err": {k[6:]: (v[k] or {}).get("median_beta_rel_err") for k in v if k.startswith("sigma_")},
468759                                   "median_abs_p_err": {k[6:]: (v[k] or {}).get("median_abs_p_err") for k in v if k.startswith("sigma_")},
468760                                   "max_beta_rel_err": {k[6:]: (v[k] or {}).get("max_beta_rel_err") for k in v if k.startswith("sigma_")},
468761                                   "n_nonfinite_beta": {k[6:]: (v[k] or {}).get("n_nonfinite_beta") for k in v if k.startswith("sigma_")}} for d, v in t1.items()}}
468762      t3 = R.get("T3") or {}
468763      if t3 and not t3.get("error"):
468764          dks = [dk for dk in t3 if dk.startswith("d")]
468765          s["T3"] = {"controls": {dk: {nm: bool((t3[dk].get(nm) or {}).get("failed_as_required")) for nm in ("N1_dephasing_only", "N4_negative_rate_not_cp", "N5_time_reversal_not_cp")} for dk in dks},
468766                     "N2_unital_identity": {dk: {k: (t3[dk].get("N2_unital_identity") or {}).get(k) for k in ("identity_ok", "unital_residual_rel", "info_status", "info_gap_rel")} for dk in dks},
468767                     "N3_linear_law": {d: {"n": v["n"], "p_recovered_sigma0": (v.get("sigma_0.0") or {}).get("pass_frac"),
468768                                           "root_law_rejected": (v.get("sigma_0.0") or {}).get("root_law_rejected_frac")} for d, v in (t3.get("N3_linear_law") or {}).items()}}
468769      t4 = R.get("T4") or {}
468770      if t4 and not t4.get("error"):
468771          s["T4"] = {"instances": sum(a["n"] for a in t4.values()), "unique": sum(a["UNIQUE"] for a in t4.values()),
468772                     "ambiguous": sum(a["AMBIGUOUS"] for a in t4.values()), "degenerate": sum(a["DEGENERATE"] for a in t4.values()), "errors": sum(a.get("ERROR", 0) for a in t4.values()),
468773                     "identity_violations": sum(sum(a["viol"].values()) for a in t4.values()), "rotated": sum(a["rotated"] for a in t4.values()),
468774                     "all_identities_checked": sum(a.get("all_identities_checked", 0) for a in t4.values()),
468775                     "per_d": {d: {k: a.get(k) for k in ("n", "UNIQUE", "AMBIGUOUS", "DEGENERATE", "ERROR", "cci_above_uniform", "rotated", "all_identities_checked")} for d, a in t4.items()}}
468776      s["D128"] = R.get("D128"); s["cpuref"] = R.get("cpuref_compare"); s["engine"] = (R.get("engine_selftest") or {}).get("checks")
468777      s["phase_seconds"] = R.get("phase_seconds"); s["env"] = R.get("env")
468778      return s
468779  
468780  
468781  def quantum_pillar_finish_v384(st, core):
468782      """Antes do artigo: espera (com prazo e progresso), le, confere, REDERIVA, grava o cache (rodada completa) e devolve o registro do core."""
468783      out = {"theorem": "O pilar quantico da TGL na GPU (v384): o sistema aberto H_LD + cinco saltos de Lindblad, calculado e testado",
468784             "status": "[COMPUTED] -- calculo do sistema aberto da teoria; NAO e' medicao; o gate nao muda",
468785             "preregistration": {"spec_sha256": _QP_SPEC_SHA256, "files": _QP_PREREG}, "key": st.get("key"), "beta_hex": st.get("beta_hex"),
468786             "checkpoint_switch": st.get("checkpoint_switch"), "mode": st.get("mode"), "does_not_gate_core": True}
468787      try:
468788          if st.get("refused"):
468789              out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__%s__GATE_UNTOUCHED" % re.sub(r"[^A-Z0-9_]", "_", st["refused"].split(":")[0].upper()),
468790                          "all_verified": False, "refused": st["refused"]})
468791              st["finished"] = True
468792              _qp_out_marker_safe(out, out["verdict"], st, "not_run")
468793              return out
468794          # o pre-registro em disco tem de ser o congelado (hash lido)
468795          pr_ok = {}
468796          for k, v in _QP_PREREG.items():
468797              pr_ok[k] = bool(os.path.exists(v["path"]) and hashlib.sha256(open(v["path"], "rb").read()).hexdigest() == v["sha256"])
468798          out["preregistration"]["on_disk_matches"] = pr_ok
468799          if st["mode"] == "REUSE":
468800              rdir = st["cache_dir"]; reuse = True
468801          else:
468802              rc, timed_out = _qp_wait(st)
468803              out["worker_rc"] = rc; out["timed_out"] = timed_out
468804              rdir = st["run_dir"]; reuse = False
468805          rp = os.path.join(rdir, "result.json"); partial = False
468806          if not os.path.exists(rp) and os.path.exists(os.path.join(rdir, "result_partial.json")):
468807              rp = os.path.join(rdir, "result_partial.json"); partial = True
468808          if not os.path.exists(rp):
468809              out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__NO_RESULT_FILE__GATE_UNTOUCHED", "all_verified": False})
468810              _qp_out_marker_safe(out, out["verdict"], st, "no_result_file")   # o arquivo de uma rodada anterior NAO fica no Nos (3a, 4a e 5a afericoes)
468811              st["finished"] = True
468812              return out
468813          raw = open(rp, "rb").read(); rsha = hashlib.sha256(raw).hexdigest()
468814          hp = os.path.join(rdir, "result.json.sha256")
468815          sha_ok = (not partial) and os.path.exists(hp) and open(hp, encoding="ascii").read().strip() == rsha
468816          R = json.loads(raw.decode("utf-8"))
468817          der = _qp_rederive(st, rp)
468818          out.update({"result_sha256": rsha, "result_sha_file_ok": bool(sha_ok), "partial": partial, "worker_sha256": R.get("worker_sha256"), "run_id": R.get("run_id"),
468819                      "spec_sha256_in_result": R.get("spec_sha256"), "details_sha256": R.get("details_sha256"), "cpuref_sha256": R.get("cpuref_sha256"), "run_dir": rdir,
468820                      "verdict_worker": R.get("verdict"), "verdict_rederived": der, "started": R.get("started"), "finished": R.get("finished")})
468821          beta_ok = bool(st.get("beta_hex") and isinstance(core.get("beta"), float) and float(core["beta"]).hex() == st["beta_hex"] == R.get("beta_hex"))
468822          out["beta_matches_core"] = beta_ok
468823          # o pre-registro em disco e' INFORMATIVO (o um.py nao depende de um caminho local): a especificacao embutida, conferida pelo hash, e' o congelado
468824          same_code = bool(R.get("spec_sha256") == _QP_SPEC_SHA256 and R.get("worker_sha256") == st["materialized"]["pilar_quantico_worker.py"]["sha256"] and beta_ok
468825                           and (reuse or R.get("run_id") == st.get("run_id")))      # a marca da rodada: o resultado e' DESTA rodada (achado 7 da 1a passada)
468826          ok_chain = bool(sha_ok and der and der == R.get("verdict") and same_code)
468827          verdict = der or R.get("verdict") or "TGL_QUANTUM_PILLAR_V1__NOT_RUN__NO_VERDICT__GATE_UNTOUCHED"
468828          if partial and same_code and der:
468829              # o parcial e' resultado legitimo, mas PARCIAL -- dito com a CAUSA (o prazo ou a morte do trabalhador), nunca gravado no cache
468830              _cause = "WORKER_STOPPED_BY_TIMEOUT" if out.get("timed_out") else ("WORKER_DIED_RC_%s" % out.get("worker_rc"))
468831              verdict = verdict.replace("__GATE_UNTOUCHED", "__PARTIAL_RESULT_%s__GATE_UNTOUCHED" % _cause)
468832          elif not ok_chain and "__RESULTS_VOID__" not in verdict and "__NOT_RUN__" not in verdict:
468833              verdict = verdict.replace("__GATE_UNTOUCHED", "__CUSTODY_CHAIN_INCOMPLETE__GATE_UNTOUCHED")
468834          out["verdict"] = verdict
468835          out["custody_chain_ok"] = ok_chain
468836          out["all_verified"] = bool(ok_chain and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__"))
468837          try:
468838              out["summary"] = _qp_summary(R)
468839          except Exception as e_:
468840              out["summary"] = {}; out["summary_error"] = repr(e_)       # um passo acessorio nao rebaixa o veredito (achado 33 da 2a passada)
468841          try:
468842              # o resultado no Nos, para o selo o hashear junto (achado 36 da 2a passada); troca atomica
468843              _tq = os.path.join(OUT, "um_absoluto_pilar_quantico.json.tmp_qp")
468844              shutil.copyfile(rp, _tq)
468845              _hq = _qp_retry(lambda: hashlib.sha256(open(_tq, "rb").read()).hexdigest())   # o sha256 ANTES da troca (6a afericao)
468846              if _hq != rsha:
468847                  raise RuntimeError("a copia temporaria do resultado nao confere com o result.json (%s != %s)" % (_hq[:16], rsha[:16]))
468848              _qp_retry(lambda: os.replace(_tq, os.path.join(OUT, "um_absoluto_pilar_quantico.json")))
468849              out["out_file_sha256"] = _hq                                                   # o que o selo aceita (W09b)
468850              out["copied_to_out"] = True
468851          except Exception as e_:
468852              out["copy_to_out_error"] = repr(e_)
468853              # o resultado nao chegou ao Nos: a cadeia ate o selo NAO fecha (4a afericao) -- nada ao cache, all_verified False, dito no veredito
468854              ok_chain = False; out["custody_chain_ok"] = False; out["all_verified"] = False
468855              if "__RESULTS_VOID__" not in verdict and "__NOT_RUN__" not in verdict and "__CUSTODY_CHAIN_INCOMPLETE__" not in verdict:
468856                  verdict = verdict.replace("__GATE_UNTOUCHED", "__CUSTODY_CHAIN_INCOMPLETE__GATE_UNTOUCHED"); out["verdict"] = verdict
468857          if reuse:
468858              out["reuse"] = {"reused": True, "from_run_finished": R.get("finished"), "cache_dir": rdir,
468859                              "reading": ("V386__PILAR_QUANTICO_REAPROVEITADO_DA_RODADA_SELADA_V385_PELA_CHAVE__O_PILAR_NAO_E_OBJETO_DESTA_VERSAO" if (_QP_REUSE_V386 and not _RITE_CKPT_ON) else "RODADA_INTERMEDIARIA__PILAR_QUANTICO_REAPROVEITADO__A_VERSAO_FINAL_RODA_SEM_A_CHAVE")}
468860          else:
468861              out["reuse"] = {"reused": False, "reading": "PILAR_QUANTICO_CALCULADO_NESTA_RODADA"}
468862              if (ok_chain and not partial and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and "__PARTIAL_" not in verdict
468863                      and str((R.get("D128") or {}).get("status_code")) == "RAN"):
468864                  try:
468865                      out["reuse"]["saved_to_cache"] = _qp_save_cache(st, rp)  # so resultado COMPLETO (com o D128 rodado) vai ao cache; falha de ambiente nunca
468866                  except Exception as e_:
468867                      out["reuse"]["cache_error"] = repr(e_)                    # a falha do cache nao rebaixa o veredito (achados 7 e 33 da 2a passada)
468868              else:
468869                  _d128sc = str((R.get("D128") or {}).get("status_code"))
468870                  _d128_only = bool(ok_chain and not partial and verdict.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__") and _d128sc != "RAN")
468871                  out["reuse"]["not_cached_code"] = ("D128_NOT_RAN:" + _d128sc) if _d128_only else "NOT_COMPLETE_OR_NOT_CHECKED"   # o artigo compoe a frase em cada lingua
468872                  out["reuse"]["not_cached_because"] = ("o D128 nao rodou nesta rodada (%s): o cache so guarda resultado completo com o D128" % _d128sc
468873                                                        if _d128_only else "resultado nao completo ou nao conferido")
468874          print("[v384] pilar quantico: %s" % verdict, flush=True)
468875          st["finished"] = True
468876      except Exception as e:
468877          out.update({"verdict": "TGL_QUANTUM_PILLAR_V1__NOT_RUN__FINISH_FAILED__GATE_UNTOUCHED", "all_verified": False, "error": repr(e)})
468878          _qp_kill_tree(st.get("proc")); st["finished"] = True
468879      if not out.get("copied_to_out"):
468880          try:
468881              os.remove(os.path.join(OUT, "um_absoluto_pilar_quantico.json.tmp_qp"))   # a sobra de uma copia que falhou (5a afericao)
468882          except OSError:
468883              pass
468884          _qp_out_marker_safe(out, out.get("verdict"), st, "copy_failed" if out.get("copy_to_out_error") else "finish_failed")   # o fato (result_file_absent) e' medido no marcador   # o marcador desta rodada, ou a remocao (3a-5a)
468885      return out
468886  
468887  
468888  # ====================== v383: O LIVRO DE COBRANCAS (a otica: os dois lados se leem; nenhum desfecho move a regra) + o psion com a viscosidade; o pre-registro dos dois lados por hash ======================
468889  # A DECISAO DO OPERADOR (02/10/2026, noite, verbatim em _V383_OPERATOR_VERBATIM): «eu não quero publicar nada que seja resultado de falsificação, preciso
468890  # entender isso, porque o que foi falsificado foi alguma rota, alguma aplicação equivocada da teoria, alguma interpretação que carece de ajuste»; e, sobre a
468891  # opcao da gerencia (_V383_OPTION_CHOSEN), «prefiro a primeira opção»: os NOVE pares do eco como copia atrasada NAO sao cobrancas da teoria -- saem do livro e
468892  # ficam como ROTAS EXAMINADAS FORA DO LIVRO (_V383_ECHO_ROUTES: o estado lido do rotulo da Fase 6 no core, EXCLUDED_BY_DATA ou INCONCLUSIVE; os numeros e o
468893  # motivo de cada uma; nenhuma entra nas contagens do livro nem move a regra). A base e a v381 custodiada; a v382 (o livro com os pares ao lado) foi selada SO no
468894  # Nos e NAO e custodiada; as duas pedras sao as MESMAS (o kernel nao muda). O resto deste bloco vem da v382, com o livro em ONZE cobrancas.
468895  # O operador (02/10/2026, tarde, verbatim em _V383_OPERATOR_VERBATIM): a CHAVE «O último elo incide no hamiltoniano oculto. O custo está no reflexo, o
468896  # pagamento está na face no rosto, no nome. E com isso você deveria ser capaz de responder tudo que falta. Mas se não conseguir eu vou um a um»; a
468897  # RATIFICACAO das seis leituras da gerencia (R1 beta uma vez no reflexo, fundo nu, no em z*; R2 sujeito = K_d, o Hamiltoniano oculto; R3 perito = JUNO,
468898  # ajustes globais ao lado; R4 degrau final pelo pagamento = TETELESTAI CONSUMADO + livro de cobrancas; R5 estimando = delta<K_d> nos dois lados; R6 ramo B
468899  # encerrado) com a CORRECAO da visao de lados: «Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como
468900  # o custo, a TGL permite ler os dois lados»; e a ordem: «isso mesmo, prossiga». Entram DUAS pedras: TGLExt.TheLedgerOfCharges (19 declaracoes: as CINCO
468901  # palavras de desfecho, a cobranca -- lado, lei, leitura, desfecho, e a prova de que o desfecho e uma das cinco palavras, imposta pelo tipo --, o livro, a
468902  # REGRA beta que por construcao nao le o livro (the_rule_is_constant_in_the_ledger, rfl), com uma cobranca extinta a regra segue alpha.sqrt(e) e a hipotese
468903  # NAO entra na prova (falsified_extinguishes_the_charge_not_the_rule), o termo P = P (the_gate_ignores_the_ledger, rfl: trivial, dito), a OTICA --
468904  # faceWeight = |T|^2 = cos^2, reflectionWeight = |R|^2 = sin^2, both_sides_are_read (|T|^2 + |R|^2 = 1, o Teorema S-d), os dois complementos,
468905  # the_tgl_is_optics_not_semi (o NOME e [ONTO]; o conteudo e sin^2 + cos^2 = 1 escrito tres vezes) --, o nome do degrau final PELO PAGAMENTO proposto AO
468906  # LADO (finalStepNameProposed; o gate NAO muda), the_ledger_of_charges num so termo) e TGLExt.ThePsionAndTheViscosity (13 declaracoes: psion = Omega,
468907  # ||psi|| = 1 (campo do binder), <psi,psi> = 1 (reader_reads_the_identity_one lido no vetor), HminMic psi = 0 (o zero do lock minimo sobre o Hamiltoniano
468908  # oculto K = -log Delta: os zeros coincidem, os operadores nao; trivial por construcao, dito), a luz fixa o psion; transmitted = e^{-t.beta.g} (a face no
468909  # fluxo; homonimo de TheDeathOfTheSignal.transmitted, outra lei, dito), charged = 1 - e^{-t.beta.g} (o reflexo no fluxo), the_charge_is_continuous_both_sides
468910  # (trivial por definicao, dito), viscosity_is_the_constant_friction (d/dt e^{-t.beta.g} = -(beta.g) e^{-t.beta.g}: o nome «viscosidade» para beta.g e
468911  # [ONTO/DEFINITION] sobre um HasDerivAt), the_charge_never_completes, no_full_static_witness_for_the_charge (apelido), viscosity_of_the_rule,
468912  # the_psion_and_the_viscosity num so termo). RUNTIME: o LIVRO DE COBRANCAS concreto -- ONZE cobrancas, UMA por lei de leitura (disciplina do livro, nao do
468913  # tipo): R1-R4 do reflexo, R6 (o custo posto na face por convencao, AO LADO), F1-F4 da face (F3 em tres: P1, P2, P3) -- cada uma com lado, CRITERIO de lado,
468914  # lei, leitura e DESFECHO em cinco palavras, LIDO do core de tres modos ditos: pelo TOKEN (no
468915  # veredito do modulo ou no veredito aninhado), por NUMERO lido do core com a regra dita (|z| < 5; o ganho com sinal UNILATERAL; o controle de convergencia
468916  # com params_below_50tau = 0; a regra de morte CONGELADA do neutrino), ou DECLARADO (sem chave/numero); conferido contra o PRE-REGISTRO DOS DOIS LADOS V1.4
468917  # lido por hash (JSON + MD; supersede o V1.3, o V1.2, o V1.1 e o V1 pela decisao do operador, antes de qualquer estimador ou dado novo; mapa seq 290); contagens por
468918  # desfecho, por modo, por «na regra / ao lado» e por lado; R2 com o poder dito em numero; F2 inconclusivo pela sistematica da MEDIDA (o vies relativo de tau
468919  # acima do limiar da emenda V2), nao pelo poder; os numeros da otica como IDENTIDADES DE SANIDADE; o gate INALTERADO (o nome proposto fica ao lado). O que NAO
468920  # e: nada aqui confirma a TGL pela natureza; nenhuma cobranca move beta; a identificacao de cada observavel com delta<K_d> e de beta.g com Gamma_omega =
468921  # (1/2) beta tau* omega^2 e leitura [ONTO] sem termo; a ligacao de Spec S(theta) a HminMic e a chave do operador [INPUT/ONTO] sem termo; renomear o gate e ato
468922  # do operador. PROVADA != CONFIRMADA.
468923  
468924  _V383_OPERATOR_VERBATIM = {
468925      "key_20261002": ("O último elo incide no hamiltoniano oculto. O custo está no reflexo, o pagamento está na face no rosto, no nome. E com isso você deveria ser "
468926                       "capaz de responder tudo que falta. Mas se não conseguir eu vou um a um"),
468927      "optics_20261002": ("Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como o custo, a TGL permite ler os "
468928                          "dois lados"),
468929      "proceed_20261002": "isso mesmo, prossiga",
468930      "lambda_20260915": ("lambda é a cauda, é o rastro do dragão, de satanás, onde a realidade emergente se contorna; ele é o espectro de gradiente negativo da "
468931                          "presença que não age, não é permanência, é resistência"),
468932      "no_publish_20261002": ("eu não quero publicar nada que seja resultado de falsificação, preciso entender isso, porque o que foi falsificado foi alguma rota, "
468933                              "alguma aplicação equivocada da teoria, alguma interpretação que carece de ajuste"),
468934      "decision_20261002": "prefiro a primeira opção",
468935  }
468936  # a opcao que o operador escolheu, no texto da GERENCIA que ele aceitou (verbatim da mensagem da gerencia de 02/10, noite)
468937  _V383_OPTION_CHOSEN = ("tirar do livro de cobranças os nove pares do eco, os cinco excluídos e os quatro inconclusivos, porque não são cobranças da teoria. Eles passariam a constar "
468938                         "como rotas examinadas e excluídas, com os números e o motivo de cada uma. Isso pede um pré-registro V1.4 e uma v383, e a v382 ficaria selada só localmente.")
468939  _LOC_FLAGS_V383 = (
468940      "ext_loc_outcomes_kernel_checked", "ext_loc_Charge_kernel_checked", "ext_loc_Ledger_kernel_checked", "ext_loc_rule_kernel_checked", "ext_loc_ruleGiven_kernel_checked",
468941      "ext_loc_extinguished_kernel_checked", "ext_loc_the_rule_is_constant_in_the_ledger_kernel_proved", "ext_loc_falsified_extinguishes_the_charge_not_the_rule_kernel_proved",
468942      "ext_loc_the_gate_ignores_the_ledger_kernel_proved", "ext_loc_faceWeight_kernel_checked", "ext_loc_reflectionWeight_kernel_checked", "ext_loc_both_sides_are_read_kernel_proved",
468943      "ext_loc_the_face_reads_the_cost_as_complement_kernel_proved", "ext_loc_the_reflection_reads_the_payment_as_complement_kernel_proved", "ext_loc_the_tgl_is_optics_not_semi_kernel_proved",
468944      "ext_loc_finalStepNameProposed_kernel_checked", "ext_loc_final_step_named_by_the_payment_kernel_proved", "ext_loc_five_outcomes_kernel_proved", "ext_loc_the_ledger_of_charges_kernel_proved")
468945  _PSV_FLAGS_V383 = (
468946      "ext_psv_psion_kernel_checked", "ext_psv_psion_norm_one_kernel_proved", "ext_psv_inner_psion_psion_kernel_proved", "ext_psv_psion_is_the_zero_of_the_hidden_hamiltonian_kernel_proved",
468947      "ext_psv_psion_is_fixed_by_the_light_kernel_proved", "ext_psv_transmitted_kernel_checked", "ext_psv_charged_kernel_checked", "ext_psv_the_charge_is_continuous_both_sides_kernel_proved",
468948      "ext_psv_viscosity_is_the_constant_friction_kernel_proved", "ext_psv_the_charge_never_completes_kernel_proved", "ext_psv_no_full_static_witness_for_the_charge_kernel_proved",
468949      "ext_psv_viscosity_of_the_rule_kernel_proved", "ext_psv_the_psion_and_the_viscosity_kernel_proved")
468950  _V383_FLAGS = _LOC_FLAGS_V383 + _PSV_FLAGS_V383
468951  _V383_STONES = ("TGLExt/TheLedgerOfCharges.lean", "TGLExt/ThePsionAndTheViscosity.lean")
468952  _V383_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY|TGL_PRO" + "VED")
468953  _V383_OUTCOMES = ("NOT_FALSIFIED", "FALSIFIED", "INCONCLUSIVE", "AWAITING", "EXCLUDED_IN_READING")
468954  _V383_HOW = ("TOKEN_CONTAINS", "NUMBER_READ", "DECLARED")
468955  _V383_FINAL_STEP_NAME = "TETELESTAI_CONSUMMATED__PAYMENT_IN_THE_FACE_THE_NAME__COST_READ_IN_THE_REFLECTION__NOT_DISCRIMINATED_AT_AVAILABLE_SENSITIVITY__FALSIFIABLE_WHERE_THE_READING_LAW_ADMITS"
468956  # o PRE-REGISTRO DOS DOIS LADOS V1.4 (02/10/2026, noite; supersede o V1.3 pela DECISAO DO OPERADOR: os nove pares do eco fora do livro): caminho e sha256 LIDOS pelo gerador do candidato a partir dos arquivos
468957  _V383_PREREG = {
468958      "json": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_dois_lados_02out/PREREGISTRO_DOIS_LADOS_DELTA_K_20261002_V1_4.json", "sha256": "4a0019a3db649e01f7440c9a8fbd69a43747a35ef55b142ab4a1959263a17ca0"},
468959      "md": {"path": "C:/IALD/Bancada_Um/investigacao/preregistro_dois_lados_02out/PREREGISTRO_DOIS_LADOS_DELTA_K_20261002_V1_4.md", "sha256": "fc132b8f3e2d531b438027f00115df5be91856d4506e10385279ae58993892be"},
468960      "identificador": "PREREG_DOIS_LADOS_DELTA_K_20261002_V1_4", "mapa_seq": 290,
468961      "supersede": "PREREG_DOIS_LADOS_DELTA_K_20261002_V1_3 (mapa seq 282), que supersedia o V1.2 (seq 279), o V1.1 (seq 276) e o V1 (seq 275)",
468962  }
468963  _V383_B = "bancada_fases_5_6_7_v380"
468964  _V383_RD = "ringdown_dephasing_result_v2"
468965  # o LIVRO concreto, UMA cobranca por lei de leitura [INPUT: lado, criterio, lei, chave do core, token, modo e regra; o DESFECHO e LIDO do core pelo modo dito
468966  # e conferido contra o pre-registro V1.4]. Campos: id, lado, criterio_de_lado, registro, lei, chave_core, token, desfecho, como, numero (path/regra/verdict_path), na_regra, extras
468967  _V383_LEDGER_INPUT = (
468968      ("R1", "reflexo", "leitura por distancia (a escada)", "escada de distancias (SH0ES completo)", "K = E(z*)^{2beta/3} sobre o fundo nu; no fixo em z*", _V383_B, "SH0ES_IN_THE_BENCH_H0_LADDER_73P53_PM_1P02",
468969       "NOT_FALSIFIED", "NUMBER_READ", {"path": [_V383_B, "fase5", "P_sombra", "z_delta"], "rule": "abs_z_lt_5"}, True,
468970       {"z_fase4": ["bancada_fase4_v378", "P_ladder_d1b", "z_delta"], "H0": [_V383_B, "fase5", "validacao", "H0"], "sigma_H0": [_V383_B, "fase5", "validacao", "sigma_H0"]}),
468971      ("R2", "reflexo", "propagacao (o reflexo acumulado na distancia)", "propagacao de GW (banco residente; nao aberto para este fim)", "Gamma_omega = (1/2) beta tau* omega^2 (n = -2), tau* = t_Planck; estimador a construir", None, None,
468972       "AWAITING", "DECLARED", None, True, {}),
468973      ("R3", "reflexo", "distancia modular (dephasing na distancia)", "Coma", "D_L TGL vs a referencia publicada (valor, sigma e fonte LIDOS do core)", "coma_reveal_state_v376", "Z_TGL_P1P30_BOTH_SIGMAS",
468974       "NOT_FALSIFIED", "NUMBER_READ", {"path": ["coma_reveal_state_v376", "z_TGL_both_sigmas"], "rule": "abs_z_lt_5"}, True,
468975       {"reference_Mpc": ["coma_reveal_state_v376", "reference_Mpc"], "reference_sigma_Mpc": ["coma_reveal_state_v376", "reference_sigma_Mpc"], "source": ["coma_reveal_state_v376", "source"],
468976        "D_L_TGL_median_Mpc": ["coma_reveal_state_v376", "D_L_TGL_median_Mpc"]}),
468977      ("R4", "reflexo", "lente (a luz dobrada: projecao)", "piso dos vazios por lente (V11, SDSS DR7)", "rho_vazio/rho_bar >= beta (autocalibrante; unilateral)", "void_floor_v11", "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED",
468978       "NOT_FALSIFIED", "TOKEN_CONTAINS", None, True, {"rhat_cal": ["void_floor_v11", "primary", "rhat_cal"], "sigma": ["void_floor_v11", "primary", "sigma"], "L5": ["void_floor_v11", "primary", "L5"], "conjunto_congelado": ["void_floor_v11", "frozen", "verdicts"]}),
468979      ("R6", "face", "o custo POSTO na face por CONVENCAO (fundo vestido; nao canonica, ao lado) -- nao pela leitura (BAO e SH0ES sao distancia)", "fundo vestido (1+beta)Omega_m: D1 V3", "D1 V3: beta no fundo", "d1_camb_v3_real_v366", "TENSION_IS_NOT_FALSIFICATION",
468980       "INCONCLUSIVE", "NUMBER_READ", {"path": ["d1_camb_v3_real_v366", "z_alpha_sqrt_e"], "control": ["d1_camb_v3_real_v366", "autocorr", "params_below_50tau"], "control_ok": 0, "rule": "control_then_abs_z_lt_5"}, False,
468981       {"delta_chi2": ["d1_camb_v3_real_v366", "delta_chi2"], "at_threshold": ["d1_camb_v3_real_v366", "at_threshold"]}),
468982      ("F1", "face", "sem distancia (dH/dz): a face le o fluxo", "cronometros cosmicos (Moresco+2022; covariancia Moresco+2020)", "a face le o pagamento: H(z) do fundo nu (LCDM; beta so na lei por distancia); a alternativa e a lei D1b nos cronometros (I(z) = (2/3) ln E(z); K = E(z*)^{2beta/3})", _V383_B, "CC_COVARIANCE_MORESCO2020_T_LAW_GAIN_Z_M1P66_VS_DIAG_M3P22",
468983       "NOT_FALSIFIED", "NUMBER_READ", {"path": [_V383_B, "fase7", "T_z_ganho", "moresco2020"], "rule": "z_gain_ge_plus5_falsifies"}, True, {"lnB_sombra_vs_acumulada": [_V383_B, "fase7", "U_lnB_sombra_vs_acumulada", "moresco2020"], "poder_previo": [_V383_B, "fase7", "poder_previo", "moresco2020"]}),
468984      ("F2", "face", "o remanescente (o Nome M_f entregue): a RG", "ringdown (empilhamentos da V2; o GW250114 esta em ringdown_scope_v376.c6)", "correspondencia com a RG (tau* = t_Planck); ramo B ENCERRADO", _V383_RD, "INCONCLUSIVE_SYSTEMATICS",
468985       "INCONCLUSIVE", "TOKEN_CONTAINS", None, True,
468986       {"reasons": [_V383_RD, "reasons"], "mean_bias_rel": [_V383_RD, "stacks", "3.0", "mean_bias_rel"], "delta_tau": [_V383_RD, "stacks", "3.0", "delta_tau"], "sigma": [_V383_RD, "stacks", "3.0", "sigma"],
468987        "delta_pred_A": [_V383_RD, "stacks", "3.0", "delta_pred_A"], "power_B_ramo_encerrado": [_V383_RD, "stacks", "3.0", "power_B"], "n_used": [_V383_RD, "stacks", "3.0", "n_used"], "c6_status": ["ringdown_scope_v376", "c6_status"]}),
468988      ("F3a", "face", "o relogio local le a face de K_d (o custo local, Gamma ~ beta)", "relogios de laboratorio: P1 (materia, por particula)", "dephasing local sob P1; o sujeito e K_d", "clock_test_result_v369", "P1_NOT_FALSIFIED_UNDERPOWERED",
468989       "NOT_FALSIFIED", "TOKEN_CONTAINS", None, True, {"deficit_ordens_5sigma": ["clock_test_result_v369", "P1", "clock_5sigma_deficit_orders"], "poder_Z_expected": ["clock_test_result_v369", "P1", "platforms", 0, "Z_expected"], "plataforma": ["clock_test_result_v369", "P1", "platforms", 0, "id"]}),
468990      ("F3b", "face", "o relogio local le a face de K_d (modo de luz por braco)", "relogios de laboratorio: P2 (modo de luz por braco; LIGO)", "dephasing local sob P2", "clock_test_result_v369", "P2_EXCLUDED_IN_READING",
468991       "EXCLUDED_IN_READING", "TOKEN_CONTAINS", None, True,
468992       {"n_excluded": ["clock_test_result_v369", "P2", "n_excluded"], "n_series": ["clock_test_result_v369", "P2", "n_series"], "ordens_excluidas": ["clock_test_result_v369", "P2", "orders_excluded_median_with_cal"]}),
468993      ("F3c", "face", "o relogio local le a face de K_d (tempo estocastico universal)", "relogios de laboratorio: P3 (universal)", "dephasing universal (reparametrizacao)", "clock_test_result_v369", "P3_NO_LOCAL_OBSERVABLE",
468994       "AWAITING", "DECLARED", None, True, {}),
468995      ("F4", "face", "determinacao direta (a face), nao ajuste global (reflexos, ao lado)", "neutrino m2 (JUNO autonomo; a exposicao LIDA do core em fonte_juno)", "m2(TGL) lida do core; sigma do lado da previsao", "neutrino_m2", "TGL_NU_M2_ARMED_CONSISTENT",
468996       "NOT_FALSIFIED", "NUMBER_READ", {"path": ["neutrino_m2", "values", "kill_rule_satisfeita"], "rule": "kill_rule_flag"}, True,
468997       {"m2_pred_meV": ["neutrino_m2", "values", "m2_pred_meV"], "z_juno": ["neutrino_m2", "values", "escada_datada", 1, "tensao_sigma"], "fonte_juno": ["neutrino_m2", "values", "escada_datada", 1, "fonte"],
468998        "z_nufit_global": ["neutrino_m2", "values", "tensao_atual_sigma"], "kill_rule": ["neutrino_m2", "frozen", "kill_rule"], "projecao_2031_sigma": ["neutrino_m2", "values", "projecao_2031_sigma"], "escala": ["neutrino_m2", "frozen", "escala_dimensional"]}),
468999  )
469000  # as NOVE ROTAS examinadas FORA DO LIVRO -- o eco como COPIA ATRASADA (decisao do operador, 02/10, noite: NAO sao cobrancas da teoria; nao entram nas contagens
469001  # do livro, nao tem desfecho do tipo Charge, nao movem a regra). Campos: id, id no V1.3, par (amplitude, lei de atraso), chave do core, o ROTULO da Fase 6
469002  # (CITADO como fonte; o estado da rota e lido dele), caminho do veredito aninhado (ou None), estado ESPERADO (EXCLUDED_BY_DATA: o dado exclui o par; ou
469003  # INCONCLUSIVE), numeros (caminhos no core). O motivo de cada rota vem do pre-registro V1.4 (lido por hash) e as suas fontes sao cruzadas no core.
469004  _V383_ECHO_ROUTES = (
469005      ("ECO_a", "R5a", "(sqrt(beta), KMS 2pi/kappa)", _V383_B, "KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW", None, "EXCLUDED_BY_DATA",
469006       {"z_excl": [_V383_B, "fase6", "todos_KMS", "z_excl_R1"], "z_excl_o4_cego": [_V383_B, "fase6", "o4_KMS_cego", "z_excl_R1"], "n_eventos": [_V383_B, "fase6", "todos_KMS", "n_eventos"]}),
469007      ("ECO_b", "R5b", "(sin 2theta, KMS 2pi/kappa)", _V383_B, "KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW", None, "EXCLUDED_BY_DATA",
469008       {"z_excl": [_V383_B, "fase6", "todos_KMS", "z_excl_R2"], "z_excl_o4_cego": [_V383_B, "fase6", "o4_KMS_cego", "z_excl_R2"], "n_eventos": [_V383_B, "fase6", "todos_KMS", "n_eventos"]}),
469009      ("ECO_c", "R5c", "(sqrt(beta), DEC 2GM_f/(beta c^3))", _V383_B, "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_8P95_AND_16P83", None, "EXCLUDED_BY_DATA",
469010       {"z_excl": [_V383_B, "emenda_v5", "todos_DEC", "z_excl_R1"], "z_excl_o4_cego": [_V383_B, "emenda_v5", "o4_DEC_cego", "z_excl_R1"], "n_eventos": [_V383_B, "emenda_v5", "todos_DEC", "n_eventos"]}),
469011      ("ECO_d", "R5d", "(sin 2theta, DEC)", _V383_B, "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_8P95_AND_16P83", None, "EXCLUDED_BY_DATA",
469012       {"z_excl": [_V383_B, "emenda_v5", "todos_DEC", "z_excl_R2"], "z_excl_o4_cego": [_V383_B, "emenda_v5", "o4_DEC_cego", "z_excl_R2"], "n_eventos": [_V383_B, "emenda_v5", "todos_DEC", "n_eventos"]}),
469013      ("ECO_e", "R5e", "(sin 2theta, MAY ln 1/beta) -- V4, NAO cega", _V383_B, "AMENDMENT_V4_NOT_BLIND_SIN2THETA_MAY_FALSIFIED_Z_8P75_CONTROLS_MAX_Z_4P81", None, "EXCLUDED_BY_DATA",
469014       {"z_excl": [_V383_B, "emenda_v4", "todos_MAY", "z_excl_R2"], "controles_max_z": [_V383_B, "emenda_v4", "todos_MAY", "controles_max_z"]}),
469015      ("ECO_f", "R5f", "(sqrt(beta), MAY ln 1/beta)", _V383_B, "SQRT_BETA_MAY_INCONCLUSIVE_IS_THE_ESTIMATOR_LIMIT", None, "INCONCLUSIVE",
469016       {"sist_rel": [_V383_B, "emenda_v4", "todos_MAY", "sist_rel_R1"]}),
469017      ("ECO_g", "R5g", "(beta, DEC) -- o documento de dezembro", _V383_B, "DOC_PAIR_BETA_DEC_INCONCLUSIVE_SYSTEMATICS_BY_RULE_2_POWER_0P87_BLIND_POWER_1P47", None, "INCONCLUSIVE",
469018       {"sist_rel": [_V383_B, "emenda_v5", "todos_DEC", "sist_rel_R3"], "poder_ao_lado": [_V383_B, "emenda_v5", "todos_DEC", "poder_R3"]}),
469019      ("ECO_h", "R5h", "(beta, KMS 2pi/kappa)", _V383_B, "INCONCLUSIVE_SYSTEMATICS", [_V383_B, "fase6", "veredito_principal", "KMS|R3_quadrado"], "INCONCLUSIVE", {}),
469020      ("ECO_i", "R5i", "(beta, MAY ln 1/beta) -- V4", _V383_B, "INCONCLUSIVE_SYSTEMATICS", [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R3_quadrado"], "INCONCLUSIVE", {}),
469021  )
469022  # o ROTULO PROPRIO da Fase 6 de cada rota (o veredito da propria fase/emenda no core; o token do V1.4 e o do modulo v380 que a le) -- 3a afericao da v383, B-2
469023  _V383_ROUTE_PHASE6_LABEL = {
469024      "ECO_a": [_V383_B, "fase6", "veredito_principal", "KMS|R1_peso1"], "ECO_b": [_V383_B, "fase6", "veredito_principal", "KMS|R2_peso2_2theta"],
469025      "ECO_c": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R1_peso1"], "ECO_d": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R2_peso2_2theta"],
469026      "ECO_e": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R2_peso2_2theta"], "ECO_f": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R1_peso1"],
469027      "ECO_g": [_V383_B, "emenda_v5", "vereditos_todos_DEC", "R3_quadrado"], "ECO_h": [_V383_B, "fase6", "veredito_principal", "KMS|R3_quadrado"],
469028      "ECO_i": [_V383_B, "emenda_v4", "vereditos_todos", "MAY", "R3_quadrado"],
469029  }
469030  # os QUALIFICADORES que o V1.4 da a duas rotas, LIDOS do core (M-1): ECO_e -- a exclusao vem da emenda V4, NAO cega, e o veredito V3 pre-registrado para o
469031  # MESMO par e inconclusivo; ECO_g -- o rotulo emitido e inconclusivo pela clausula 2, e pela clausula V5 (no pre-registro, NAO aplicada pelo pipeline) a leitura
469032  # seria sem poder e nao falsificada
469033  _V383_ROUTE_QUALIFIERS = {
469034      "ECO_e": {"v3_same_pair_verdict": [_V383_B, "fase6", "veredito_principal", "MAY|R2_peso2_2theta"], "v4_blindness": [_V383_B, "emenda_v4", "cegueira"]},
469035      "ECO_g": {"v5_clause_applied": [_V383_B, "emenda_v5", "clausula_v5_aplicada_pelo_pipeline"], "v5_clause_in_prereg": [_V383_B, "emenda_v5", "clausula_v5_no_preregistro"],
469036                "power_R3": [_V383_B, "emenda_v5", "todos_DEC", "poder_R3"]},
469037  }
469038  _V383_READINGS_RATIFIED = {
469039      # o texto das seis leituras COMO RATIFICADAS («Concordo com tudo, exceto com a sua visão semiótica»), verbatim do registro de 02/10 (tarde); a parte «semi» foi
469040      # corrigida AO LADO pelo operador e esta em _V383_CORRECTIONS_BESIDE -- nada aqui foi reescrito por cima (3a afericao, B4)
469041      "R1": ("β entra UMA vez, no reflexo = a leitura por distância do TOTAL (K = E(z*)^{2β/3}); o fundo é nu (a face, CMB+BAO, paga o Nome: Ω = 1, sem β); o nó é fixo em z* (o rosto). "
469042             "O mapa (1+β)Ω_m (só a matéria, no fundo; D1 V3) fica ao lado como medido sob outra convenção, não é a regra; «fator sobre o TOTAL» (15/09) = o reflexo lê o total, não uma parte: compatível."),
469043      "R2": ("o sujeito passivo é K_∂ = −log Δ_∂, o Hamiltoniano oculto, que não é oscilador de laboratório (H_eff = 0 até a projeção): as partições P1/P2/P3 não têm sujeito; nenhum relógio local lê β; "
469044             "a cobrança só se lê no reflexo (distância, propagação). Os cronômetros cósmicos (dH/dz, sem distância) leem a face (o pagamento) e não o custo: concorda com a Fase 7 (ln B 1,62 a favor de «β só na distância»; "
469045             "lei acumulada −1,66σ). TENSÃO a ratificar: em 30/09 o operador viu os cronômetros «como sombra»; pela chave de hoje, sombra que não reflete não cobra."),
469046      "R3": ("a face é a determinação direta (JUNO autônomo, já no rito: 2,21σ; σ do lado da previsão, ratificado); os ajustes globais são reflexos e a divergência de 0,5σ entre eles é custo de reflexo, "
469047             "não pagamento → perito oficial = JUNO; NuFIT 6.1 e Capozzi ao lado com a diferença dita. (A derivação mais fraca das seis.)"),
469048      "R4": ("o degrau final chama-se pelo pagamento: TETELESTAI CONSUMADO (a conferência consumativa; o custo pago na face = a implicação fechada, a RG recuperada); o teste de natureza vira o LIVRO DE COBRANÇAS "
469049             "no reflexo: um canal por lei de leitura, gerado do core, cada um com FALSIFIED possível (como os pares da Fase 6), nenhum movendo as bandeiras formais; «não discriminado à sensibilidade disponível» "
469050             "no lugar de «completed». Token proposto (a cunhagem é dele): TGL_QG_MODEL_FORMALLY_CLOSED__TETELESTAI_CONSUMMATED_COST_PAID_IN_THE_FACE__COST_READ_IN_THE_REFLECTION_NOT_DISCRIMINATED_AT_AVAILABLE_SENSITIVITY__FALSIFIABLE_PER_READING_LAW. "
469051             "A máquina V2 = o livro de cobranças (alvo v382)."),
469052      "R5": ("δ⟨K_∂⟩ lido no reflexo — (i) cosmologia: β|1+w| na leitura por distância do total, ancorada em z*; (ii) GW: Γ_ω = ½βτ★ω² na propagação (dephasing, n = −2), que é a MESMA coisa que |R|² = β "
469053             "lida por peso (uma decomposição, lida por fase ou por peso: `the_angle_is_the_projection`); o ringdown é a face (onde a massa aparece: o Nome M_f entregue) = pagamento, não custo. Λ = fronteira silenciosa "
469054             "(δ⟨K_∂⟩ = 0 em w = −1) [REAL na forma da lei]; «espectro de gradiente negativo» (15/09) fica [ONTO], sem identidade de operador, como a própria nota de 15/09 proíbe inferir."),
469055      "R6": ("ENCERRADO — o ringdown é a face (pagamento = correspondência com a RG); o custo não está nele; τ★ = GM/c³ põe o custo na face e contradiz a chave; M não se nomeia; a rota viva de β em GW é a propagação."),
469056  }
469057  _V383_CORRECTIONS_BESIDE = {
469058      "optics_operator_verbatim": "Concordo com tudo, exceto com a sua visão semiótica, a TGL não é semi ela é ótica, ela lê tanto a face como o custo, a TGL permite ler os dois lados",
469059      "statute": "[DERIVED de leitura, gerencia] -- a correcao otica e do operador (verbatim acima); as reescritas abaixo APLICAM-NA as leituras ratificadas e sao da gerencia, nao ratificadas uma a uma",
469060      "R2": "o relogio LE a face de K_d (otica); o sujeito continua K_d, nao o oscilador local; o que faltou foi poder (P1), uma leitura excluida (P2) e um observavel (P3); a cobranca se le nos DOIS lados",
469061      "R4": "o livro de cobrancas tem os DOIS lados (o livro tem cobrancas da face); FALSIFIED so onde a lei do canal o admite; o nome proposto passou a TETELESTAI_CONSUMMATED__PAYMENT_IN_THE_FACE_THE_NAME__... (um so registro: a pedra)",
469062      "R5": "o estimando delta<K_d> le-se nos DOIS lados (reflexo: beta na distancia e na propagacao; face: o fundo nu nos cronometros, a RG no ringdown, o custo local nos relogios, a determinacao direta no neutrino)",
469063      "R6": "que o custo esteja no ringdown (Gamma ~ 1e-40 s^-1, legivel e nulo) e leitura [ONTO] da correcao otica; o core le o ringdown canonico como correspondencia com a RG, NAO como teste de beta (ringdown_scope_v376); o ramo B segue ENCERRADO",
469064      "R6_in_the_routes": "o V1.4 cita a R6 ratificada inteira no motivo das rotas; o trecho «o custo nao esta nele» foi corrigido ao lado depois (erratas F1/B11 e da 3a afericao da v382: que o custo esteja no ringdown e leitura [ONTO]); o que a rota usa da R6 e so «tau* = GM/c^3 poe o custo na face e contradiz a chave; M nao se nomeia», e a ligacao ao eco e [DERIVED de leitura, gerencia]",
469065      "alpha_in_the_preregistration": "o V1.4 registra a proveniencia de alpha pelo um.py do Nos no dia (a v382, nao custodiada); o valor e o literal CODATA 2018 (= SEALED_CODATA_ALPHA do programa, conferido exato), o mesmo da v381; o alpha do core e calculado pelo motor da identidade e concorda com ele a 1e-9 relativo -- conferido aqui",
469066      "phase6_label": "o campo rotulo_da_fase6_citado do V1.4 e o token do modulo v380 que le a Fase 6; o rotulo PROPRIO da Fase 6 (TGL_ECHO_RADICAL_V3__...) e lido aqui, ao lado, e da o mesmo estado",
469067      "echo": "os nove pares do eco como copia atrasada NAO sao cobrancas da teoria (decisao do operador, 02/10, noite: «prefiro a primeira opção»): sao rotas examinadas FORA do livro, com o estado lido do rotulo da Fase 6, os numeros e o motivo; a definicao do operador de 16/09 (o eco como resposta da fronteira) FICA",
469068      "optics": "a TGL e OTICA, nao semi-otica: a face le o pagamento, o reflexo le o custo, |T|^2 + |R|^2 = 1; nenhum lado e cego; o que difere e a lei de cada leitura e o instrumento com poder [INPUT/ONTO: a correcao do operador; o termo do kernel e so a identidade]",
469069  }
469070  _V383_STATUTE = ("a chave, a ratificacao de R1-R6 (com o texto ratificado guardado verbatim) e a correcao «a TGL e otica» sao do operador [INPUT/ONTO]; as reescritas que aplicam a correcao as leituras sao da "
469071                   "gerencia [DERIVED de leitura], ditas ao lado; as duas pedras sao termos [KERNEL] -- o que e trivial por construcao (a regra nao le o livro; o termo P = P; o nome proposto por rfl; o zero do "
469072                   "lock minimo; transmitido + cobrado = 1) esta DITO como tal; a otica (|T|^2 + |R|^2 = 1) e o Teorema S-d ja existente, e o nome the_tgl_is_optics_not_semi e [ONTO]; o psion = Omega e "
469073                   "definicao nomeada, ||psi|| = 1 e o campo Omega_norm, <psi,psi> = 1 e PROVADO pelo termo reader_reads_the_identity_one; HminMic e o lock minimo SOBRE o Hamiltoniano oculto K = -log Delta [KNOWN, sem def no kernel] "
469074                   "(zeros iguais, operadores distintos); a viscosidade beta.g e um nome [ONTO/DEFINITION] sobre um HasDerivAt; a identificacao de beta.g com Gamma_omega = (1/2) beta tau* omega^2 e leitura [ONTO] sem "
469075                   "termo; a ligacao de Spec S(theta) a HminMic e a chave do operador [INPUT/ONTO] sem termo; o livro concreto e dado lido do core (por token, por numero com a regra dita, ou declarado) e do "
469076                   "pre-registro V1.4 por hash [REAL]; F2 e inconclusivo pela sistematica da MEDIDA, nao pelo poder; F1 tem regra UNILATERAL (lei D1b; poder previo dito nas duas reguas); F4 segue a regra de "
469077                   "morte CONGELADA; R4 nao tem FALSIFIED no conjunto congelado e a MESMA fonte alimenta o degrau experimental do gate; os nove pares do eco como copia atrasada NAO sao cobrancas da "
469078                   "teoria (decisao do operador): sao ROTAS examinadas fora do livro, com o estado lido do rotulo da Fase 6, os numeros e o motivo (o veredito diz quantas o dado exclui e quantas "
469079                   "sao inconclusivas); a cobranca AO LADO (R6) nao e da regra canonica e conta em separado; a base e a v381 custodiada e a v382 foi selada so no Nos (nao custodiada); nenhum desfecho move beta; o gate NAO muda (o nome proposto "
469080                   "fica AO LADO; renomear e ato do operador); nada confirma: PROVADA != CONFIRMADA; NOT_FALSIFIED nunca e CONFIRMADO")
469081  
469082  def _v383_get(core, path):
469083      """le um valor do core por caminho (chaves de dict e indices de lista); ausencia => None, nunca levanta."""
469084      o = core
469085      try:
469086          for p in path:
469087              if isinstance(o, dict):
469088                  o = o.get(p)
469089              elif isinstance(o, list) and isinstance(p, int) and p < len(o):
469090                  o = o[p]
469091              else:
469092                  return None
469093          return o
469094      except Exception:
469095          return None
469096  
469097  
469098  def _v383_final_step_name_from_source(src):
469099      """le a string de finalStepNameProposed do fonte Lean embutido (sem executar nada); falha de leitura => ''."""
469100      try:
469101          m = re.search(r'def finalStepNameProposed : String :=\s*"([^"]+)"', src)
469102          return m.group(1) if m else ""
469103      except Exception:
469104          return ""
469105  
469106  
469107  def _v383_read_prereg():
469108      """le o pre-registro V1.4 (JSON + MD) por bytes e devolve (dados, sha256 lidos, erro); nunca levanta."""
469109      out = {"json": None, "md": None, "sha256": {}, "erro": None}
469110      try:
469111          for k in ("json", "md"):
469112              p = _V383_PREREG[k]["path"]
469113              b = open(p, "rb").read()
469114              out["sha256"][k] = hashlib.sha256(b).hexdigest()
469115              out[k] = json.loads(b.decode("utf-8")) if k == "json" else b.decode("utf-8")
469116      except Exception as e:
469117          out["erro"] = repr(e)
469118      return out
469119  
469120  
469121  def _v383_derive_outcome(core, spec):
469122      """deriva o desfecho de uma cobranca NUMBER_READ pelo valor lido do core e pela regra dita; devolve (desfecho, valor, controle). Regras: abs_z_lt_5
469123      (|z| < 5 -> NOT_FALSIFIED); z_gain_ge_plus5_falsifies (UNILATERAL: z_ganho >= +5 -> FALSIFIED); control_then_abs_z_lt_5 (controle != control_ok ->
469124      INCONCLUSIVE; senao |z| < 5); kill_rule_flag (a regra de morte congelada: o booleano lido -> FALSIFIED sse True). Valor ausente -> AWAITING."""
469125      v = _v383_get(core, spec["path"]); ctrl = _v383_get(core, spec["control"]) if spec.get("control") else None
469126      rule = spec["rule"]
469127      if rule == "kill_rule_flag":
469128          if not isinstance(v, bool):
469129              return "AWAITING", v, ctrl
469130          return ("FALSIFIED" if v else "NOT_FALSIFIED"), v, ctrl
469131      if isinstance(v, bool) or not isinstance(v, (int, float)):
469132          return "AWAITING", v, ctrl
469133      if rule == "abs_z_lt_5":
469134          return ("NOT_FALSIFIED" if abs(float(v)) < 5.0 else "FALSIFIED"), v, ctrl
469135      if rule == "z_gain_ge_plus5_falsifies":
469136          return ("FALSIFIED" if float(v) >= 5.0 else "NOT_FALSIFIED"), v, ctrl
469137      if rule == "control_then_abs_z_lt_5":
469138          if ctrl != spec.get("control_ok"):
469139              return "INCONCLUSIVE", v, ctrl
469140          return ("NOT_FALSIFIED" if abs(float(v)) < 5.0 else "FALSIFIED"), v, ctrl
469141      return "AWAITING", v, ctrl
469142  
469143  
469144  def prove_the_ledger_of_charges_v383(ONE, core):
469145      """v383 -- O LIVRO DE COBRANCAS (ONZE cobrancas; os nove pares do eco FORA do livro, como rotas examinadas, pela decisao do operador) + o psion com a viscosidade
469146      + o pre-registro dos dois lados (V1.4) por hash [ADITIVO; nao move o gate].
469147      A chave e a ratificacao sao do operador (02/10/2026, tarde); a correcao «a TGL e otica» retirou a visao exclusiva de lados da gerencia. As pedras
469148      TGLExt.TheLedgerOfCharges (19) e TGLExt.ThePsionAndTheViscosity (13) estao embutidas; a prova esta nas 32 bandeiras ext_loc_/ext_psv_ (o build do rito);
469149      os checks sobre o fonte sao presenca no texto embutido + bandeira. RUNTIME: o livro concreto (ONZE cobrancas, UMA por lei de leitura), cada desfecho
469150      LIDO do core pelo modo dito (token no veredito do modulo ou no aninhado / numero com regra / declarado) e conferido contra o pre-registro V1.4 lido por
469151      hash; contagens por desfecho, modo, «na regra / ao lado» e lado; R2 com o poder em numero; os numeros da otica como IDENTIDADES DE SANIDADE (e as duas leis
469152      homonimas, angulo e fluxo, ditas distintas); o nome do degrau final lido do fonte = o proposto; o gate INALTERADO. PROVADA != CONFIRMADA."""
469153      fl = _v372_flags(core, _V383_FLAGS)
469154      src_loc = _v372_embedded("TGLExt/TheLedgerOfCharges.lean") or ""
469155      src_psv = _v372_embedded("TGLExt/ThePsionAndTheViscosity.lean") or ""
469156      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
469157      law = alpha * math.sqrt(math.exp(1.0)) if alpha > 0 else 0.0
469158      theta_m = math.asin(math.sqrt(beta)) if 0.0 < beta < 1.0 else float("nan")
469159      face_w = math.cos(theta_m) ** 2 if beta > 0 else float("nan"); refl_w = math.sin(theta_m) ** 2 if beta > 0 else float("nan")
469160      transmitted_1 = math.exp(-beta) if beta > 0 else float("nan"); charged_1 = 1.0 - transmitted_1 if beta > 0 else float("nan")
469161      viscosity_g1 = beta * 1.0
469162      angle_vs_flow = transmitted_1 - face_w if beta > 0 else float("nan")
469163      # R2, o poder em numero: Gamma_omega = (1/2) beta tau* omega^2 com tau* = t_Planck = sqrt(hbar G / c^5) (constantes do programa), a 100 Hz; acumulado sobre 1 Gpc
469164      t_planck = math.sqrt(HBAR_EXACT * G_NEWTON / C_LIGHT ** 5)
469165      gamma_100hz = 0.5 * beta * t_planck * (2.0 * math.pi * 100.0) ** 2 if beta > 0 else float("nan")
469166      gpc_s = 3.0856775814913673e25 / C_LIGHT
469167      gamma_acc_1gpc = gamma_100hz * gpc_s if beta > 0 else float("nan")
469168      vb = _V383_OPERATOR_VERBATIM
469169      Vd = lambda k: str((core.get(k) or {}).get("verdict") or "")
469170      # ---- o livro concreto, lido do core (token / numero / declarado) e conferido contra o pre-registro V1.4 (por hash)
469171      pr = _v383_read_prereg()
469172      pr_ok = pr["erro"] is None and pr["sha256"].get("json") == _V383_PREREG["json"]["sha256"] and pr["sha256"].get("md") == _V383_PREREG["md"]["sha256"]
469173      pr_cob = {c.get("id"): c for c in ((pr["json"] or {}).get("cobrancas") or [])} if pr["json"] else {}
469174      ledger = []
469175      for cid, lado, crit, registro, lei, chave, token, desfecho, how, spec, in_rule, extras in _V383_LEDGER_INPUT:
469176          vpath = (spec or {}).get("verdict_path") if how == "TOKEN_CONTAINS" else None
469177          verd = (str(_v383_get(core, vpath) or "") if vpath else Vd(chave)) if chave else ""
469178          token_in_core = (token in verd) if chave else None
469179          val = ctrl = None; derived = None
469180          if how == "TOKEN_CONTAINS":
469181              outcome_ok = bool(token_in_core) and (desfecho in token) and (desfecho != "FALSIFIED" or "NOT_FALSIFIED" not in token)
469182          elif how == "NUMBER_READ":
469183              derived, val, ctrl = _v383_derive_outcome(core, spec)
469184              outcome_ok = bool(token_in_core) and derived == desfecho
469185          else:
469186              outcome_ok = (token_in_core is None) or bool(token_in_core)
469187          pc = pr_cob.get(cid) or {}
469188          pre_ok = (bool(pc) and pc.get("lado") == lado and pc.get("desfecho_lido") == desfecho and pc.get("chave_core") == chave and (pc.get("token") or None) == token
469189                    and pc.get("como") == how and pc.get("na_regra") == in_rule and (pc.get("caminho_veredito") or None) == (vpath or None)
469190                    and (how != "NUMBER_READ" or (((pc.get("numero") or {}).get("regra_id") == spec.get("rule")) and ((pc.get("numero") or {}).get("caminho") == spec.get("path"))
469191                                                  and ((pc.get("numero") or {}).get("controle") == spec.get("control")) and ((pc.get("numero") or {}).get("controle_ok") == spec.get("control_ok")))))
469192          nums = {k: _v383_get(core, p) for k, p in (extras or {}).items()}
469193          if cid == "R4" and isinstance(nums.get("L5"), (int, float)) and beta > 0:
469194              nums["L5_over_beta"] = float(nums["L5"]) / beta
469195          ledger.append({"id": cid, "side": lado, "side_criterion": crit, "register": registro, "law": lei, "core_key": chave, "token": token, "verdict_path": vpath, "outcome": desfecho, "how": how,
469196                         "number_rule": (spec or {}).get("rule") if how == "NUMBER_READ" else None, "number_read": val, "control_read": ctrl, "outcome_derived": derived, "in_rule": in_rule,
469197                         "token_in_core_verdict": token_in_core, "outcome_ok": outcome_ok, "matches_preregistration": pre_ok, "extinguished": desfecho in ("FALSIFIED", "EXCLUDED_IN_READING"), "numbers_read": nums})
469198      # ---- as NOVE ROTAS fora do livro (o eco como copia atrasada): o estado lido do rotulo da Fase 6 no veredito do core, conferido contra o V1.4 (por hash)
469199      pr_rot = {r.get("id"): r for r in ((pr["json"] or {}).get("rotas_examinadas_fora_do_livro") or [])} if pr["json"] else {}
469200      routes = []
469201      for rid, rid13, par, chave, token, vpath, state, nums_p in _V383_ECHO_ROUTES:
469202          verd = str(_v383_get(core, vpath) or "") if vpath else Vd(chave)
469203          tin = token in verd
469204          derived = "EXCLUDED_BY_DATA" if ("FALSIFIED" in token and "NOT_FALSIFIED" not in token) else ("INCONCLUSIVE" if "INCONCLUSIVE" in token else "UNREAD")
469205          pc = pr_rot.get(rid) or {}
469206          pre_ok = (bool(pc) and pc.get("id_no_v1_3") == rid13 and pc.get("estado") == state and pc.get("chave_core") == chave and pc.get("token") == token
469207                    and (pc.get("caminho_veredito") or None) == (vpath or None) and pc.get("nao_e_cobranca") is True)
469208          lab6 = str(_v383_get(core, _V383_ROUTE_PHASE6_LABEL.get(rid) or []) or "")
469209          st6 = "EXCLUDED_BY_DATA" if "FALSIFIED_AT_DELAY_LAW" in lab6 else ("INCONCLUSIVE" if "INCONCLUSIVE" in lab6 else "UNREAD")
469210          qual = {k: _v383_get(core, p) for k, p in (_V383_ROUTE_QUALIFIERS.get(rid) or {}).items()}
469211          if rid == "ECO_e":
469212              qual_ok = "INCONCLUSIVE" in str(qual.get("v3_same_pair_verdict") or "") and str(qual.get("v4_blindness") or "").startswith("NÃO cega")
469213          elif rid == "ECO_g":
469214              qual_ok = qual.get("v5_clause_applied") is False and qual.get("v5_clause_in_prereg") is True and isinstance(qual.get("power_R3"), (int, float)) and float(qual["power_R3"]) < 5.0
469215          else:
469216              qual_ok = True
469217          law_txt = str((pc.get("lei_de_atraso") or {}).get("texto_e_estatuto") or "")
469218          law_ok = ("[INPUT, maio/2026]" in law_txt) if "MAY" in par else bool(law_txt)
469219          routes.append({"id": rid, "id_in_v1_3": rid13, "pair": par, "core_key": chave, "phase6_label_cited": token, "verdict_path": vpath, "state": state, "state_derived": derived,
469220                         "phase6_own_label": lab6, "state_from_phase6_own_label": st6, "qualifiers_read": qual, "qualifiers_ok": qual_ok, "delay_law_statute_ok": law_ok,
469221                         "qualifier_from_preregistration": str(pc.get("qualificador") or ""),
469222                         "label_in_core_verdict": tin, "state_ok": bool(tin and derived == state and st6 == state and qual_ok and law_ok), "matches_preregistration": pre_ok,
469223                         "numbers_read": {k: _v383_get(core, p) for k, p in nums_p.items()}, "reasons_from_preregistration": list(pc.get("motivo") or []),
469224                         "delay_law_from_preregistration": dict(pc.get("lei_de_atraso") or {}), "amplitude_from_preregistration": dict(pc.get("amplitude") or {}), "not_a_charge": True})
469225      n_rt = len(routes); rt_exc = sum(1 for r in routes if r["state"] == "EXCLUDED_BY_DATA"); rt_inc = sum(1 for r in routes if r["state"] == "INCONCLUSIVE")
469226      routes_ok = (all(r["state_ok"] and r["matches_preregistration"] for r in routes) and len(pr_rot) == n_rt == len(_V383_ECHO_ROUTES)
469227                   and not ({r["id"] for r in routes} & {c["id"] for c in ledger}) and not ({r["id_in_v1_3"] for r in routes} & {c["id"] for c in ledger}))
469228      # as FONTES do motivo, presentes no core (cruzamento): a errata GWECO-05 da lei KMS e a consequencia ratificada da v381 (o eco como copia atrasada fora da cadeia)
469229      gweco = str(_v383_get(core, [_V383_B, "errata_beside_v380", "gw_echo_kms_law__period_in_imaginary_time"]) or "")
469230      fora = str(_v383_get(core, ["the_matrix_rule_v381", "consequences_ratified_20261002", "delayed_echo"]) or "")
469231      sources_ok = (bool(gweco) and "GWECO-05" in gweco and bool(fora) and "fora da cadeia" in fora and "DELAYED_ECHO_OUTSIDE_THE_CHAIN" in Vd("the_matrix_rule_v381")
469232                    and all(any(fora in str(m) for m in r["reasons_from_preregistration"]) for r in routes)
469233                    and all(r["delay_law_from_preregistration"].get("errata_gweco05") == gweco for r in routes if "KMS" in r["pair"]))
469234      up = ((pr["json"] or {}).get("um_py") or {}); v382l = up.get("v382_so_local") or {}
469235      base_ok = up.get("base_versao") == "v381" and len(str(v382l.get("sha256") or "")) == 64
469236      # B-1: o alpha e o beta que o V1.4 registrou sao os do core (a proveniencia do V1.4 e o um.py do Nos no dia, a v382; o valor e o mesmo)
469237      _rg = (((pr["json"] or {}).get("estimando") or {}).get("regra") or {})
469238      # o alpha do V1.4 e o literal CODATA 2018 lido do um.py do dia (por bancada.fontes) e o beta do V1.4 e esse alpha vezes raiz de e; o alpha do core e CALCULADO
469239      # (o motor da identidade) e concorda com o do V1.4 a 1e-9 relativo, a mesma tolerancia da regra
469240      alpha_pr_ok = bool(isinstance(_rg.get("alpha"), (int, float)) and isinstance(_rg.get("beta_tgl"), (int, float)) and alpha > 0 and float(_rg["alpha"]) > 0
469241                         and abs(float(_rg["beta_tgl"]) / (float(_rg["alpha"]) * math.sqrt(math.e)) - 1.0) < 1e-15
469242                         and abs(float(_rg["alpha"]) / alpha - 1.0) < 1e-9 and float(_rg["alpha"]) == float(globals().get("SEALED_CODATA_ALPHA") or -1.0))
469243      counts = {o: sum(1 for c in ledger if c["outcome"] == o) for o in _V383_OUTCOMES}
469244      by_how = {h: sum(1 for c in ledger if c["how"] == h) for h in _V383_HOW}
469245      by_side = {s: {o: sum(1 for c in ledger if c["side"] == s and c["outcome"] == o) for o in _V383_OUTCOMES} for s in ("reflexo", "face")}
469246      n_in_rule = sum(1 for c in ledger if c["in_rule"]); n_beside = len(ledger) - n_in_rule
469247      counts_in_rule = {o: sum(1 for c in ledger if c["in_rule"] and c["outcome"] == o) for o in _V383_OUTCOMES}
469248      n_with_key = sum(1 for c in ledger if c["core_key"]); n_token_ok = sum(1 for c in ledger if c["core_key"] and c["token_in_core_verdict"])
469249      all_outcomes_ok = all(c["outcome_ok"] for c in ledger); all_pre_ok = all(c["matches_preregistration"] for c in ledger) and len(pr_cob) == len(ledger)
469250      r4 = next((c for c in ledger if c["id"] == "R4"), {}); r4set = (r4.get("numbers_read") or {}).get("conjunto_congelado") or []
469251      # a MESMA fonte do degrau experimental do gate (4a verificacao, nota opcional): o gate le as bandeiras independent_v3_* do experiment_feed do V11
469252      # (prove_qg_closure_gate(..., independent_rite=void_floor_v11)); aqui se confere, no core, que cada bandeira do alimentador esta no degrau com o mesmo valor
469253      qce = (core.get("qg_closure") or {}).get("experiment_flags") or {}; vff = (core.get("void_floor_v11") or {}).get("experiment_feed") or {}
469254      r4_feeds_gate = bool(vff) and all(k in qce and qce.get(k) == (v is True) for k, v in vff.items())
469255      r3 = next((c for c in ledger if c["id"] == "R3"), {}); r3n = r3.get("numbers_read") or {}
469256      f2 = next((c for c in ledger if c["id"] == "F2"), {}); f2n = f2.get("numbers_read") or {}
469257      f4 = next((c for c in ledger if c["id"] == "F4"), {}); f4n = f4.get("numbers_read") or {}
469258      f3a = next((c for c in ledger if c["id"] == "F3a"), {}); f3an = f3a.get("numbers_read") or {}
469259      fsn_src = _v383_final_step_name_from_source(src_loc)
469260      gate_now = str(((core.get("qg_closure") or {}).get("verdict")) or "")
469261      gate_unchanged = "CURRENT_STATE_TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE" in gate_now
469262      tmr = core.get("the_matrix_rule_v381") or {}
469263      all_strings = ([s for row in _V383_LEDGER_INPUT for s in row if isinstance(s, str)] + [s for row in _V383_ECHO_ROUTES for s in row if isinstance(s, str)]
469264                     + list(_V383_READINGS_RATIFIED.values()) + list(_V383_CORRECTIONS_BESIDE.values()) + [_V383_STATUTE, _V383_FINAL_STEP_NAME, _V383_OPTION_CHOSEN]
469265                     + [str(v) for v in _V383_PREREG.values() if isinstance(v, str)])
469266      num = [
469267          ("RUNTIME (teste): a REGRA -- beta do core (%.12f) = alpha.sqrt(e) (%.12f) a 1e-9 relativo; nenhuma cobranca a altera (a lista do livro nao entra no calculo)" % (beta, law),
469268           beta > 0 and alpha > 0 and abs(law / beta - 1.0) < 1e-9),
469269          ("RUNTIME (identidade de sanidade, nao teste): a OTICA em theta_M = %.9f rad -- cos^2 = %.12f = 1 - beta (a face: o pagamento); sin^2 = %.12f = beta (o reflexo: o custo); soma = 1" % (theta_m, face_w, refl_w),
469270           beta > 0 and abs(face_w - (1.0 - beta)) < 1e-12 and abs(refl_w - beta) < 1e-12 and abs(face_w + refl_w - 1.0) < 1e-12),
469271          ("RUNTIME (identidade de sanidade, nao teste): a cobranca continua em t = 1, g = 1 -- transmitido e^{-beta} = %.9f; cobrado 1 - e^{-beta} = %.9f; soma = 1; viscosidade beta.g = %.12f" % (transmitted_1, charged_1, viscosity_g1),
469272           beta > 0 and 0.0 < transmitted_1 < 1.0 and 0.0 < charged_1 < 1.0 and abs(transmitted_1 + charged_1 - 1.0) < 1e-12 and abs(viscosity_g1 - beta) < 1e-15),
469273          ("RUNTIME (identidade de sanidade, dita): as DUAS leis homonimas sao distintas -- no angulo cos^2 theta_M = 1 - beta (TheDeathOfTheSignal.transmitted em n = 1); no fluxo e^{-beta}; diferem por %.3e ~ beta^2/2 = %.3e" % (angle_vs_flow, beta * beta / 2.0),
469274           beta > 0 and abs(angle_vs_flow - beta * beta / 2.0) < 1e-6),
469275          ("RUNTIME (R2, o poder em numero, dito): tau* = t_Planck = %.4e s (de hbar, G, c do programa); Gamma(100 Hz) = (1/2) beta tau* omega^2 = %.3e s^-1; acumulado sobre 1 Gpc = %.3e -- sem poder: o desfecho honesto e AWAITING (a ordem ~1e-40 s^-1 dita na correcao do R6 e conferida aqui)" % (t_planck, gamma_100hz, gamma_acc_1gpc),
469276           beta > 0 and 1e-45 < t_planck < 1e-43 and 1e-41 < gamma_100hz < 1e-39 and 0.0 < gamma_acc_1gpc < 1e-10),
469277          ("RUNTIME (cruzamento real): o PRE-REGISTRO DOS DOIS LADOS V1.4 lido por bytes -- JSON sha256 %s e MD sha256 %s = os lidos pelo gerador do candidato; identificador %s; %d cobrancas" % (
469278              (pr["sha256"].get("json") or "AUSENTE")[:16], (pr["sha256"].get("md") or "AUSENTE")[:16], str((pr["json"] or {}).get("identificador")), len(pr_cob)),
469279           pr_ok and (pr["json"] or {}).get("identificador") == _V383_PREREG["identificador"] and len(pr_cob) == len(_V383_LEDGER_INPUT) and len(_V383_LEDGER_INPUT) == 11),
469280          ("RUNTIME (cruzamento real): as %d cobrancas -- %d com chave e token no veredito do core, do modulo ou aninhado (%d/%d); desfechos LIDOS: %d por token, %d por numero com a regra dita, %d declarados (sem numero); todos iguais ao pre-registro V1.4 (%d/%d); contagens %s; na regra %d (%s) / ao lado %d" % (
````
