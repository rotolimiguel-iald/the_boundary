<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 498 de 542 · reading edition, part 498 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 455.486 a 456.549 do um.py; bytes [80694732, 80767113) da fonte (o original exato desta faixa: `curl -L -r 80694732-80767112 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v394_finite` (l. 455.535), `_v394_matrix` (l. 455.549), `_v394_geometry` (l. 455.561), `_v394_read` (l. 455.578), `_v394_channel` (l. 455.583), `_v394_rule` (l. 455.599), `_v394_clock_modulus` (l. 455.612), `_v394_clock_phase` (l. 455.624), `_v394_independent_liouvillian` (l. 455.636), `v394_time_frequency_checks` (l. 455.648), `tempo_frequencia_v394` (l. 455.769), `_v394_article_tex` (l. 455.810) e mais 5
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0497.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0499.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0498.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
455486      or choose a physical kappa. The same proper time t uses dissipative u=t/P
455487      and oriented modular parameter s=-t/P; no negative diffusion is introduced.
455488      """
455489      import math
455490      ground = v394_physical_parameters(V0_J, V0_J, hbar_J_s, alpha)
455491      clock = v394_kms_clock(ground, kappa_s_inv)
455492      period = clock["kms_period_s"]
455493      x = _v394_finite_real("P_Omega", period*ground["Omega_rad_s"], positive=True)
455494      low_k = _v394_finite_real("K_rho_low", math.log1p(math.exp(-2*x)), positive=True)
455495      high_k = _v394_finite_real("K_rho_high", 2*x+low_k, positive=True)
455496      low_energy = _v394_finite_real("density_energy_low_J", (ground["hbar_J_s"]/period)*low_k, positive=True)
455497      origin = _v394_finite_real("Eref_Gibbs_J", ground["V0_J"]+low_energy, positive=True)
455498      if origin <= ground["V0_J"]:
455499          raise V394PhysicalContractError("Gibbs energy offset is below float resolution; use higher precision")
455500      result = v394_physical_parameters(ground["V0_J"], origin, ground["hbar_J_s"], ground["alpha"])
455501      # Preserve the small eigenvalue directly; subtracting the rounded center
455502      # from V0 lost 1.40e-10 relative precision in the preregistered R1 check.
455503      # The scientific tolerance is unchanged. Derive all anchored quantities
455504      # from the same positive density spectrum, without cancellation.
455505      high_energy = _v394_finite_real("density_energy_high_J", 2*ground["V0_J"]+low_energy, positive=True)
455506      root_sum = math.sqrt(low_k)+math.sqrt(high_k)
455507      root_ratio = _v394_finite_real("density_root_ratio", (2*x/root_sum)/root_sum, positive=True)
455508      gamma = _v394_finite_real("density_gamma", ground["beta"]*ground["Omega_rad_s"]*root_ratio, positive=True)
455509      result["gamma_s_inv"] = gamma
455510      result["root_rate_ratio"] = root_ratio
455511      result["tau_eff_s"] = _v394_finite_real("density_tau_eff", root_ratio/(2*ground["Omega_rad_s"]), positive=True)
455512      result["echo_dt_s"] = _v394_finite_real("density_echo_dt", -math.log(ground["eta"])/gamma, positive=True)
455513      result["energies_J"] = [low_energy, high_energy]
455514      result["energy_representation"] = {
455515          "exact_from_state": "(hbar/P)*K_rho eigenvalues; low computed directly, high=low+2V0",
455516          "center_is_rounded_presentation": True,
455517          "rounded_endpoints_coincide": low_energy==high_energy,
455518          "scientific_tolerance_unchanged": True,
455519      }
455520      result["energy_origin_selection"] = "Hpos = (hbar/P)*(-log rho_Gibbs); rho_Gibbs fixed by Hg and specified kappa"
455521      result["energy_origin_statute"] = "DERIVED_IN_FINITE_GIBBS_INSTANCE; GIBBS_AND_CLOCK_CHOICE_EXPLICIT"
455522      result["density_surprise_eigenvalues"] = [low_k,high_k]
455523      result["kms_clock"] = clock
455524      result["dissipative_time_conversion"] = "u=t/P >=0; modular orientation s=-t/P"
455525      result["scope"] = "FINITE_GIBBS_ROOT_CONTRACT__NOT_MINUS_LOG_DELTA__NO_UNIVERSAL_CALIBRATION"
455526      return result
455527  
455528  """Continuous time, frequency and graviton reading in the explicit M2 model.
455529  
455530  This source is intended to be embedded in the isolated um.py v394 candidate.
455531  Synthetic calculations verify a specified finite model, not observed nature.
455532  The operator's inscriptions are embedded separately with their own provenance.
455533  """
455534  
455535  def _v394_finite(value, name, positive=False, nonnegative=False):
455536      import math
455537      import numbers
455538      if isinstance(value, bool) or not isinstance(value, numbers.Real):
455539          raise ValueError(name + ": finite real scalar required, not boolean")
455540      value = float(value)
455541      if not math.isfinite(value):
455542          raise ValueError(name + ": nonfinite scalar")
455543      if positive and value <= 0:
455544          raise ValueError(name + ": positive scalar required")
455545      if nonnegative and value < 0:
455546          raise ValueError(name + ": nonnegative scalar required")
455547      return value
455548  
455549  def _v394_matrix(value, name, density=False):
455550      import numpy as np
455551      a = np.asarray(value, dtype=complex)
455552      if a.shape != (2, 2) or not np.isfinite(a).all():
455553          raise ValueError(name + ": finite 2 by 2 matrix required")
455554      if density:
455555          if np.linalg.norm(a-a.conj().T) > 1e-11 or abs(np.trace(a)-1) > 1e-11:
455556              raise ValueError(name + ": Hermitian trace-one state required")
455557          if np.linalg.eigvalsh(a).min() < -1e-11:
455558              raise ValueError(name + ": positive state required")
455559      return a
455560  
455561  def _v394_geometry():
455562      import numpy as np
455563      i = np.eye(2, dtype=complex)
455564      x = np.array([[0, 1], [1, 0]], dtype=complex)
455565      y = np.array([[0, -1j], [1j, 0]], dtype=complex)
455566      k = np.array([[0, 1], [-1, 0]], dtype=complex)
455567      ep = np.array([1, 1j], dtype=complex)
455568      em = np.conj(ep)
455569      pp, pm = np.outer(ep, ep.conj())/2, np.outer(em, em.conj())/2
455570      hp, hm = np.outer(ep, ep), np.outer(em, em)
455571      c = np.diag([1, 1j])
455572      original = np.array([1, 1j])/np.sqrt(2)
455573      state = c @ original
455574      return dict(I=i, X=x, Y=y, K=k, C=c, Pplus=pp, Pminus=pm,
455575                  hplus=hp, hminus=hm, plus=ep/np.sqrt(2), minus=em/np.sqrt(2),
455576                  rho0=np.outer(state, state.conj()))
455577  
455578  def _v394_read(a):
455579      a = _v394_matrix(a, "reading input")
455580      g = _v394_geometry()
455581      return g['Pplus'] @ a @ g['Pplus'] + g['Pminus'] @ a @ g['Pminus']
455582  
455583  def _v394_channel(a, t, omega, gamma):
455584      import math
455585      a = _v394_matrix(a, "channel input")
455586      t = _v394_finite(t, 'time', nonnegative=True)
455587      omega = _v394_finite(omega, 'angular frequency', positive=True)
455588      gamma = _v394_finite(gamma, 'rate', nonnegative=True)
455589      angle = omega*t
455590      exposure = gamma*t
455591      if not math.isfinite(angle) or not math.isfinite(exposure):
455592          raise ValueError('derived angle or exposure overflow')
455593      g = _v394_geometry()
455594      unitary = math.cos(angle)*g['I'] + math.sin(angle)*g['K']
455595      reading = _v394_read(a)
455596      out = unitary @ (reading + math.exp(-exposure)*(a-reading)) @ unitary.conj().T
455597      return _v394_matrix(out, 'channel output')
455598  
455599  def _v394_rule(state, target, tolerance=1e-10):
455600      import numpy as np
455601      state = _v394_matrix(state, 'state', density=True)
455602      target = _v394_matrix(target, 'target', density=True)
455603      tolerance = _v394_finite(tolerance, 'rule tolerance', positive=True)
455604      if tolerance > 1e-6:
455605          raise ValueError('rule tolerance exceeds pinned ceiling')
455606      if np.linalg.norm(_v394_read(target)-target) > tolerance:
455607          raise ValueError('target is not a fixed reading')
455608      residual = float(np.linalg.norm(_v394_read(state)-target))
455609      return {'admitted': residual <= tolerance, 'residual': residual,
455610              'tolerance': tolerance, 'target_fixed_before_evolution': True}
455611  
455612  def _v394_clock_modulus(c0, c1, gamma):
455613      import math
455614      import numbers
455615      gamma = _v394_finite(gamma, 'rate for modulus clock', positive=True)
455616      for z in (c0, c1):
455617          if isinstance(z, bool) or not isinstance(z, numbers.Complex) or not math.isfinite(z.real) or not math.isfinite(z.imag) or abs(z) == 0:
455618              raise ValueError('nonzero finite coherence required')
455619      result = -(math.log(abs(c1))-math.log(abs(c0)))/gamma
455620      if not math.isfinite(result) or result < -1e-10/gamma:
455621          raise ValueError('coherence does not represent forward decay')
455622      return max(0., result)
455623  
455624  def _v394_clock_phase(phase_lift, omega):
455625      # phase_lift is an explicitly unwrapped phase difference, not principal Arg.
455626      phase_lift = _v394_finite(phase_lift, 'unwrapped phase difference')
455627      omega = _v394_finite(omega, 'angular frequency', positive=True)
455628      if phase_lift < 0:
455629          raise ValueError('positive-helicity forward phase lift required')
455630      result = (phase_lift/omega)*0.5 if phase_lift <= omega else (phase_lift*0.5)/omega
455631      import math
455632      if not math.isfinite(result) or (phase_lift > 0 and result <= 0):
455633          raise ValueError('phase clock overflow or underflow')
455634      return result
455635  
455636  def _v394_independent_liouvillian(energies_j, v0_j, hbar_js, beta):
455637      import numpy as np
455638      lo, hi = energies_j
455639      g = _v394_geometry()
455640      h = lo*g['Pplus'] + hi*g['Pminus']
455641      jump = (beta/hbar_js)**.5 * (lo**.5*g['Pplus'] + hi**.5*g['Pminus'])
455642      gram = jump.conj().T @ jump
455643      eye = g['I']
455644      return (-1j/hbar_js*(np.kron(eye, h)-np.kron(h.T, eye))
455645              + np.kron(jump.conj(), jump)
455646              - .5*np.kron(eye, gram)-.5*np.kron(gram.T, eye))
455647  
455648  def v394_time_frequency_checks(parameter_function, alpha, hbar):
455649      """Numerically cross-check matrix law against independently exponentiated GKLS.
455650  
455651      The caller supplies the independently typed physical-parameter constructor.
455652      Values are synthetic reference energies, never fitted to observed data.
455653      """
455654      import math
455655      import numpy as np
455656      from scipy.linalg import expm
455657      g = _v394_geometry()
455658      checks = []
455659      maxima = {}
455660      def check(name, condition, residual=None, tolerance=None):
455661          ok = bool(condition)
455662          if residual is not None:
455663              ok = ok and math.isfinite(float(residual))
455664          checks.append(dict(name=name, ok=ok, residual=residual, tolerance=tolerance))
455665      def close(name, a, b, tol=2e-10):
455666          r = float(np.linalg.norm(a-b))
455667          check(name, r <= tol, r, tol)
455668          maxima[name.split(':')[0]] = max(r, maxima.get(name.split(':')[0], 0.))
455669      close('matrix:C_X_Cstar',g['C']@g['X']@g['C'].conj().T,g['Y'])
455670      close('matrix:C_Px_Cstar',g['C']@((g['I']+g['X'])/2)@g['C'].conj().T,g['Pplus'])
455671      close('matrix:graviton_factor',g['hplus']@g['hminus']/4,g['Pplus'])
455672      close('matrix:tensor_square_is_not_matrix_square',g['hplus']@g['hplus'],np.zeros((2,2)))
455673      close('matrix:state_transport',g['rho0'],(g['I']-g['X'])/2)
455674      close('matrix:fixed_target',_v394_read(g['rho0']),g['I']/2)
455675      target = g['I']/2  # Pinned independently of outputs.
455676      rng=np.random.default_rng(20261015)
455677      states=[g['rho0'],g['Pplus'],g['Pminus'],target]
455678      for _ in range(8):
455679          z=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)); rho=z@z.conj().T
455680          states.append(rho/np.trace(rho))
455681      summaries=[]
455682      for omega_ref in (.25,1.,3.,10.):
455683          for offset in (1.,2.,100.):
455684              p=parameter_function(omega_ref*hbar,offset*omega_ref*hbar,hbar,alpha)
455685              omega=p['Omega_rad_s']; gamma=p['gamma_s_inv']; beta=p['beta']
455686              label=f'{omega_ref}:{offset}'
455687              check('physical:beta_runtime:'+label,abs(beta-alpha*math.sqrt(math.e))<1e-16)
455688              # Fixed reference time t=1/Omega, not a fitted energy/time datum.
455689              v0=omega_ref*hbar
455690              hg=1j*v0*g['K']
455691              close('hamiltonian:transport:'+label,g['C']@(-v0*g['X'])@g['C'].conj().T/hbar,hg/hbar)
455692              liouv=_v394_independent_liouvillian(p['energies_J'],v0,hbar,beta)
455693              check('physical:rate_bound:'+label,0<gamma/(2*omega)<=beta/2+1e-14)
455694              if offset==1: close('physical:ground_rate:'+label,gamma, beta*omega)
455695              tgrid=[0.,.2/omega,1/omega,2*math.pi/omega,10/omega,40/omega]
455696              max_ind=0.
455697              for j,t in enumerate(tgrid):
455698                  for i,rho in enumerate(states):
455699                      y=_v394_channel(rho,t,omega,gamma)
455700                      independent=(expm(t*liouv)@rho.reshape(-1,order='F')).reshape((2,2),order='F')
455701                      max_ind=max(max_ind,float(np.linalg.norm(y-independent)))
455702                      close('gkls:'+label+f':{j}:{i}',y,independent)
455703                      close('reading:'+label+f':{j}:{i}',_v394_read(y),_v394_read(rho))
455704                      close('semigroup:'+label+f':{j}:{i}',_v394_channel(_v394_channel(rho,t*.37,omega,gamma),t*.63,omega,gamma),y)
455705                      close('trace:'+label+f':{j}:{i}',np.trace(y),1.)
455706                      check('positivity:'+label+f':{j}:{i}',float(np.linalg.eigvalsh(y).min())>=-1e-10)
455707                      close('energy:'+label+f':{j}:{i}',np.trace((hg/v0)@y),np.trace((hg/v0)@rho))
455708                  c0=g['plus'].conj()@g['rho0']@g['minus']
455709                  c1=g['plus'].conj()@_v394_channel(g['rho0'],t,omega,gamma)@g['minus']
455710                  expected=np.exp((-gamma+2j*omega)*t)*c0
455711                  close('coherence:'+label+f':{j}',c1,expected)
455712                  close('clock_modulus:'+label+f':{j}',_v394_clock_modulus(c0,c1,gamma)*omega,t*omega,tol=1e-8)
455713                  close('clock_phase:'+label+f':{j}',_v394_clock_phase(2*omega*t,omega)*omega,t*omega,tol=1e-11)
455714                  check('rule:admit:'+label+f':{j}',_v394_rule(_v394_channel(g['rho0'],t,omega,gamma),target)['admitted'])
455715                  check('rule:reject:'+label+f':{j}',not _v394_rule(_v394_channel(g['rho0'],t,omega,gamma),g['Pplus'])['admitted'])
455716              echo_dt=p['echo_dt_s'];eta=p['eta']
455717              close('echo:continuous_coherence_factor:'+label,math.exp(-gamma*echo_dt),eta,tol=1e-12)
455718              raw=np.array([[.2,.3+.4j],[-.7+.5j,1.2]],dtype=complex)
455719              for mode,sign in ((g['hplus'],1),(g['hminus'],-1)):
455720                  got=(liouv@mode.reshape(-1,order='F')).reshape((2,2),order='F')
455721                  close('generator:mode:'+label+':'+str(sign),got/omega,((-gamma+sign*2j*omega)*mode)/omega)
455722              t=1/omega
455723              choi=np.zeros((4,4),dtype=complex)
455724              for a in range(2):
455725                  for b in range(2):
455726                      e=np.zeros((2,2),dtype=complex);e[a,b]=1
455727                      choi+=np.kron(e,_v394_channel(e,t,omega,gamma))
455728              check('choi:'+label,float(np.linalg.eigvalsh(choi).min())>=-1e-10)
455729              close('nonmultiplicative:correct_factor:'+label,
455730                    _v394_channel(g['hplus'],t,omega,gamma)@_v394_channel(g['hminus'],t,omega,gamma)/4,
455731                    math.exp(-2*gamma*t)*g['Pplus'])
455732              check('nonmultiplicative:counterexample:'+label,
455733                    np.linalg.norm(_v394_channel(g['hplus'],t,omega,gamma)@_v394_channel(g['hminus'],t,omega,gamma)/4-g['Pplus'])>1e-8)
455734              check('fixed_space:dimension2:'+label,int(np.count_nonzero(np.linalg.svd(liouv/omega,compute_uv=False)<1e-10))==2)
455735              long_t=12/gamma
455736              close('decay:asymptotic_norm:'+label,
455737                    np.linalg.norm(_v394_channel(g['rho0'],long_t,omega,gamma)-target),
455738                    math.exp(-12)*np.linalg.norm(g['rho0']-target),tol=1e-12)
455739              pp=parameter_function(2*v0,2*offset*v0,hbar,alpha)
455740              close('clock:rescaling:'+label,_v394_channel(raw,t,omega,gamma),
455741                    _v394_channel(raw,t/2,pp['Omega_rad_s'],pp['gamma_s_inv']))
455742              summaries.append(dict(omega_rad_s=omega,offset_ratio=offset,gamma_s_inv=gamma,
455743                                    echo_dt_s=echo_dt,gamma_over_relative_frequency=gamma/(2*omega),max_gkls_residual=max_ind))
455744      close('clock_phase:overflow_avoided',_v394_clock_phase(1e308,1e308),.5)
455745      # Controls test genuine failures, independent of the main verdict.
455746      def refused(name,fn):
455747          try: fn()
455748          except (ValueError,TypeError,OverflowError): check(name,True)
455749          else: check(name,False)
455750      for bad in (True,float('nan'),float('inf'),-1):
455751          refused('negative_input:time:'+repr(bad),lambda bad=bad:_v394_channel(g['rho0'],bad,1.,.1))
455752          refused('negative_input:rate:'+repr(bad),lambda bad=bad:_v394_channel(g['rho0'],1.,1.,bad))
455753      refused('clock_phase:unrepresentable',lambda:_v394_clock_phase(1.,5e-324))
455754      refused('clock_phase:underflow',lambda:_v394_clock_phase(5e-324,1e308))
455755      refused('negative_input:zero_coherence',lambda:_v394_clock_modulus(0j,.2j,.1))
455756      refused('negative_input:zero_rate_clock',lambda:_v394_clock_modulus(.3j,.2j,0))
455757      refused('negative_input:increasing_coherence',lambda:_v394_clock_modulus(.1j,.2j,.1))
455758      refused('negative_input:nonfixed_target',lambda:_v394_rule(g['rho0'],g['rho0']))
455759      close('zero_rate:no_convergence',np.linalg.norm(_v394_channel(g['rho0'],7.,1.,0.)-target),np.linalg.norm(g['rho0']-target))
455760      # Same samples, different intermediate phases: a negative uniqueness control.
455761      tstep=.7;omega=1.;alias=omega+math.pi/tstep
455762      close('alias:sample_agrees',_v394_channel(g['rho0'],tstep,omega,.1),_v394_channel(g['rho0'],tstep,alias,.1))
455763      check('alias:between_samples_differs',np.linalg.norm(_v394_channel(g['rho0'],tstep/2,omega,.1)-_v394_channel(g['rho0'],tstep/2,alias,.1))>.1)
455764      return {'passed':all(c['ok'] for c in checks),'checks':checks,'check_count':len(checks),
455765              'failed':[c for c in checks if not c['ok']],'maxima':maxima,'parameter_cases':summaries,
455766              'scope':'Synthetic M2 calculation with explicit positive energy reference. No observed data, no universal atomic identification.',
455767              'gate_changed':False}
455768  
455769  def tempo_frequencia_v394(core):
455770      """Actual v394 consumer: formal evidence and runtime jointly determine verdict."""
455771      import hashlib
455772      report=core.get('kernel_formalization') or {}
455773      axioms=report.get('axiom_report') or {}
455774      trio={'propext','Classical.choice','Quot.sound'}
455775      required=_V394_FORMAL_CONTRACT['theorems']
455776      expected=_V394_FORMAL_CONTRACT['expected_ladder']
455777      ladder=core.get('external_ladder') or {}
455778      clean=ladder.get('n_theorems_clean'); counted=ladder.get('n_theorems_expected')
455779      exact_ladder=(type(expected) is int and type(clean) is int and type(counted) is int
455780                    and clean == counted == expected)
455781      formal=bool(required) and report.get('all_verified') is True and exact_ladder
455782      per={}
455783      for theorem in required:
455784          values=axioms.get(theorem)
455785          per[theorem]=isinstance(values,list) and all(isinstance(x,str) for x in values) and set(values)<=trio
455786          formal=formal and per[theorem]
455787      embedded={}
455788      for rel,sha in _V394_FORMAL_CONTRACT['source_sha256'].items():
455789          body=_EMBEDDED_KERNEL_FILES.get(rel)
455790          embedded[rel]=isinstance(body,str) and hashlib.sha256(body.encode('utf-8')).hexdigest()==sha
455791      formal=formal and bool(embedded) and all(embedded.values())
455792      inscriptions={k:hashlib.sha256(v['text'].encode('utf-8')).hexdigest()==v['sha256'] for k,v in _V394_INSCRIPTIONS.items()}
455793      if not formal or not inscriptions or not all(inscriptions.values()):
455794          out={'all_verified':False,'verdict':'TGL_TIME_FREQUENCY_V394__REFUSED_FORMAL_OR_SOURCE_EVIDENCE__GATE_UNMOVED',
455795               'exact_ladder':exact_ladder,'formal_theorems':per,'embedded_sources':embedded,'inscriptions':inscriptions,'runtime_executed':False,'does_not_gate_core':True}
455796      else:
455797          try:
455798              result=v394_time_frequency_checks(v394_physical_parameters,SEALED_CODATA_ALPHA,HBAR_EXACT)
455799              ok=result['passed']
455800              out={'all_verified':ok,'verdict':'TGL_TIME_FREQUENCY_V394__'+('DERIVED_M2_CONTINUOUS_FLOW_AND_CLOCK' if ok else 'RUNTIME_CHECK_FAILED')+'__GATE_UNMOVED',
455801                   'exact_ladder':exact_ladder,'formal_theorems':per,'embedded_sources':embedded,'inscriptions':inscriptions,'runtime_executed':True,
455802                   'runtime':result,'does_not_gate_core':True,
455803                   'scope':'Compiled finite-model composition and synthetic GKLS verification; physical inputs and sector-identification limits remain explicit.'}
455804          except Exception as exc:
455805              out={'all_verified':False,'verdict':'TGL_TIME_FREQUENCY_V394__RUNTIME_ERROR__GATE_UNMOVED','error':repr(exc),
455806                   'exact_ladder':exact_ladder,'formal_theorems':per,'runtime_executed':True,'does_not_gate_core':True}
455807      core['tempo_frequencia_v394']=out
455808      return out
455809  
455810  def _v394_article_tex(text, core, lang):
455811      """Append the actual current-run result and scoped mathematics in both languages."""
455812      out = core.get('tempo_frequencia_v394') or {}
455813      pt = lang == 'pt'
455814      title = 'Tempo, frequencia e leitura gravitacional: composicao v394' if pt else 'Time, frequency and gravitational reading: v394 composition'
455815      def esc(value):
455816          replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
455817          return ''.join(replacements.get(ch, ch) for ch in str(value))
455818      block = '\n\\section*{' + title + '}\n'
455819      block += ('Resultado desta rodada: ' if pt else 'Result of this run: ') + esc(out.get('verdict', 'NOT_RUN')) + '.\n\n'
455820      block += (r'No modelo $M_2$, a conjugacao $C=\mathrm{diag}(1,i)$ realiza a ponte espectral: $H_g=CH_{lig}C^\dagger=iV_0K$, $\Omega=V_0/\hbar$. O fluxo continuo e seu relogio sao derivados para estes objetos. ' if pt else
455821                r'In the $M_2$ model, conjugation $C=\mathrm{diag}(1,i)$ realizes the spectral bridge: $H_g=CH_{lig}C^\dagger=iV_0K$, $\Omega=V_0/\hbar$. The continuous flow and its clock are derived for these objects. ')
455822      block += r'\[T_t(X)=U_t\{E_g(X)+e^{-\gamma t}[X-E_g(X)]\}U_t^\dagger,\qquad E_gT_t=E_g.\]' + '\n'
455823      block += r'\[c(t)=e^{(-\gamma+2i\Omega)t}c(0),\qquad\Delta t=\frac{\Delta\phi}{2\Omega}=-\frac{\log|c(t_2)/c(t_1)|}{\gamma}.\]' + '\n'
455824      block += ('As duas leituras de tempo exigem coerencia nao nula, gamma positivo e fase levantada. O espaco fixo tem dimensao complexa dois. A fase isolada admite alias; leitura preservada nao e preservacao de todo produto.\n\n' if pt else
455825                'The two clock readings require nonzero coherence, positive gamma and a lifted phase. The fixed space has complex dimension two. A single phase admits aliases; preserved reading does not preserve every product.\n\n')
455826      block += r'\[H_{pos}=E_{ref}I+H_g,\quad E_{ref}\ge V_0,\quad\gamma=\frac{\beta}{2\hbar}\left(\sqrt{E_{ref}+V_0}-\sqrt{E_{ref}-V_0}\right)^2.\]' + '\n'
455827      block += ('A referencia energetica e parte do contrato fisico. O caso Eref=V0 e uma instancia matematica, nao uma nova identificacao atomica universal. Os calculos sao sinteticos; nao acreditam a natureza e nao alteram o gate.\n\n' if pt else
455828                'The energy reference is part of the physical contract. Eref=V0 is a mathematical instance, not a new universal atomic identification. Calculations are synthetic; they neither credit nature nor change the gate.\n\n')
455829      block += ('Cunhagens do operador, preservadas na lingua original [INPUT/ONTO]:\n' if pt else 'Operator inscriptions, preserved in their original language [INPUT/ONTO]:\n')
455830      for record in _V394_INSCRIPTIONS.values():
455831          block += '\\begin{quote}\n' + esc(record['text']) + '\n\\end{quote}\n'
455832      quadratic = core.get('regra_quadratica_v394') or {}
455833      block += ('Regra quadratica desta rodada: ' if pt else 'Quadratic rule in this run: ') + esc(quadratic.get('verdict', 'NOT_RUN')) + '.\n'
455834      block += r'\[r_A(X)=\operatorname{Tr}[(E_gX-A)^\dagger(E_gX-A)],\quad r_A(X)=0\iff E_gX=A,\quad r_A(T_tX)=r_A(X).\]' + '\n'
455835      block += ('O residuo testa correspondencia da leitura com uma ancora fixada; e constante no fluxo e nao identifica estados brutos diferentes. O plano de polarizacao e a imagem de Eg sao objetos distintos.\n' if pt else 'The residual tests correspondence with a fixed anchor; it is constant along the flow and does not identify distinct raw states. The polarization plane and the image of Eg are distinct objects.\n')
455836      network = core.get('rede_fock_v394') or {}
455837      block += ('Rede Fock nesta rodada: ' if pt else 'Fock network in this run: ') + esc(network.get('verdict', 'NOT_RUN')) + '.\n'
455838      block += ('Na mesma Fock, o Tomita real, seu quadrado e o fluxo modular foram ligados a Gamma(B0(-2 pi t)); KMS da cunha e fornecido por termo. Campos de Segal essencialmente auto-adjuntos e representacao escalar de Lorentz foram construidos. Rede global de helicidade, traco escalado e fonte Maxwell conjuntos continuam abertos. Resultados de versoes anteriores preservam seus alcances historicos.\n' if pt else 'On the same Fock, the actual Tomita, its square and modular flow are identified with Gamma(B0(-2 pi t)); wedge KMS is a theorem. Essentially self-adjoint Segal fields and the scalar Lorentz representation are constructed. The joint global helicity net, scaled trace and Maxwell source remain open. Earlier-version results retain their historical scope.\n')
455839      assert text.count(r'\end{document}') == 1, 'article boundary missing or ambiguous'
455840      return text.replace(r'\end{document}', block + '\n' + r'\end{document}')
455841  
455842  _V394_QUADRATIC_CONTRACT = {'theorems': ['TGLExt.RuleQuadraticResidual.accepted_along_flow',
455843                'TGLExt.RuleQuadraticResidual.anchor_fixed',
455844                'TGLExt.RuleQuadraticResidual.changed_anchor_rejected',
455845                'TGLExt.RuleQuadraticResidual.changed_anchor_residual',
455846                'TGLExt.RuleQuadraticResidual.impossible_anchor_positive',
455847                'TGLExt.RuleQuadraticResidual.inhabited_and_discriminating',
455848                'TGLExt.RuleQuadraticResidual.inscription_has_zero_residual',
455849                'TGLExt.RuleQuadraticResidual.inscription_residual_zero_iff',
455850                'TGLExt.RuleQuadraticResidual.purityR_nonnegative',
455851                'TGLExt.RuleQuadraticResidual.purityR_zero_iff',
455852                'TGLExt.RuleQuadraticResidual.residual_flow',
455853                'TGLExt.RuleQuadraticResidual.residual_nonnegative',
455854                'TGLExt.RuleQuadraticResidual.residual_positive_iff',
455855                'TGLExt.RuleQuadraticResidual.residual_time_continuous',
455856                'TGLExt.RuleQuadraticResidual.residual_time_derivative_zero',
455857                'TGLExt.RuleQuadraticResidual.residual_zero_iff',
455858                'TGLExt.RuleQuadraticResidual.transported_accepted',
455859                'TGLExt.RuleQuadraticResidual.transported_is_not_anchor'],
455860   'source_sha256': {'TGLExt/RuleQuadraticResidual.lean': '37d842d4ad156bc35580732ca4a70f44b4bfe132d11ca1d896e0b7d209339149'},
455861   'expected_ladder': 47015,
455862   'baseline_candidate': {'path': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\base_v393\\um.py',
455863                          'sha256': '18be2ddb06c60f9037b1efecb72034e6a0c9409b0d3900452fd9d186cf4905c0',
455864                          'bytes': 35606254}}
455865  
455866  """Consumer for the proved M2 reading residual; all tests are synthetic."""
455867  
455868  def _v394_quadratic_residual(state, target):
455869      import math
455870      import numpy as np
455871      state = _v394_matrix(state, 'quadratic state')
455872      target = _v394_matrix(target, 'quadratic target')
455873      delta = _v394_read(state) - target
455874      with np.errstate(over='ignore', invalid='ignore'):
455875          value = float(np.vdot(delta, delta).real)
455876      if not math.isfinite(value) or value < 0:
455877          raise ValueError('unrepresentable quadratic residual')
455878      return value
455879  
455880  def v394_quadratic_checks():
455881      """Check the compiled reading law, including false and impossible targets.
455882  
455883      A zero criterion in Lean is exact. Floating point uses the fixed squared
455884      tolerance below and never promotes numerical closeness to exact equality.
455885      The residual is constant along this flow, not a dissipative progress score.
455886      """
455887      import math
455888      import numpy as np
455889      g = _v394_geometry()
455890      target = g['I'] / 2
455891      tol = 2e-10
455892      rule_tol = 1e-10
455893      checks = []
455894  
455895      def close(name, left, right, tolerance=tol):
455896          error = float(np.linalg.norm(np.asarray(left)-np.asarray(right)))
455897          checks.append({'name': name, 'ok': math.isfinite(error) and error <= tolerance,
455898                         'error': error, 'tolerance': tolerance})
455899  
455900      def check(name, value):
455901          checks.append({'name': name, 'ok': bool(value)})
455902  
455903      close('concrete:accepted', _v394_quadratic_residual(g['rho0'], target), 0)
455904      close('concrete:rejected_half', _v394_quadratic_residual(g['rho0'], g['Pplus']), .5)
455905      check('concrete:distinct_raw_state', np.linalg.norm(g['rho0']-target) > .5)
455906      close('noninjective:same_reading', _v394_read(g['rho0']), _v394_read(target))
455907      close('polarization:is_not_reading_image', _v394_read(g['hplus']), np.zeros((2, 2)))
455908      close('impossible_target:lower_bound_at_projection',
455909            _v394_quadratic_residual(target, g['rho0']), .5)
455910      rng = np.random.default_rng(2026101501)
455911      states = [g['rho0'], target, g['Pplus'], g['Pminus']]
455912      states += [rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)) for _ in range(8)]
455913      targets = [target, g['Pplus'], g['Pminus'], g['rho0']]
455914      for i, state in enumerate(states):
455915          for j, anchor in enumerate(targets):
455916              residual = _v394_quadratic_residual(state, anchor)
455917              check(f'positive:{i}:{j}', residual >= 0)
455918              close(f'frobenius:{i}:{j}', residual, np.linalg.norm(_v394_read(state)-anchor, 'fro')**2)
455919              for omega, gamma, time in ((.25,.01,0), (1,.03,2), (3,.7,20)):
455920                  evolved = _v394_channel(state, time, omega, gamma)
455921                  close(f'invariant:{i}:{j}:{omega}', _v394_quadratic_residual(evolved, anchor), residual)
455922              if i < 4 and j < 3:
455923                  old = _v394_rule(state, anchor, rule_tol)
455924                  close(f'prior_rule:{i}:{j}', old['residual']**2, residual)
455925                  check(f'admission:{i}:{j}', old['admitted'] == (residual <= rule_tol**2))
455926  
455927      def refused(name, callback):
455928          try:
455929              callback()
455930          except (ValueError, TypeError, OverflowError):
455931              check(name, True)
455932          else:
455933              check(name, False)
455934  
455935      for value in (float('nan'), float('inf')):
455936          refused('refuse_nonfinite:'+repr(value), lambda value=value:
455937                  _v394_quadratic_residual(np.full((2,2), value), target))
455938      refused('refuse_shape', lambda: _v394_quadratic_residual(np.zeros(2), target))
455939      refused('refuse_overflow', lambda: _v394_quadratic_residual(np.eye(2)*1e308, -np.eye(2)*1e308))
455940      return {'passed': all(x['ok'] for x in checks), 'check_count': len(checks),
455941              'checks': checks, 'failed': [x for x in checks if not x['ok']],
455942              'fixed_tolerance': tol, 'admission_squared_tolerance': rule_tol**2,
455943              'scope': 'Synthetic finite M2 reading; exact equivalence is the Lean theorem, not floating-point inference.'}
455944  
455945  def regra_quadratica_v394(core):
455946      """Require actual compiled evidence before running the quadratic consumer."""
455947      import hashlib
455948      report = core.get('kernel_formalization') or {}
455949      axioms = report.get('axiom_report') or {}
455950      ladder = core.get('external_ladder') or {}
455951      contract = _V394_QUADRATIC_CONTRACT
455952      trio = {'propext', 'Classical.choice', 'Quot.sound'}
455953      per = {}
455954      for theorem in contract['theorems']:
455955          values = axioms.get(theorem)
455956          per[theorem] = isinstance(values, list) and all(isinstance(v, str) for v in values) and set(values) <= trio
455957      embedded = {}
455958      for path, sha in contract['source_sha256'].items():
455959          body = _EMBEDDED_KERNEL_FILES.get(path)
455960          embedded[path] = isinstance(body, str) and hashlib.sha256(body.encode('utf-8')).hexdigest() == sha
455961      counts = [ladder.get('n_theorems_clean'), ladder.get('n_theorems_expected'), contract['expected_ladder']]
455962      exact = all(type(x) is int for x in counts) and len(set(counts)) == 1
455963      formal = (report.get('all_verified') is True and exact and bool(per) and all(per.values())
455964                and bool(embedded) and all(embedded.values())
455965                and (core.get('tempo_frequencia_v394') or {}).get('all_verified') is True)
455966      out = {'all_verified': False, 'formal_theorems': per, 'embedded_sources': embedded,
455967             'exact_ladder': exact, 'runtime_executed': False, 'does_not_gate_core': True,
455968             'scope': 'M2 residual of Eg(X) against a fixed anchor; no injectivity of Eg on raw states.'}
455969      if not formal:
455970          out['verdict'] = 'TGL_QUADRATIC_RULE_V394__REFUSED_FORMAL_OR_SOURCE_EVIDENCE__GATE_UNMOVED'
455971      else:
455972          try:
455973              runtime = v394_quadratic_checks()
455974              out.update(runtime=runtime, runtime_executed=True, all_verified=runtime['passed'])
455975              status = 'DERIVED_READING_RESIDUAL' if runtime['passed'] else 'RUNTIME_CHECK_FAILED'
455976              out['verdict'] = 'TGL_QUADRATIC_RULE_V394__' + status + '__GATE_UNMOVED'
455977          except Exception as exc:
455978              out.update(runtime_executed=True, error=repr(exc),
455979                         verdict='TGL_QUADRATIC_RULE_V394__RUNTIME_ERROR__GATE_UNMOVED')
455980      core['regra_quadratica_v394'] = out
455981      return out
455982  
455983  _V394_NETWORK_CONTRACT = {'declarations': ['ChatgptAudit.WignerRapidityMeasure016.transverseMass.eq_1',
455984                    'ContinuousLinearEquiv.restrictScalars.congr_simp',
455985                    'F1Fecho.Annihilation.annihilation',
455986                    'F1Fecho.Annihilation.annihilation_exponential',
455987                    'F1Fecho.Annihilation.annihilation_nonzero',
455988                    'F1Fecho.Annihilation.annihilation_preserves_domain',
455989                    'F1Fecho.Annihilation.annihilation_vacuum',
455990                    'F1Fecho.Annihilation.domain',
455991                    'F1Fecho.Annihilation.domain_dense',
455992                    'F1Fecho.Annihilation.domain_eq_span',
455993                    'F1Fecho.Annihilation.domain_nontrivial',
455994                    'F1Fecho.Annihilation.exists_nonzero_annihilation',
455995                    'F1Fecho.Annihilation.exponential_mem_domain',
455996                    'F1Fecho.Annihilation.exponential_ne_zero',
455997                    'F1Fecho.Annihilation.onDomain',
455998                    'F1Fecho.Annihilation.onDomain._proof_1',
455999                    'F1Fecho.Annihilation.onDomain._proof_2',
456000                    'F1Fecho.Annihilation.onInvariantDomain',
456001                    'F1Fecho.Annihilation.onInvariantDomain._proof_1',
456002                    'F1Fecho.Annihilation.onInvariantDomain._proof_2',
456003                    'F1Fecho.Annihilation.onInvariantDomain._proof_3',
456004                    'F1Fecho.Annihilation.onInvariantDomain._proof_4',
456005                    'F1Fecho.Annihilation.onInvariantDomain._proof_5',
456006                    'F1Fecho.Annihilation.onInvariantDomain._proof_6',
456007                    'F1Fecho.Annihilation.onInvariantDomain_val',
456008                    'F1Fecho.Annihilation.preimage',
456009                    'F1Fecho.Annihilation.preimage._proof_1',
456010                    'F1Fecho.Annihilation.preimage_spec',
456011                    'F1Fecho.Annihilation.synthesize',
456012                    'F1Fecho.Annihilation.synthesize._proof_1',
456013                    'F1Fecho.Annihilation.synthesize._proof_2',
456014                    'F1Fecho.Annihilation.synthesize._proof_3',
456015                    'F1Fecho.Annihilation.synthesize._proof_4',
456016                    'F1Fecho.Annihilation.synthesize._proof_5',
456017                    'F1Fecho.Annihilation.synthesize._proof_6',
456018                    'F1Fecho.Annihilation.synthesize.eq_1',
456019                    'F1Fecho.Annihilation.vacuum_mem_domain',
456020                    'F1Fecho.Annihilation.weighted',
456021                    'F1Fecho.Annihilation.weighted.eq_1',
456022                    'F1Fecho.Annihilation.weighted_eq_of_synthesize_eq',
456023                    'F1Fecho.Annihilation.weighted_kernel',
456024                    'F1Fecho.Annihilation.weighted_mem_domain',
456025                    'F1Fecho.Antilinear.RemainingAnalyticInput',
456026                    'F1Fecho.Antilinear.RemainingAnalyticInput.Core',
456027                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF',
456028                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF_fin',
456029                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF_idem',
456030                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF_ne',
456031                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF_pos',
456032                    'F1Fecho.Antilinear.RemainingAnalyticInput.PF_sa',
456033                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pm',
456034                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pm_idem',
456035                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pm_sa',
456036                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pp',
456037                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pp_idem',
456038                    'F1Fecho.Antilinear.RemainingAnalyticInput.Pp_sa',
456039                    'F1Fecho.Antilinear.RemainingAnalyticInput.R',
456040                    'F1Fecho.Antilinear.RemainingAnalyticInput.R_cov',
456041                    'F1Fecho.Antilinear.RemainingAnalyticInput.R_local',
456042                    'F1Fecho.Antilinear.RemainingAnalyticInput.R_mono',
456043                    'F1Fecho.Antilinear.RemainingAnalyticInput._sizeOf_1',
456044                    'F1Fecho.Antilinear.RemainingAnalyticInput._sizeOf_inst',
456045                    'F1Fecho.Antilinear.RemainingAnalyticInput.bw_kms',
456046                    'F1Fecho.Antilinear.RemainingAnalyticInput.casesOn',
456047                    'F1Fecho.Antilinear.RemainingAnalyticInput.ctorIdx',
456048                    'F1Fecho.Antilinear.RemainingAnalyticInput.dualAction',
456049                    'F1Fecho.Antilinear.RemainingAnalyticInput.dualAction_add',
456050                    'F1Fecho.Antilinear.RemainingAnalyticInput.dualAction_zero',
456051                    'F1Fecho.Antilinear.RemainingAnalyticInput.embedding',
456052                    'F1Fecho.Antilinear.RemainingAnalyticInput.embedding_injective',
456053                    'F1Fecho.Antilinear.RemainingAnalyticInput.equal_halves',
456054                    'F1Fecho.Antilinear.RemainingAnalyticInput.flow',
456055                    'F1Fecho.Antilinear.RemainingAnalyticInput.flow_add',
456056                    'F1Fecho.Antilinear.RemainingAnalyticInput.flow_is_Ad',
456057                    'F1Fecho.Antilinear.RemainingAnalyticInput.flow_zero',
456058                    'F1Fecho.Antilinear.RemainingAnalyticInput.instCA',
456059                    'F1Fecho.Antilinear.RemainingAnalyticInput.instCR',
456060                    'F1Fecho.Antilinear.RemainingAnalyticInput.instCS',
456061                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk',
456062                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk._flat_ctor',
456063                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk.inj',
456064                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk.injEq',
456065                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk.noConfusion',
456066                    'F1Fecho.Antilinear.RemainingAnalyticInput.mk.sizeOf_spec',
456067                    'F1Fecho.Antilinear.RemainingAnalyticInput.noConfusion',
456068                    'F1Fecho.Antilinear.RemainingAnalyticInput.noConfusionType',
456069                    'F1Fecho.Antilinear.RemainingAnalyticInput.orth',
456070                    'F1Fecho.Antilinear.RemainingAnalyticInput.rec',
456071                    'F1Fecho.Antilinear.RemainingAnalyticInput.recOn',
456072                    'F1Fecho.Antilinear.RemainingAnalyticInput.split',
456073                    'F1Fecho.Antilinear.RemainingAnalyticInput.toCertificate',
456074                    'F1Fecho.Antilinear.RemainingAnalyticInput.toRemainingFock',
456075                    'F1Fecho.Antilinear.RemainingAnalyticInput.tomita',
456076                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace',
456077                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace_additive',
456078                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace_dual_scaling',
456079                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace_star',
456080                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace_tracial',
456081                    'F1Fecho.Antilinear.RemainingAnalyticInput.trace_zero',
456082                    'F1Fecho.Antilinear.RemainingAnalyticInput.wedge_cyclic',
456083                    'F1Fecho.Antilinear.RemainingAnalyticInput.wedge_nonabelian',
456084                    'F1Fecho.Antilinear.RemainingAnalyticInput.wedge_separating',
456085                    'F1Fecho.Antilinear.RemainingAnalyticInput.Γ_no_fixed',
456086                    'F1Fecho.Antilinear.RemainingAnalyticInput.Γ_positive',
456087                    'F1Fecho.Antilinear.algebraicJ',
456088                    'F1Fecho.Antilinear.algebraicJ._f',
456089                    'F1Fecho.Antilinear.algebraicJ._proof_1',
456090                    'F1Fecho.Antilinear.algebraicJ._proof_2',
456091                    'F1Fecho.Antilinear.algebraicJ._sunfold',
456092                    'F1Fecho.Antilinear.algebraicJ._unsafe_rec',
456093                    'F1Fecho.Antilinear.algebraicJ.match_1',
456094                    'F1Fecho.Antilinear.algebraicJ_involutive',
456095                    'F1Fecho.Antilinear.algebraicJ_pure',
456096                    'F1Fecho.Antilinear.antiunitary_fragment_inhabited',
456097                    'F1Fecho.Antilinear.assembled_J_involutive',
456098                    'F1Fecho.Antilinear.assembled_J_is_concrete',
456099                    'F1Fecho.Antilinear.assembled_J_on_oneParticle',
456100                    'F1Fecho.Antilinear.assembled_J_preserves_existing_vacuum',
456101                    'F1Fecho.Antilinear.canonicalFockJ',
456102                    'F1Fecho.Antilinear.canonicalFockJ_involutive',
456103                    'F1Fecho.Antilinear.canonicalFockJ_oneParticle',
456104                    'F1Fecho.Antilinear.canonicalFockJ_vacuum',
456105                    'F1Fecho.Antilinear.completionAnti',
456106                    'F1Fecho.Antilinear.completionAnti._proof_1',
456107                    'F1Fecho.Antilinear.completionAnti._proof_2',
456108                    'F1Fecho.Antilinear.completionAnti._proof_3',
456109                    'F1Fecho.Antilinear.completionAnti._proof_4',
456110                    'F1Fecho.Antilinear.completionAnti._proof_5',
456111                    'F1Fecho.Antilinear.completionAnti_coe',
456112                    'F1Fecho.Antilinear.completionAnti_involutive',
456113                    'F1Fecho.Antilinear.diagonalAnti',
456114                    'F1Fecho.Antilinear.diagonalAnti._proof_1',
456115                    'F1Fecho.Antilinear.diagonalAnti._proof_2',
456116                    'F1Fecho.Antilinear.diagonalAnti._proof_3',
456117                    'F1Fecho.Antilinear.diagonalAnti._proof_4',
456118                    'F1Fecho.Antilinear.diagonalAnti._proof_5',
456119                    'F1Fecho.Antilinear.diagonalAnti._proof_6',
456120                    'F1Fecho.Antilinear.diagonalAntiFun',
456121                    'F1Fecho.Antilinear.diagonalAntiFun._proof_1',
456122                    'F1Fecho.Antilinear.diagonalAntiFun.eq_1',
456123                    'F1Fecho.Antilinear.diagonalAntiFun_apply',
456124                    'F1Fecho.Antilinear.diagonalAnti_apply',
456125                    'F1Fecho.Antilinear.diagonalAnti_involutive',
456126                    'F1Fecho.Antilinear.diagonalAnti_single',
456127                    'F1Fecho.Antilinear.gammaJ',
456128                    'F1Fecho.Antilinear.gammaJ._proof_1',
456129                    'F1Fecho.Antilinear.gammaJ_involutive',
456130                    'F1Fecho.Antilinear.gammaJ_oneParticle',
456131                    'F1Fecho.Antilinear.gammaJ_vacuum',
456132                    'F1Fecho.Antilinear.scalarConj',
456133                    'F1Fecho.Antilinear.scalarConj._proof_1',
456134                    'F1Fecho.Antilinear.scalarConj._proof_2',
456135                    'F1Fecho.Antilinear.scalarConj._proof_3',
456136                    'F1Fecho.Antilinear.scalarConj._proof_4',
456137                    'F1Fecho.Antilinear.scalarConj.eq_1',
456138                    'F1Fecho.Antilinear.scalarConj_involutive',
456139                    'F1Fecho.Antilinear.scalarConj_one',
456140                    'F1Fecho.Antilinear.sectorJ',
456141                    'F1Fecho.Antilinear.sectorJ._proof_1',
456142                    'F1Fecho.Antilinear.sectorJ._proof_10',
456143                    'F1Fecho.Antilinear.sectorJ._proof_11',
456144                    'F1Fecho.Antilinear.sectorJ._proof_2',
456145                    'F1Fecho.Antilinear.sectorJ._proof_3',
456146                    'F1Fecho.Antilinear.sectorJ._proof_4',
456147                    'F1Fecho.Antilinear.sectorJ._proof_5',
456148                    'F1Fecho.Antilinear.sectorJ._proof_6',
456149                    'F1Fecho.Antilinear.sectorJ._proof_7',
456150                    'F1Fecho.Antilinear.sectorJ._proof_8',
456151                    'F1Fecho.Antilinear.sectorJ._proof_9',
456152                    'F1Fecho.Antilinear.sectorJ.congr_simp',
456153                    'F1Fecho.Antilinear.sectorJ_involutive',
456154                    'F1Fecho.Antilinear.sectorJ_pure',
456155                    'F1Fecho.Antilinear.tensorAnti',
456156                    'F1Fecho.Antilinear.tensorAnti._proof_1',
456157                    'F1Fecho.Antilinear.tensorAnti_involutive',
456158                    'F1Fecho.Antilinear.tensorAnti_tmul',
456159                    'F1Fecho.Antilinear.tensorJ',
456160                    'F1Fecho.Antilinear.tensorJ_coe',
456161                    'F1Fecho.Antilinear.tensorJ_involutive',
456162                    'F1Fecho.Antilinear.tensorJ_mem',
456163                    'F1Fecho.Antilinear.tensorJ_pure',
456164                    'F1Fecho.Antilinear.tensor_inner',
456165                    'F1Fecho.BicommutantTwoVector.H2',
456166                    'F1Fecho.BicommutantTwoVector.H2._proof_1',
456167                    'F1Fecho.BicommutantTwoVector.bicommutant_projection_commutes',
456168                    'F1Fecho.BicommutantTwoVector.block',
456169                    'F1Fecho.BicommutantTwoVector.block_commutes',
456170                    'F1Fecho.BicommutantTwoVector.coord',
456171                    'F1Fecho.BicommutantTwoVector.diagonal',
456172                    'F1Fecho.BicommutantTwoVector.diagonal._proof_1',
456173                    'F1Fecho.BicommutantTwoVector.diagonal.eq_1',
456174                    'F1Fecho.BicommutantTwoVector.diagonal_apply',
456175                    'F1Fecho.BicommutantTwoVector.diagonal_bicommutant_mem_orbit',
456176                    'F1Fecho.BicommutantTwoVector.diagonal_mul',
456177                    'F1Fecho.BicommutantTwoVector.diagonal_put',
456178                    'F1Fecho.BicommutantTwoVector.diagonal_star_pairing',
456179                    'F1Fecho.BicommutantTwoVector.orbitMap',
456180                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_1',
456181                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_2',
456182                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_3',
456183                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_4',
456184                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_5',
456185                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_6',
456186                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_7',
456187                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_8',
456188                    'F1Fecho.BicommutantTwoVector.orbitMap._proof_9',
456189                    'F1Fecho.BicommutantTwoVector.orbitMap.eq_1',
456190                    'F1Fecho.BicommutantTwoVector.orbitSpace',
456191                    'F1Fecho.BicommutantTwoVector.orbitSpace._proof_1',
456192                    'F1Fecho.BicommutantTwoVector.orbitSpace._proof_2',
456193                    'F1Fecho.BicommutantTwoVector.orbitSpace_complete',
456194                    'F1Fecho.BicommutantTwoVector.orbit_invariant',
456195                    'F1Fecho.BicommutantTwoVector.projection_commutes',
456196                    'F1Fecho.BicommutantTwoVector.put',
456197                    'F1Fecho.BicommutantTwoVector.put.eq_1',
456198                    'F1Fecho.BicommutantTwoVector.put_take_decomposition',
456199                    'F1Fecho.BicommutantTwoVector.take',
456200                    'F1Fecho.BicommutantTwoVector.take._proof_1',
456201                    'F1Fecho.BicommutantTwoVector.take.eq_1',
456202                    'F1Fecho.BicommutantTwoVector.take_diagonal',
456203                    'F1Fecho.BicommutantTwoVector.take_ext',
456204                    'F1Fecho.BicommutantTwoVector.two_vector_density',
456205                    'F1Fecho.BicommutantTwoVector.vector_mem_orbit',
456206                    'F1Fecho.BoundedGamma.algebraic',
456207                    'F1Fecho.BoundedGamma.algebraic._f',
456208                    'F1Fecho.BoundedGamma.algebraic._proof_1',
456209                    'F1Fecho.BoundedGamma.algebraic._proof_2',
456210                    'F1Fecho.BoundedGamma.algebraic._proof_3',
456211                    'F1Fecho.BoundedGamma.algebraic._sunfold',
456212                    'F1Fecho.BoundedGamma.algebraic._unsafe_rec',
456213                    'F1Fecho.BoundedGamma.algebraic.match_1',
456214                    'F1Fecho.BoundedGamma.algebraic_bound',
456215                    'F1Fecho.BoundedGamma.algebraic_pure',
456216                    'F1Fecho.BoundedGamma.gamma',
456217                    'F1Fecho.BoundedGamma.gamma._proof_1',
456218                    'F1Fecho.BoundedGamma.gamma._proof_2',
456219                    'F1Fecho.BoundedGamma.gamma._proof_3',
456220                    'F1Fecho.BoundedGamma.gamma._proof_4',
456221                    'F1Fecho.BoundedGamma.gamma._proof_5',
456222                    'F1Fecho.BoundedGamma.gamma.congr_simp',
456223                    'F1Fecho.BoundedGamma.gammaFun',
456224                    'F1Fecho.BoundedGamma.gammaFun._proof_1',
456225                    'F1Fecho.BoundedGamma.gammaFun._proof_2',
456226                    'F1Fecho.BoundedGamma.gammaFun.congr_simp',
456227                    'F1Fecho.BoundedGamma.gamma_apply',
456228                    'F1Fecho.BoundedGamma.gamma_commute',
456229                    'F1Fecho.BoundedGamma.gamma_denseRange',
456230                    'F1Fecho.BoundedGamma.gamma_exponential',
456231                    'F1Fecho.BoundedGamma.gamma_injective',
456232                    'F1Fecho.BoundedGamma.gamma_norm_le',
456233                    'F1Fecho.BoundedGamma.gamma_selfadjoint',
456234                    'F1Fecho.BoundedGamma.gamma_vacuum',
456235                    'F1Fecho.BoundedGamma.sector',
456236                    'F1Fecho.BoundedGamma.sector._proof_1',
456237                    'F1Fecho.BoundedGamma.sector_bound',
456238                    'F1Fecho.BoundedGamma.sector_contraction',
456239                    'F1Fecho.BoundedGamma.sector_pure',
456240                    'F1Fecho.BoundedGamma.tensor',
456241                    'F1Fecho.BoundedGamma.tensor._proof_1',
456242                    'F1Fecho.BoundedGamma.tensor._proof_2',
456243                    'F1Fecho.BoundedGamma.tensor._proof_3',
456244                    'F1Fecho.BoundedGamma.tensor._proof_4',
456245                    'F1Fecho.BoundedGamma.tensor._proof_5',
456246                    'F1Fecho.BoundedGamma.tensor._proof_6',
456247                    'F1Fecho.BoundedGamma.tensor._proof_7',
456248                    'F1Fecho.BoundedGamma.tensor._proof_8',
456249                    'F1Fecho.BoundedGamma.tensor._proof_9',
456250                    'F1Fecho.BoundedGamma.tensor_bound',
456251                    'F1Fecho.BoundedGamma.tensor_coe',
456252                    'F1Fecho.BoundedGamma.tensor_mem',
456253                    'F1Fecho.BoundedGamma.tensor_pure',
456254                    'F1Fecho.BoundedGraphSelfAdjoint.adjoint_graph_le_of_bounded_pair',
456255                    'F1Fecho.BoundedGraphSelfAdjoint.selfAdjoint_of_bounded_pair',
456256                    'F1Fecho.BoundedPairResolvent.domain_relation',
456257                    'F1Fecho.BoundedPairResolvent.equation',
456258                    'F1Fecho.BoundedPairResolvent.equation._abel_1_1',
456259                    'F1Fecho.BoundedTensor.mapCLM',
456260                    'F1Fecho.BoundedTensor.mapCLM_norm_le',
456261                    'F1Fecho.BoundedTensor.mapCLM_tmul',
456262                    'F1Fecho.BoundedTensor.norm_map_first_le',
456263                    'F1Fecho.BoundedTensor.norm_map_le',
456264                    'F1Fecho.BoundedTensor.norm_map_second_le',
456265                    'F1Fecho.BoundedTensor.norm_sum_tmul_sq',
456266                    'F1Fecho.BoundedTensor.norm_sum_tmul_sq._simp_1_1',
456267                    'F1Fecho.BoundedWeakAnalytic.closed_left',
456268                    'F1Fecho.BoundedWeakAnalytic.closed_right',
456269                    'F1Fecho.BoundedWeakAnalytic.coefficient_uniform_left',
456270                    'F1Fecho.BoundedWeakAnalytic.coefficient_uniform_right',
456271                    'F1Fecho.BoundedWeakAnalytic.of_total',
456272                    'F1Fecho.CanonicalFockBW.actualModularFlow_eq_gamma',
456273                    'F1Fecho.CanonicalFockBW.actualModularFlow_eq_gamma_apply',
456274                    'F1Fecho.CanonicalFockBW.canonical_pair_tomita',
456275                    'F1Fecho.CanonicalFockBW.gamma_zero_component',
456276                    'F1Fecho.CanonicalFockBW.tensorGamma_zero',
456277                    'F1Fecho.CanonicalFockFaithfulWeight.boost_normalizes',
456278                    'F1Fecho.CanonicalFockFaithfulWeight.fixed_core_is_base',
456279                    'F1Fecho.CanonicalFockFaithfulWeight.fixed_core_vacuum_separating',
456280                    'F1Fecho.CanonicalFockFaithfulWeight.weight_faithful',
456281                    'F1Fecho.CanonicalFockFiniteStarCore.finiteSandwich',
456282                    'F1Fecho.CanonicalFockFiniteStarCore.finiteSandwich_mem',
456283                    'F1Fecho.CanonicalFockFiniteStarCore.finiteSandwich_norm_le',
456284                    'F1Fecho.CanonicalFockFiniteStarCore.finiteStarCore',
456285                    'F1Fecho.CanonicalFockFiniteStarCore.finiteStarCore._proof_1',
456286                    'F1Fecho.CanonicalFockFiniteStarCore.finiteStarCore._proof_2',
456287                    'F1Fecho.CanonicalFockFiniteStarCore.finiteStarCore._proof_3',
456288                    'F1Fecho.CanonicalFockFiniteStarCore.finiteStarCore_strongStar_approximation',
456289                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare',
456290                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_1',
456291                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_2',
456292                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_3',
456293                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_4',
456294                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_5',
456295                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_6',
456296                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare._proof_7',
456297                    'F1Fecho.CanonicalFockFiniteWeight.averageSquare.eq_1',
456298                    'F1Fecho.CanonicalFockFiniteWeight.exists_positive_finite_weight',
456299                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal',
456300                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_1',
456301                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_10',
456302                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_11',
456303                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_12',
456304                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_13',
456305                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_14',
456306                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_15',
456307                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_16',
456308                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_17',
456309                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_18',
456310                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_2',
456311                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_3',
456312                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_4',
456313                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_5',
456314                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_6',
456315                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_7',
456316                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_8',
456317                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal._proof_9',
456318                    'F1Fecho.CanonicalFockFiniteWeight.finiteLeftIdeal_left_mul',
456319                    'F1Fecho.CanonicalFockFiniteWeight.finiteSquare_scalar_finite',
456320                    'F1Fecho.CanonicalFockFiniteWeight.finite_square_strong_density',
456321                    'F1Fecho.CanonicalFockFiniteWeight.weight_averageSquare',
456322                    'F1Fecho.CanonicalFockFiniteWeight.weight_internal_normal',
456323                    'F1Fecho.CanonicalFockGNS.GNSEmbedding',
456324                    'F1Fecho.CanonicalFockGNS.GNSEmbedding_injective',
456325                    'F1Fecho.CanonicalFockGNS.GNSHilbert',
456326                    'F1Fecho.CanonicalFockGNS.GNSSubspace',
456327                    'F1Fecho.CanonicalFockGNS.gnsCompleteSpace',
456328                    'F1Fecho.CanonicalFockGNS.scalarGNSLinear',
456329                    'F1Fecho.CanonicalFockGNS.scalarGNSLinear_injective',
456330                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit',
456331                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit_add',
456332                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit_ae',
456333                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit_norm_sq',
456334                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit_smul',
456335                    'F1Fecho.CanonicalFockGNS.scalarGNSOrbit_zero_iff',
456336                    'F1Fecho.CanonicalFockGNS.scalarOrbit_memLp',
456337                    'F1Fecho.CanonicalFockGNS.weightContext',
456338                    'F1Fecho.CanonicalFockGNS.weightContext._proof_1',
456339                    'F1Fecho.CanonicalFockGNS.weightContext._proof_2',
456340                    'F1Fecho.CanonicalFockGNS.weightContext._proof_3',
456341                    'F1Fecho.CanonicalFockGNS.weightContext._proof_4',
456342                    'F1Fecho.CanonicalFockGNS.weightContext._proof_5',
456343                    'F1Fecho.CanonicalFockGNS.weightContext._proof_6',
456344                    'F1Fecho.CanonicalFockGNS.weightContext._proof_7',
456345                    'F1Fecho.CanonicalFockGNS.weightContext._proof_8',
456346                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert',
456347                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_1',
456348                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_2',
456349                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_3',
456350                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_4',
456351                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_5',
456352                    'F1Fecho.CanonicalFockGNSNormality.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_6',
456353                    'F1Fecho.CanonicalFockGNSNormality.preserves_positive_directed_isLUB',
456354                    'F1Fecho.CanonicalFockGNSNormality.preserves_positive_isLUB',
456355                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSEmbedding_denseRange',
456356                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation',
456357                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation._proof_1',
456358                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation._proof_2',
456359                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation._proof_3',
456360                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation_injective',
456361                    'F1Fecho.CanonicalFockGNSRepresentation.scalarGNSRepresentation_zero_iff',
456362                    'F1Fecho.CanonicalFockPolar.Delta',
456363                    'F1Fecho.CanonicalFockPolar.GA2',
456364                    'F1Fecho.CanonicalFockPolar.GA2._proof_1',
456365                    'F1Fecho.CanonicalFockPolar.GA2._proof_2',
456366                    'F1Fecho.CanonicalFockPolar.GA2._proof_3',
456367                    'F1Fecho.CanonicalFockPolar.GA2._proof_4',
456368                    'F1Fecho.CanonicalFockPolar.GA2._proof_5',
456369                    'F1Fecho.CanonicalFockPolar.GA2.eq_1',
456370                    'F1Fecho.CanonicalFockPolar.GA2_injective',
456371                    'F1Fecho.CanonicalFockPolar.GA2_selfadjoint',
456372                    'F1Fecho.CanonicalFockPolar.GAB2_commute',
456373                    'F1Fecho.CanonicalFockPolar.GB2',
456374                    'F1Fecho.CanonicalFockPolar.GB2.eq_1',
456375                    'F1Fecho.CanonicalFockPolar.GB2_selfadjoint',
456376                    'F1Fecho.CanonicalFockPolar.Sdagger',
456377                    'F1Fecho.CanonicalFockPolar.Sdagger._proof_1',
456378                    'F1Fecho.CanonicalFockPolar.Sdagger._proof_2',
456379                    'F1Fecho.CanonicalFockPolar.actualGraph',
456380                    'F1Fecho.CanonicalFockPolar.actualGraph._proof_1',
456381                    'F1Fecho.CanonicalFockPolar.actualGraphRealization',
456382                    'F1Fecho.CanonicalFockPolar.actualGraph_eq',
456383                    'F1Fecho.CanonicalFockPolar.actualModularFlow',
456384                    'F1Fecho.CanonicalFockPolar.actualModularFlow._proof_1',
456385                    'F1Fecho.CanonicalFockPolar.actualModularFlow._proof_2',
456386                    'F1Fecho.CanonicalFockPolar.actualModularFlow._proof_3',
456387                    'F1Fecho.CanonicalFockPolar.actualModularFlow_add',
456388                    'F1Fecho.CanonicalFockPolar.actualModularFlow_continuous',
456389                    'F1Fecho.CanonicalFockPolar.actualModularFlow_readout',
456390                    'F1Fecho.CanonicalFockPolar.actualModularFlow_zero',
456391                    'F1Fecho.CanonicalFockPolar.actual_adjoint_domain_iff',
456392                    'F1Fecho.CanonicalFockPolar.actual_adjoint_maximal',
456393                    'F1Fecho.CanonicalFockPolar.actual_adjoint_pairing',
456394                    'F1Fecho.CanonicalFockPolar.actual_spectral_pair_measured',
456395                    'F1Fecho.CanonicalFockPolar.actual_square_relation',
456396                    'F1Fecho.CanonicalFockPolar.actual_tomita_polar',
456397                    'F1Fecho.CanonicalFockPolar.canonicalLift_kernel_zero',
456398                    'F1Fecho.CanonicalFockPolar.canonicalLift_selfadjoint',
456399                    'F1Fecho.CanonicalFockPolar.delta_closed',
456400                    'F1Fecho.CanonicalFockPolar.delta_dense',
456401                    'F1Fecho.CanonicalFockPolar.delta_energy',
456402                    'F1Fecho.CanonicalFockPolar.delta_graph_iff_tomita_comp',
456403                    'F1Fecho.CanonicalFockPolar.delta_graph_parameters',
456404                    'F1Fecho.CanonicalFockPolar.delta_positive',
456405                    'F1Fecho.CanonicalFockPolar.delta_selfadjoint',
456406                    'F1Fecho.CanonicalFockPolar.modularR',
456407                    'F1Fecho.CanonicalFockPolar.modularR_complement_injective',
456408                    'F1Fecho.CanonicalFockPolar.modularR_complement_kernel',
456409                    'F1Fecho.CanonicalFockPolar.modularR_injective',
456410                    'F1Fecho.CanonicalFockPolar.modularR_inverse',
456411                    'F1Fecho.CanonicalFockPolar.modularR_le_one',
456412                    'F1Fecho.CanonicalFockPolar.modularR_mem',
456413                    'F1Fecho.CanonicalFockPolar.modularR_nonneg',
456414                    'F1Fecho.CanonicalFockPolar.modular_polar_regularized',
456415                    'F1Fecho.CanonicalFockPolar.modular_positive_square_root',
456416                    'F1Fecho.CanonicalFockPolar.operatorRealModule',
456417                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_1',
456418                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_2',
456419                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_3',
456420                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_4',
456421                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_5',
456422                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_6',
456423                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_7',
456424                    'F1Fecho.CanonicalFockPolar.operatorRealModule._proof_8',
456425                    'F1Fecho.CanonicalFockPolar.partialSquare_eq',
456426                    'F1Fecho.CanonicalFockPolar.positive_polar_factor',
456427                    'F1Fecho.CanonicalFockRegular.M',
456428                    'F1Fecho.CanonicalFockRegular.automorphism_is_concrete_boost',
456429                    'F1Fecho.CanonicalFockRegular.core',
456430                    'F1Fecho.CanonicalFockRegular.core._proof_1',
456431                    'F1Fecho.CanonicalFockRegular.core_minimal',
456432                    'F1Fecho.CanonicalFockRegular.dualAction',
456433                    'F1Fecho.CanonicalFockRegular.dualAction_add',
456434                    'F1Fecho.CanonicalFockRegular.dualAction_zero',
456435                    'F1Fecho.CanonicalFockRegular.dual_eigencharacter',
456436                    'F1Fecho.CanonicalFockRegular.dual_fixes_embedding',
456437                    'F1Fecho.CanonicalFockRegular.dual_strongly_continuous',
456438                    'F1Fecho.CanonicalFockRegular.embedding',
456439                    'F1Fecho.CanonicalFockRegular.embedding_injective',
456440                    'F1Fecho.CanonicalFockRegular.fibre_mem',
456441                    'F1Fecho.CanonicalFockRegular.fockFlow',
456442                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_1',
456443                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_10',
456444                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_2',
456445                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_3',
456446                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_4',
456447                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_5',
456448                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_6',
456449                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_7',
456450                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_8',
456451                    'F1Fecho.CanonicalFockRegular.fockFlow._proof_9',
456452                    'F1Fecho.CanonicalFockRegular.fockFlow_inhabited',
456453                    'F1Fecho.CanonicalFockRegular.regularUnitary',
456454                    'F1Fecho.CanonicalFockRegular.regular_covariance',
456455                    'F1Fecho.CanonicalFockRegular.regular_mem',
456456                    'F1Fecho.CanonicalFockRegular.regular_mul',
456457                    'F1Fecho.CanonicalFockRegular.regular_star',
456458                    'F1Fecho.CanonicalFockRegular.regular_strongly_continuous',
456459                    'F1Fecho.CanonicalFockRegular.regular_unitary',
456460                    'F1Fecho.CanonicalFockRegular.regular_zero',
456461                    'F1Fecho.CanonicalFockWeight.PositiveInput',
456462                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_1',
456463                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_2',
456464                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_3',
456465                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_4',
456466                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_5',
456467                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_6',
456468                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_7',
456469                    'F1Fecho.CanonicalFockWeight.PositiveInput._proof_8',
456470                    'F1Fecho.CanonicalFockWeight.add',
456471                    'F1Fecho.CanonicalFockWeight.add._proof_1',
456472                    'F1Fecho.CanonicalFockWeight.add._proof_2',
456473                    'F1Fecho.CanonicalFockWeight.one',
456474                    'F1Fecho.CanonicalFockWeight.one._proof_1',
456475                    'F1Fecho.CanonicalFockWeight.positiveDual',
456476                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_1',
456477                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_10',
456478                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_11',
456479                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_12',
456480                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_13',
456481                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_14',
456482                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_2',
456483                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_3',
456484                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_4',
456485                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_5',
456486                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_6',
456487                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_7',
456488                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_8',
456489                    'F1Fecho.CanonicalFockWeight.positiveDual._proof_9',
456490                    'F1Fecho.CanonicalFockWeight.positive_cone_nontrivial',
456491                    'F1Fecho.CanonicalFockWeight.regularFockVacuum',
456492                    'F1Fecho.CanonicalFockWeight.regularFockVacuum.eq_1',
456493                    'F1Fecho.CanonicalFockWeight.regularFockVacuum_ne_zero',
456494                    'F1Fecho.CanonicalFockWeight.regularFockVacuum_norm',
456495                    'F1Fecho.CanonicalFockWeight.scale',
456496                    'F1Fecho.CanonicalFockWeight.scale._proof_1',
456497                    'F1Fecho.CanonicalFockWeight.scale._proof_2',
456498                    'F1Fecho.CanonicalFockWeight.scale._proof_3',
456499                    'F1Fecho.CanonicalFockWeight.weight',
456500                    'F1Fecho.CanonicalFockWeight.weight.eq_1',
456501                    'F1Fecho.CanonicalFockWeight.weight_add',
456502                    'F1Fecho.CanonicalFockWeight.weight_dual_invariant',
456503                    'F1Fecho.CanonicalFockWeight.weight_mono',
456504                    'F1Fecho.CanonicalFockWeight.weight_monotone_strong_limit',
456505                    'F1Fecho.CanonicalFockWeight.weight_nonzero',
456506                    'F1Fecho.CanonicalFockWeight.weight_one',
456507                    'F1Fecho.CanonicalFockWeight.weight_scale',
456508                    'F1Fecho.CanonicalFockWeight.weight_zero',
456509                    'F1Fecho.CanonicalFockWeight.zero',
456510                    'F1Fecho.CanonicalFockWeight.zero._proof_1',
456511                    'F1Fecho.CanonicalFockWeightClosedTomita.closedTomita',
456512                    'F1Fecho.CanonicalFockWeightClosedTomita.closedTomitaDomain',
456513                    'F1Fecho.CanonicalFockWeightClosedTomita.closedTomitaDomain._proof_1',
456514                    'F1Fecho.CanonicalFockWeightClosedTomita.closedTomitaDomain._proof_2',
456515                    'F1Fecho.CanonicalFockWeightClosedTomita.closedTomitaDomain._proof_3',
456516                    'F1Fecho.CanonicalFockWeightClosedTomita.domain_dense',
456517                    'F1Fecho.CanonicalFockWeightClosedTomita.extends_star',
456518                    'F1Fecho.CanonicalFockWeightClosedTomita.graph_closed',
456519                    'F1Fecho.CanonicalFockWeightClosedTomita.graph_eq',
456520                    'F1Fecho.CanonicalFockWeightClosedTomita.involutive',
456521                    'F1Fecho.CanonicalFockWeightClosedTomita.maps_domain',
456522                    'F1Fecho.CanonicalFockWeightGraph.closure_single_valued',
456523                    'F1Fecho.CanonicalFockWeightGraph.closure_vertical',
456524                    'F1Fecho.CanonicalFockWeightGraph.exists_nonzero_graph_input',
456525                    'F1Fecho.CanonicalFockWeightGraph.initialGraph',
456526                    'F1Fecho.CanonicalFockWeightGraph.initialGraph_single_valued',
456527                    'F1Fecho.CanonicalFockWeightGraph.initialGraph_swap',
456528                    'F1Fecho.CanonicalFockWeightGraph.starDomain',
456529                    'F1Fecho.CanonicalFockWeightGraph.starDomain._proof_1',
456530                    'F1Fecho.CanonicalFockWeightGraph.starDomain._proof_2',
456531                    'F1Fecho.CanonicalFockWeightGraph.starDomain._proof_3',
456532                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower',
456533                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_1',
456534                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_2',
456535                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_3',
456536                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_4',
456537                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_5',
456538                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower._proof_6',
456539                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_add',
456540                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_damping',
456541                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_inverse',
456542                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_strongly_continuous',
456543                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_unique',
456544                    'F1Fecho.CanonicalFockWeightModularFlow.scalarTomitaImaginaryPower_zero',
456545                    'F1Fecho.CanonicalFockWeightModularOperator.actualClosedInput',
456546                    'F1Fecho.CanonicalFockWeightModularOperator.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert',
456547                    'F1Fecho.CanonicalFockWeightModularOperator.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_1',
456548                    'F1Fecho.CanonicalFockWeightModularOperator.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_2',
456549                    'F1Fecho.CanonicalFockWeightModularOperator.instPartialOrderContinuousLinearMapComplexIdSubtypeAEEqFunRealPreLpNatSectorsMemAddSubgroupFVolumeRegularHilbertSubmoduleGNSHilbert._proof_3',
````
