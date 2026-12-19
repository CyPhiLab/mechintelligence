# Changelog {.unnumbered}

Newest first. Each release is tagged in the repository.

## Unreleased

- New research note: the best probe for an object's stiffness on a whisker, against the leg's rules (`mibook.bench.probing_whisker`).
- New note: an index of which measure has been computed on which benchmark, with the gaps.
- Tests now pin the numbers that several 2026-12-18 notes quoted without a check.
- New research note: one table for eleven measures about the body's own next state,
  with the identities between them and their limit at a small time step
  (`mibook.bench.compare_state`).
- Corrected: the exact finite-window Fisher information (`linear.window_fisher`) lost
  accuracy at small reading noise. Two numbers in the finite-answers note moved in the
  fourth digit, and the moving-to-learn note no longer needs to avoid it.
- New research note: whether the record a measure reads still sorts the measures on the
  bistable lattice and the hopper (`mibook.bench.records_study`).
- New research note: the cost of not knowing the ground when its stiffness and damping are
  both unknown, for two tasks, with the link to what the body holds about a disturbance
  (`mibook.bench.robust2`).
- New benchmark: the beam counter of Kwakernaak and van Hecke (2023), a mechanical
  memory that counts compression cycles, with a research note (`beam_counter`).
- New research note: which methods find the dimensionless groups that govern what a part
  holds. An information-based metric that needs no chosen output is found
  (`mibook.bench.groups`).
- New research note: when information about an event arrives at each part, how long a
  snapshot keeps it, and how much any input can deliver over a finite time
  (`mibook.bench.transient`).
- New research note: how the motor should move the leg to learn the ground, and when
  probing is worth its cost (`mibook.bench.probing`).
- New research note: the measures on the hopper and the simplest walker
  (`mibook.bench.contact_study`).
- New research note: one map for the approaches, with each approach's measure reduced to
  its form on a linear body with Gaussian noise.
- New research note: which design changes of the series elastic leg change what its parts
  hold, and whether Fisher information finds the leg's dimensionless groups. It finds
  the groups the record identifies best, which are not the ones that govern what the
  rotor holds (`mibook.bench.design`).
- New research note: the measures on two nonlinear benchmarks, with a nearest-neighbour
  estimator of mutual information. A linear estimate misses most of what the bistable
  lattice and the rimless wheel hold once they leave their linear range
  (`mibook.bench.estimators`).
- New research note: every measure from every approach in one table, on six families of
  linear benchmarks including the gull and the foil. Three groups of measures rank alike
  everywhere; they disagree with each other on the gull (`mibook.bench.compare_all`).
- New research note: which measures are computed from a part's mode signal-to-noise
  ratios alone, and a rule for when such measures must agree (`mibook.bench.spectrum`).
- New research note: redundant, unique and synergistic information between parts, and
  between a body and its controller, with a closed form for two readings
  (`mibook.bench.decomposition`).
- New research note: the best action of a controller that can take in only a limited
  number of bits from the body (`mibook.bench.rationality`).
- New research note (prototype): the extra cost of a leg controller tuned for the wrong
  ground. Near the truth it is the cost's curvature divided by twice the Fisher
  information (`mibook.robustness`).
- New research note: how many bits a controller must receive to use what a body part
  holds. Strong modes pass their bits on almost one for one; weak modes cost a fixed
  price each (`mibook.bench.relevance`).
- New research note: the contact result holds for any input at any port. What the whole
  body holds about an input depends only on how the input and the noise enter there.
  Checked on the legs, the network, the whisker, the gull glider and the bird
  (`mibook.bench.ports`).
- New research note on Lozano-Durán and Arranz's information leak and on SURD. On the
  book's Gaussian bodies SURD reduces to a fixed rule on mutual informations.
- New research note on Fisher transfer entropy on the Hauser network. Unlike transfer
  entropy it can be negative; one step of a part misses most of what its record reveals.
- New research note on how much a single coordinate knows: alone, added last, and Shapley
  credit, on the leg, the network and the whisker. The whisker's coordinates can know more
  together than apart, which needs shared noise.
- New research note on Sinha and Vaidya's information transfer on the leg, the Hauser
  network and the whisker. For the environment's input it agrees exactly with the book's
  window information; between coordinates of a body it can be negative.
- New research note on Geiger and Kubin's information loss, computed on the legs, the
  Hauser network and the vibrissa (`mibook.bench.approaches`). Every part is lossless
  without noise; the book's bits at small noise split into a term common to all designs and
  a design term that ranks parts as the shares do. The roadmap's scope now includes task
  relevance, limited controllers, robustness and moving to learn, with new threads T13 to
  T17.
- Shan et al. (2015) tilted-beam element and multistable assembly (work in progress): the
  SI's energy tables, a 2D finite-element model of the beam and the rows-in-series
  assembly. The FE model does not yet reproduce the tables. JAX joins the physics extra.
- Curved-beam bistable element after Qiu, Lang and Slocum (2004): their mode-superposition
  analysis and a discretized nonlinear beam that reproduces it, with a video demo.
- The Nakajima arm as a discretized rigid-body model in MuJoCo (work in progress; it does
  not yet reproduce the paper).
- Task layer of the Nakajima et al. (2013) soft-arm reservoir benchmark: input, the three
  emulation targets, the trial protocol and the linear-regression baseline, tested against
  Table 2 and Fig. 4. The arm model waits on Kang et al. (2011, 2012).
- The comparison note is redone on bodies from the literature: the leg, the Hauser network
  linearized about rest (`hauser_linear`), and the C2 vibrissa. The invented tethered-agents
  body is removed. Two network results weaken and the proposed axis of the input's band is
  withdrawn; a dated correction in the note records the changes. The Raney chain is parked.
- New benchmark body `bistable_lattice`: the chain of bistable spring elements of Nadkarni,
  Daraio and Kochmann (2014), with its dispersion relation, kink solution and a video demo.
- The foil gains Theodorsen's exact function and an exact flutter solver, tested against
  his Table II; the bistable chain gains tests of its critical force and return-point
  memory.
- New benchmark body `vibrissa`: a rat whisker after Birdwell et al. (2007) and Quist and
  Hartmann (2012), with a large-deflection quasi-static model, Birdwell's closed forms,
  tapered finite elements for the dynamics, and a video demo. The pendulum gains standard
  checks. The earlier `whisker` becomes a test body.
- New benchmark body `walker`: the simplest walking model of Garcia, Chatterjee, Ruina and
  Coleman (1998), with its stride map, gait cycles and their stability, and a video demo.
  It reproduces the paper's stability range, scaling law, limping and falling.
- The rimless wheel is renamed `rimless_wheel` and rebuilt after McGeer (1990), with
  rotational inertia and his closed-form steady gait; it reproduces his worked example.
  The name `walker` is kept for the simplest walking model of Garcia et al. (1998).
- New benchmark body `gull_glider`: the gliding gull of Harvey and Inman (2022, PNAS),
  ported from the authors' code and fitted coefficients, with a video demo. It reproduces
  the paper's counts of trimmed and stable wing configurations, its trim and mode ranges,
  and its gust decay times. The earlier `bird` body is relabelled a test body.
- New benchmark body `hauser_network`: a random recurrent network of cubic springs and
  masses, ported from the Matlab toolbox of Hauser et al. (2011), with their Volterra and
  NARMA tasks and a video demo. It reproduces the paper's qualitative result: a linear
  readout of the spring lengths emulates both systems, a linear model on the raw input
  does not.
- AvInertia (Harvey et al. 2022) ported to Python as `mibook.bench.avinertia`: the inertia
  of a bird as a composite of simple solids, for every wing shape at once, with the
  neutral point and static margin of the paper. It reproduces the paper's published
  results (pigeon wing inertia, centre-of-gravity shifts, inertia ratios, and the count of
  stable, unstable and switching species). A small subset of the specimen data ships with
  it; the full dataset is read from a path.
- The soft arm is now a chain of rigid links with elastic joints in MuJoCo (the
  pseudo-rigid-body discretization of a beam), anchored to the silicone arm of Nakajima et
  al.; it absorbs the tentacle benchmark and can grasp a cylinder. It passes textbook checks
  (static tip deflection and first bending frequency, both within 0.5 percent), keeps the
  Gibbs law under thermal forcing, and wraps the object. A PyElastica Cosserat-rod version
  was tried first and dropped: it was slow and its contact was unstable. MuJoCo is the
  optional `physics` extra. The earlier spring-ladder arm is kept as the test body
  `ladder_arm`. The roadmap now records the benchmark standard and audit.
- General handling of unstable bodies in `mibook.bench` (priors, steady-state rates,
  canonical mirror stabilization, nonlinear mirror feedback), a `pendulum` benchmark, and a
  research note. `mibook.bench.animate` renders video demos of every benchmark.
- New research note (T7, T12): transforming and storing in nonlinear bodies, with a figure
  (`fig_nonlinear`) and code `mibook.bench.nonlinear_study`.
- The checks owed for the parameter notes (T11): exact finite-window Fisher information in
  linear time (`linear.window_fisher`, `mibook.bench.t11`), agreement with the spectral
  rates, the several-coordinate form of the leading-coefficient theorem, and the formula
  confirmed in Ljung (1999). Written up in the finite-answers note.
- New research note (T12): where compliance helps and hurts action, withstanding,
  perception and cost, on the leg and the bird, with a figure (`fig_regimes`) and code
  `mibook.bench.regimes`.
- New research note (T12): the measures of different approaches compared on the same linear
  bodies, with a figure (`fig_compare`) and the comparison code `mibook.bench.compare`. The
  legs gain a motor channel and a foot part.
- The landscape note gains four checked links (transfer entropy and directed information,
  Zahedi and Ay's measures in closed form, empowerment as a bound, and effective damping as
  dissipation per squared contact speed), with two corrections to the literature's guesses.
- Zahedi and Ay (2013) confirmed against the full text; the attribution chapter now states
  their normalization.
- New benchmark library `mibook.bench` (thread T12): fourteen benchmark bodies across
  linear, nonlinear, contact, fluid and collective tiers, an exact linear engine that runs
  in time linear in the window, a sampling engine for nonlinear bodies, and the shared
  measures. Code only; nothing in the book's text uses it yet.
- @prp-contact is now proved, not only checked (thread T3), with a remark (@rem-kl) that
  reads the bound as relative entropy and links it to KL control.
- New research note (threads T10 and T12): how other approaches to mechanical intelligence
  relate to the book, from a first survey of 95 papers, with four proved links checked by
  `tests/test_bridges.py`.
- New Part IV, *Nonlinear bodies*, with one chapter (@sec-memory) that folds in the
  research notes on a mechanical bit, writing it, a bit inside a body, and erasure. The
  notes stay as short dated records.
- New research note (thread T7): erasing a mechanical bit, and the cost of a
  write-read-erase cycle against Landauer's bound.
- New research note (thread T7): a mechanical bit inside a body. A part reads a stored
  bit only if the element is in its load path, and the push-back that makes it readable
  also lowers its barrier.
- New research note (thread T7): writing a mechanical bit. A steady push beyond a
  critical force writes reliably; a sharp kick bounces back. The bit note now says what
  the wells are physically.
- New research note (thread T7, nonlinear bodies): a mechanical bit. A barrier keeps a
  record of an event exponentially longer than a linear body can, and a window of history
  holds what its first state holds about the past.
- New research note (thread T11): what a part's history can say without limit. One
  coefficient of the part's high-frequency motion decides whether its information about
  a property of the environment is finite; a part learns without limit only about its
  own mass and the dampers attached to it.
- New research note (thread T11): payload mass, and why some properties need a stated
  band. Information about masses and dampings grows with the band of motion resolved,
  because inertia sets the motion above a body's modes; a thermal bath with finite memory
  (new module `mibook.bath`) does not change this. A new open-problems limitation records
  it.
- New research note (thread T11): what the body knows about the stiffness of the ground.
  Its thermal motion carries it; the whole body learns it at half the ground's corner
  frequency in every design, and a part in proportion to the ground spring's share of
  its stored energy.
- The live book now changes only through reviewed releases: work goes to a `drafts`
  branch that tests and renders without deploying, and a release is a pull request to
  `main` with a quality-control checklist. Roadmap thread T7 now covers nonlinear bodies
  in general.
- The book's subject is now stated as information in the mechanism. Sensor, encoder and
  readout language is gone from the text; Part I's noise is called static noise.
- New research note: how information about the contact propagates through the body. A
  part of the body holds the force through an effective contact damping, and only
  internal dampers between the contact and the part erode it.
- New Part III, *Information inside the body*, with one chapter (@sec-inside) that folds in
  the research notes on propagation, chains, branching, two feet and terrain height. The
  notes stay as short dated records.
- New research note (thread T11): what the body knows about the height of the ground.
  Inside the body height and force propagate alike; at the contact, stiffness helps for
  height and not for force.
- The preface, the first chapter and the open problems now say that contact force is the
  running example and that the environment also includes terrain, ground properties,
  payloads and contact state. New roadmap thread T11.
- New research note: two feet on the ground. The body knows the total load through the
  contact dampers alone; the split between the feet also pays for the dampers on the
  path between them.
- New research note: parts with several coordinates, and branching bodies. A part holds
  the force through the best pattern of forces on it, and in a tree only the path from
  the contact matters at low frequency.
- New research note: how information spreads along a chain. A reciprocity formula gives
  each internal damper's cost, losses on the way to a part accumulate, a static law
  holds on chains and rods, and the SEA's spring deflection holds the force only through
  the rotor's inertia.
- The Langevin chapter compares the whole body with the rotor under thermal and static
  noise. Static energy noise ranks the rotors as thermal noise does; the 5.9-bit
  misranking belongs to a fixed angle noise.

## v0.1 (2026-11-21)

First version of the book.

- Part I, *Information in mechanisms*: the energy metric, its invariance and noise law,
  the port-Hamiltonian structure of the whitened dynamics, bodies with different numbers
  of coordinates (the stiff-SEA limit and the duplicate-readout artifact), attribution and
  morphological computation, and continua, gears and floating bases.
- Part II, *Is energy the right choice?*: the uniqueness theorem, the proof that free
  motion cannot create information under energy noise, the alternatives compared, and the
  Langevin body with its routing results.
- Open problems, the first research note, the roadmap, and the sources appendix.
- 27 tests pin every number in the text.
