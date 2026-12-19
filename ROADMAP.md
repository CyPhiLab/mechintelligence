# Research roadmap {.unnumbered}

This page is the working plan for the book. It lists the open threads and the next step
on each, and keeps a dated record of findings and decisions. It is updated at the end of
every working session. The book itself is not planned in advance; chapters grow out of
the findings recorded here.

## How we work

- **Session protocol.** Each session starts by reading this page and ends by updating it:
  thread statuses, findings, decisions, and a changelog entry if anything was published.
- **From finding to page.** A question becomes a thread here. Exploration happens in
  scratch code. A result that holds up gets a function in `mibook` and a test in
  `tests/`, then a dated research note (status *exploratory*). The note is folded into a
  chapter once its result is checked, its proofs are labelled, and it connects to the
  existing material. The note stays as the dated record and links to the chapter.
- **Checked numbers.** Every number in the text is computed by `mibook` and pinned by a
  test. Figures are code cells that call `mibook.figures`.
- **Proofs.** An incomplete proof is titled "Proof sketch" and states what it assumes.
- **Citations.** Each citation is marked *full text* or *secondary* in the
  [sources appendix](appendices/sources.qmd).
- **Prose.** All text (chapters, notes, this page, the changelog and commit messages)
  is written and edited with the humanizer skill: no staged contrasts, closers or
  inflated claims, no em dashes in prose, plain verbs. It is also written in plain
  textbook language: define each term before using it, prefer common words to jargon,
  and explain each step so that a student new to the subject can follow it.
- **Releases.** The live book changes only through a reviewed release. Work in progress
  goes to the `drafts` branch, where every push runs the tests and renders the site
  without deploying. A release is a pull request from `drafts` to `main`; it carries the
  quality-control checklist in `.github/pull_request_template.md` and is merged only
  after the reviewer approves it. Merging deploys the site. Releases get dated tags
  (`v0.1`, `v0.2`, ...) and a changelog entry. Before a result goes to a venue, check that
  venue's preprint policy.
- **Scope.** The subject is information in the mechanism: what the body holds about the
  world, how it moves through the body, and what dissipation does to it. The world is
  more than forces: terrain geometry, ground stiffness and damping, payload mass,
  friction and contact state are environmental quantities too. Contact force is the
  running example, and results should say which quantity they are about. Results are
  stated for the body and its parts. The theory of how a controller uses what the body
  holds is in scope too: which information matters for a task, what the body's
  information saves a controller with limited capacity, how robust a body is to changes
  in its environment, and how a controller can move the body to learn more. Learned
  controllers, the probing of neural networks, and hardware are outside the book.
- **Generality.** A result is stated for a general environmental quantity: an input or a
  property that enters the body at a stated place (a port). A contact force, a terrain
  height, a ground stiffness and a gust are examples of such quantities, and no
  statement should depend on which one is meant unless it says so. Every result is
  checked on more than one benchmark body.
- **Branches.** `main` is the live book and is changed only by merging a release pull
  request. All other book work goes to `drafts`. Changes to other repositories, such as
  the lab website, go through pull requests.

## Priorities (agreed 2026-11-25)

1. Close the open checks: verify or refute the unchecked links in the
   [landscape note](notes/2026-11-25-landscape.qmd) with `mibook.bench`; confirm the
   *secondary* citations now available in full text (T10, T1). *Done 2026-11-25* for four
   links (two corrected) and for Zahedi and Ay (2013); the others marked secondary in T1
   are not in the collection. The Ljung-Whittle link moves to item 4; the D-optimal
   correspondence needs only a careful statement.
2. First comparison study (T12): every measure, at the book's resolution, on the linear
   benchmarks (legs, Hauser network, vibrissa; redone 2026-12-04 without invented bodies). Where do the measures rank designs and parts
   alike, and where do they part? Test the draft axes against the results. *First pass done
   2026-11-25* ([comparison note](notes/2026-11-25-comparison.qmd)); to do: other seeds and
   input levels.
3. Holding, acting and paying on one body (T12): information about the environment,
   empowerment, controller effort and energy cost on the SEA stiffness sweep and the bird's
   shoulder. Framed as an open question, not a trade-off assumed in advance: compliance can
   help action (energy storage and return, impact protection, smoother force, conforming to
   terrain) as well as hurt it, and likewise for perception. Map the regimes where it helps
   or hurts each, and find what decides. *First pass done 2026-11-25*
   ([note](notes/2026-11-25-holding-acting-paying.qmd)): the band relative to the compliant
   element's resonance decides action and withstanding; perception beyond a spring never
   improves; the loss model decides cost. To do: nonlinear effects (stance energy return,
   impacts, conformation).
4. The checks owed under T11 before the parameter notes enter a chapter. *Done
   2026-11-25*, except the question of definition below (see the
   [finite-answers note](notes/2026-11-22-finite-answers.qmd), "Checks of 2026-11-25").
5. Nonlinear comparisons: memory capacity against information on the soft arm; hysteron
   networks at finite temperature (T7, T12). *First pass done 2026-11-25*
   ([note](notes/2026-11-25-nonlinear-comparisons.qmd)); to do: other readouts and input
   periods for the arm, lifetimes fitted for the chain, heat separated from stored energy.
6. The classification frame in the opening chapter, and the targeted links into
   chapters, once 2 and 3 have tested the axes.
7. Release, on the reviewer's polishing timeline: QC pass and release pull request.

Parked until a study needs them: the fluid-noise question, closed-loop contact through
directed information, T5, T6, compiled force kernels, T4.

## Threads

Order is chosen together at the start of a session. Status is one of *active*, *queued*,
*parked* or *done*.

**T1. Foundations of the energy metric.** *Done*, except for one open item.

- Where: @sec-energy-metric, @sec-right.
- Open: confirm the citations marked *secondary* against the sources. The PDFs that could
  not be fetched automatically are Li, Li and Fritzen (2007); Moore (1981); Kubo (1966);
  Lee, Wensing and Park (2020); Zahedi and Ay (2013); Cover and Thomas, chapters 9 and
  12; Kammer (1991); Geveci (1984), or Baker (1976) or Dupont (1973).

**T2. How information propagates through the body.** *Done.*

- Question: how much of the body's information about the contact does each part of the
  body hold, and what erodes it on the way?
- Done (2026-11-21, [research note](notes/2026-11-21-information-propagation.qmd)): a
  part holds the force through an effective contact damping $b_{\rm eff}(\omega)\ge b_c$,
  and $\rho=b_c/b_{\rm eff}$ is its spectral share. Losses come only from internal dampers
  between the contact and the part. Closed forms for the SEA's rotor and link.
- Done (2026-11-21, [research note](notes/2026-11-21-chains.qmd)): by reciprocity, a
  damper costs its damping times the square of its stretch per unit contact motion when
  the body is driven at the part. In a chain these costs accumulate with distance; the
  static law is $\rho_k(0)=b_c/(b_c+k_c^2\sum_{j<k}b_j/k_j^2)$, mesh-independent on a rod.
  Dampers beyond the part add backflow, and the contact node loses near the modes of the
  body clamped at the contact. The SEA's spring deflection holds the force only through
  the rotor's inertia.
- Done (2026-11-21, [research note](notes/2026-11-21-branching.qmd)): a part with
  several coordinates holds the force through $b_c$ plus the cost of the best force
  pattern on it. A group of chain nodes holds statically what its nearest node holds. On
  the contact side of a bridge element every damper costs the same for all parts beyond.
  In a tree only the path from the contact matters statically; side branches act in band
  through backflow.
- Done (2026-11-21, [research note](notes/2026-11-21-two-contacts.qmd)): with two feet
  down the whole body sees the forces through $B=(JD^{-1}J^\top)^{-1}$ at every frequency.
  For a tree, $B=B_c+b_\times L$ with $b_\times$ the dampers between the feet in series:
  the total load is seen through the contact dampers alone, the split also pays for the
  path between the feet. A one-coordinate part sees one mix of the forces, weighted by how
  much each foot moves when the part is pushed.
- Done (2026-11-21): the four notes are folded into @sec-inside (Part III), together with
  the terrain-height result of T11. The notes stay as dated records.

**T3. The Langevin body as the default noise model.** *Done.*

- Question: can the discrete-time constant in @prp-contact be proved, not only checked?
- Done (2026-11-25): proved through relative entropy. Sampling never beats the
  continuous-time (Girsanov) rate, $g\le\Delta t\,JD^+J^\top/(2\sigma_T^2)$ at every step,
  and one explicit linear statistic reaches it to first order. Both steps are the
  Cauchy–Schwarz inequality; @rem-kl reads them as data processing between path and sample.
  Checked by `tests/test_bridges.py`, including singular $D$ and a case outside the
  hypothesis.
- Open: the gap below the bound closes like $\Delta t^2$ in every case checked; only
  $O(\Delta t)$ is proved. The ground-stiffness rate is not covered, because there the
  parameter also changes the noise covariance.

**T4. Predictive validation on the Go2 designs.** *Parked: needs data.*

- Question: which of the total information, the share held by a part and $I(W;X\mid A)$
  best predicts
  closed-loop tracking error across designs and seeds?
- Depends on: the RL training pipeline and trained policies from the quadruped
  experiments, which are not in either repository.

**T5. The Langevin body in the MuJoCo leg.** *Queued.*

- Question: does the analytic Langevin result (flat whole-body bits, rotor bits climbing
  with stiffness) hold in the nonlinear simulated leg?
- Next step: inject damping-matched noise forces in the simulation and estimate with
  InfoNCE. Needs the `sim` extra (torch and warp), ideally on a GPU.

**T6. Floating bases.** *Queued.*

- Question: how should base positions that store no energy be treated?
- Options: keep velocities only; regularize with $\omega_{\rm ref}^2H$ and sweep
  $\omega_{\rm ref}$; use gravity and contact stiffness at the operating point.

**T7. Nonlinear bodies.** *Active.*

- Question: what carries over when the body is nonlinear? Everything so far is linear,
  and the energy metric is a fixed quadratic form.
- Kinds to treat: nonlinear springs (stiffening, softening), configuration-dependent
  inertia $H(q)$ at large motions, contact that switches on and off (lift-off, impacts,
  friction), and multistable elements that store bits (mechanical memory).
- What changes in the framework: the Gibbs law becomes $\exp(-V/\sigma_T^2)$ on a
  non-quadratic potential, so noise is no longer Gaussian; the energy metric becomes
  local, along a trajectory (@rem-scope); and information has to be estimated without
  the Gaussian formulas, for example by simulation with a neural estimator (as in T5).
- Done (2026-11-22, [research note](notes/2026-11-22-mechanical-bit.qmd)): a bistable
  element keeps a bit written by the environment for a time growing like
  $e^{\Delta E/\sigma_T^2}$ (Kramers; simulated rates 7% to 15% below the formula), while a
  harmonic element forgets the same push in a few relaxation times. For a Markov body, a
  window of history holds exactly what its first state holds about a past event.
- Done (2026-11-22, [research note](notes/2026-11-22-writing-a-bit.qmd)): writing the
  bit. A sharp kick bounces back and records at most 0.72 bits (barrier $8\sigma_T^2$); a
  steady push beyond the critical force $8\Delta E/(3\sqrt3a)$ records 0.93 to 0.96 bits at
  3.6 to 4.3 barriers of work, so the cost grows with the log of the bit's lifetime.
- Done (2026-11-22, [research note](notes/2026-11-22-bit-in-a-body.qmd)): a bit inside
  a body. The bit shifts the body's static shape; a part reads it only if the element sits
  in its load path (on the SEA, a bistable series element is invisible to the link); the
  body's push-back $k_{\rm eff}$ makes the bit readable and lowers its barrier by
  $(1-2k_{\rm eff}/k_w)^2$; reading a small shift takes a window, at the zero-frequency
  push-on-the-part rate.
- Done (2026-11-22, [research note](notes/2026-11-22-erasing-a-bit.qmd)): erasure. The
  four-stage protocol costs $1.37\,\sigma_T^2$ at $\tau=5$ and $0.695\,\sigma_T^2$ at
  $\tau=200$, approaching Landauer's $\sigma_T^2\ln2$ with a $1/\tau$ excess; slow erasure
  leaks (1.2% errors). In a cycle the push-driven write ($\approx29\,\sigma_T^2$) dominates;
  reading costs no work.
- Done (2026-11-25): the four T7 notes are folded into @sec-memory (Part IV). The notes
  stay as dated records.
- Next steps: a part watching a bit being written; erasing a bit inside a body; a
  stiffening ground spring.

**T8. Information over time.** *Active.*

- Question: when does information about the environment arrive at each part of the
  body, how long does it stay there, and how does that depend on the transmission?
  Extends the temporal Shapley analysis.
- Measures to compare: transfer entropy, directed information, Fisher transfer entropy
  (Prokopenko and colleagues, 2015), and the information a part holds within a finite
  time after the environment changes.
- Done (2026-12-18, `mibook.bench.transient`, note 2026-12-18 arrival): for a one-sample
  event at the input, the bits in a part's record against time, the bits in one
  snapshot against time, and the most bits any input of limited power can put into the
  record over a horizon. On a uniform chain the time to half of the final bits grows
  linearly with distance at 94% of the wave speed. A snapshot forgets the event at twice
  the slowest damping rate visible at the part (proved for one mode); the record never
  forgets. The capacity over a horizon grows linearly at the frequency-domain rate, with
  an offset that depends on the design. Two expectations failed: the low-frequency
  group delay does not predict arrival, and the static path law of T2 gives the final
  bits only for slow events.
- Next step: a formula for the capacity offset; arrival against event size; the whisker.

**T9. Relevance and limited controllers.** *Active.*

- Question: which part of what the body holds matters for a given task, and how much
  computation does it save a controller whose own information processing is limited?
- Approach: treat the body as the first of two channels, from the world to the body and
  from the body to the action, and trade expected reward against the information used in
  each (bounded rationality in the sense of Genewein and colleagues, 2015). For linear
  bodies with Gaussian noise and quadratic costs both terms have closed forms. Already
  proved: the information held about a force equals the KL control cost of applying it
  (@rem-kl).
- Related measures: the information bottleneck (Tishby and colleagues), task-driven
  bottlenecks (Pacelli and Majumdar, 2020), $I(W;X\mid A)$, and the bound of mutual
  information by Fisher information.
- Done (2026-12-14): the channel from the body to a controller with a limited input. The
  information bottleneck and distortion-rate curves in closed form from the mode
  signal-to-noise ratios (`mibook.bench.relevance`, note 2026-12-14 relevance). A weak
  mode costs about 1.66 bits to pass on 90% of what it holds, however little that is, so
  parts that spread their bits over weak modes need larger messages. On the network the
  ranking of parts by bits held differs from the ranking by what a small message delivers.
- Done (2026-12-18): the best action of a controller with a limited rate, for any linear
  task with a quadratic cost (`mibook.bench.rationality`, note 2026-12-18
  limited-controller). The error is a floor set by the body plus a term that falls with
  the rate by reverse water-filling over task modes; with a price per nat the modes
  switch on one at a time. Compared with a sensor designed for the task at the same
  number of bits, the body loses little when the task is the whole force profile and
  much when the task is its slow part. Also checked on the leg: the KL divergence
  between nearby grounds is half the Fisher information times the squared step, and
  the information about ground stiffness stays below $\tfrac12\ln(1+\sigma^2F)$.
- Next step: a force-cancelling task; explain why the SEA with $k_s=1000$ does worse on
  the slow task than on the whole profile; verify the statement of Efroimovich's bound
  against the source before it enters a chapter.

**T11. Environments beyond force.** *Active.*

- Question: what does the body hold about environmental quantities other than a contact
  force, and do the T2 results carry over?
- Three kinds to treat. Prescribed motions, such as terrain height $z$, which enter
  through the contact spring and damper as the force $(k_c+i\omega b_c)z$. Parameters of
  the dynamics, such as ground stiffness, ground damping, payload mass and friction,
  which change $K$, $D$ or $H$ and the energy metric with them. Discrete states, such as
  contact or no contact and contact location, which change $J$.
- Done (2026-11-21, [research note](notes/2026-11-21-terrain.qmd)): terrain height
  enters as the force $k_cz+b_c\dot z$. Inside the body nothing changes (each part holds
  the same spectral share as for force); at the contact the two questions part ways.
  Stiffer ground helps for height and not for force; damping always hurts for force and
  hurts for height only up to $b_c=k_c/\omega$.
- Folded into @sec-terrain.
- Done (2026-11-22, [research note](notes/2026-11-22-ground-stiffness.qmd)): ground
  stiffness as an unknown parameter. One thermal snapshot of a part carries Fisher
  information $\frac12\varepsilon^2$ about $\log k_c$, with $\varepsilon$ the ground
  spring's share of the stored energy when the part is pushed. The whole body learns
  $\log k_c$ at $k_c/(2b_c)$ per second for every design (proof sketch, confirmed
  numerically). The SEA's rotor learns far less about stiffness than about force.
- Done (2026-11-22, [research note](notes/2026-11-22-mass-and-resolution.qmd)): payload
  mass. A velocity snapshot follows the same law with kinetic energy. Over time,
  information about masses and dampings grows with the band of motion resolved,
  $(2\varepsilon)^2$ per hertz for the link mass and 1 per hertz for the ground damping;
  stiffness settles. A thermal bath with finite memory (Maxwell elements, consistent with
  fluctuation-dissipation, `mibook.bath`) gives the same growth, so the cause is inertia,
  not white noise.
- Done (2026-11-22, [research note](notes/2026-11-22-finite-answers.qmd)): which
  properties have a finite answer without an outside scale. A part's high-frequency
  spectrum is $c/\omega^4$ with $c=2\sigma_T^2p^\top H^{-1}DH^{-1}p$; the information rate
  about a property is finite exactly when it leaves $c$ unchanged, and otherwise grows by
  $(\partial_\theta\log c)^2$ per hertz. A part learns without limit only about what it
  touches: its own mass and the dampers attached to it.
- Decided (2026-11-22): answers about the masses and dampers a part touches, and every
  mass or damping question about the whole body, are given for a stated band, 100 Hz by
  default.
- To settle before these notes go into a chapter, since the reviewer is not yet
  convinced: confirm Whittle (1953) and Ibragimov and Rozanov (1978) against the sources;
  check the finite-window version directly (exact Gaussian Fisher information over longer
  windows, not only Whittle's formula); check the several-coordinate form and a chain;
  and ask whether a part's own mass and dampers belong to "the environment" at all.
- Done (2026-11-25): the Whittle-type formula confirmed in Ljung (1999), Eqs. 13.24–13.26
  (the 1953 and 1978 originals remain unread); exact finite-window Fisher information in
  linear time agrees with the spectral rates to four digits and reproduces the growth of
  4.00 per hertz for the link's mass; the several-coordinate form,
  $\operatorname{tr}[(c^{-1}\partial c)^2]$ per hertz, agrees with exact windows on a chain to
  three decimals. A caution: spectral rates of lightly damped bodies need very fine
  frequency grids; the exact window method has no grid.
- Open, for the reviewer: is a part's own mass (or a damper attached to it) "environment"?
  Proposed answer: a property is environment when it can change from task to task without
  redesigning the body (a payload, the ground); the body's own masses are design. On that
  reading, the only properties that need a stated band are environmental masses and dampers
  attached directly to the part reading them, such as a payload on the link read at the link.
- Next step after the decision: payload on the SEA and on the bodies of @sec-inside;
  whether $\varepsilon$ predicts what parts of chains and trees hold about the ground.
- Done (2026-12-14, [research note](notes/2026-12-14-ports.qmd)): the port version of
  @prp-contact. For any input column $B$ in the range of the noise $GG^\top$, the whole
  state's per-sample signal-to-noise ratio tends to $\Delta t\,B^\top(GG^\top)^+B$ and
  never exceeds it. Checked on the legs, the network, the whisker, the gull glider and a
  bird whose air damping carries thermal noise ($\kappa=c/2\sigma_T^2$ for every
  shoulder). The shipped `bird` and `foil` let the gust in through noise-free lag states,
  so their whole-state answer is unbounded.
- Next step: promote the port version into the Langevin chapter; give the air's damping
  its thermal noise in `bird` and `foil`; ask the same question for a property at a port.

**T10. Literature.** *Active.*

- Done (2026-11-25): first survey of 95 papers supplied by the reviewer, read in nine
  topic groups. One card per paper and a first map of the field are kept with the
  literature collection. The [landscape note](notes/2026-11-25-landscape.qmd) records five
  meanings of mechanical intelligence, draft axes, four proved links, and links still to
  check.
- Open: confirm the *secondary* citations (see T1); several sources, such as Zahedi and Ay
  (2013), are now in the collection in full text. Check the links listed as unchecked in the
  landscape note.

**T12. Common benchmarks for different approaches.** *Active.*

- Question: computed at the book's resolution on the same bodies, where do the measures of
  other approaches agree with the book's, and with each other, and where do they part?
  Measures: information held (the book), memory capacity, Zahedi and Ay's measures,
  transfer entropy, empowerment, control effort, and energy cost.
- Principle: every benchmark is *ready to go*, not fully studied. Ready means a model, a
  simulator with a declared noise, a connection to the shared measures, a test, and one
  baseline number. Studies are run when a question needs them.
- Code (`mibook.bench`), in three layers, so each body and each measure is written once:
  1. *Bodies.* One small interface: state, a stochastic step with declared noise, named
     environment channels (inputs such as forces, gusts and terrain; properties such as
     stiffness, mass and flow speed), and a linearization at an operating point where one
     exists.
  2. *Engines.* An exact engine for linear bodies with Gaussian noise, using the filtering
     (innovations) form so the cost grows linearly with the window, and frequency-domain
     formulas for rates. A sampling engine that simulates batches of trajectories for
     nonlinear and contact bodies, checked against the exact engine on linear ones.
  3. *Measures.* Information held about an input or a property, Fisher information, memory
     capacity, Zahedi and Ay's measures, transfer entropy, empowerment, energy cost and
     entropy production; control effort later.
- Benchmarks, in tiers:
  - *Linear, closed forms:* the rigid and SEA legs (ported first; must reproduce the
    book's numbers), random mass-spring-damper networks (the standard body of
    morphological and reservoir computing), a whisker-like beam touched along its length.
  - *Nonlinear, smooth:* a soft arm with stiffening springs; a chain of bistable elements
    (hysterons at finite temperature).
  - *Contact and switching:* a spring-loaded hopper; a compliant gripper holding objects of
    unknown mass or stiffness; a passive walker on an unknown slope; a soft tentacle
    grasping (planar discretized rod with contact); a hyper-redundant many-legged robot on
    rough terrain.
  - *Fluids:* a foil in a flow, including a vortex street (reduced-order unsteady
    thin-airfoil model with the street as a travelling disturbance; a point-vortex model as
    an upgrade; no CFD); gust rejection in a bird (longitudinal flight dynamics with a
    compliant wing root, a gust-response filter and a turbulence spectrum).
  - *Collectives:* a swarm of simple robots coupled physically or by local sensing.
- Open modeling question for the fluid benchmarks: turbulence is naturally part of the
  environment, so the resolution must come from the body's own dissipation. Settle it when
  those benchmarks are first used.
- Order: interface and engines; legs (regression against the book); linear tier;
  nonlinear tier; contact, fluid and collective tiers. Several sessions; the foil and the
  bird need the most care.
- Then: compute the measures on chosen benchmarks and test the draft axes against the
  results.
- Done (2026-12-18): all sixteen measures in one table on six linear families: the legs,
  the Hauser network, the vibrissa, the states of the gull, its wrist angles, and the
  foil at seven stream speeds (`mibook.bench.compare_all`, note 2026-12-18
  all-approaches). Three groups rank alike in every family: measures of a window record
  (bits, noise-free term, one-bit message, Shapley share), of one instant (memory
  capacity, snapshot information, capacity) and of one step (one-step transfer entropy,
  transfer by freezing). The groups agree on the legs and the foil and disagree on the
  gull, where the one-step measures reverse. Next: explain the gull reversal from its
  modes; set the gull's and the foil's noise from a physical source.
- Done (2026-12-18): a first comparison beyond the linear tier (`mibook.bench.estimators`,
  note 2026-12-18 beyond-linear). A nearest-neighbour estimator of mutual information
  (Kraskov, Stögbauer and Grassberger 2004) is checked against the exact engine on the
  legs, then used on the bistable lattice and the rimless wheel. The linear estimate
  and the nearest-neighbour estimate agree until elements of the lattice cross their
  barrier, or until the wheel's distance spreads by half a step; above that the linear
  estimate stays near 1 to 2 bits while the other keeps rising. The order of parts did
  not change with the estimator, but their shares did. Next: transfer entropy on these bodies; the Hauser network check.
- Done (2026-12-18, `mibook.bench.contact_study`, note 2026-12-18 contact-bodies): the
  same comparison on the hopper and the simplest walker. On the hopper the two
  estimates part when the leg is in the air at a reading, and the ranking of the leg
  models by information about the ground height then depends on the estimator. Zahedi
  and Ay's conditional measure, estimated on a few features, orders the two muscle
  legs as the information about the ground does and puts a passive spring (a test body
  of ours) first. On the walker the estimates part when some walkers fall. The
  information about the slope did not rise near the period-doubling threshold. Across
  the four nonlinear bodies the linear estimate first misses 0.1 bits at a mechanical
  event: a barrier crossing, half a step of spread, a flight phase, a fall. Next:
  confirm the published order of the leg models against Ghazi-Zahedi et al. (2016);
  the DC-motor leg.
- **Benchmark standard (agreed 2026-11-27).** Each benchmark (1) follows a published model,
  cited in its code; (2) reproduces a published result, or a textbook result where the
  model is a standard one, as a test; (3) passes a video check by the author. Bodies that
  meet none of these are kept only as labelled test bodies. Audit, 2026-11-27:
  - *Meets the standard:* legs (the book's own model, regression tests); hopper (Haeufle et
    al. 2010 with the legs of Ghazi-Zahedi et al. 2016; reproduces the 1.070 m apex);
    swarmalators (O'Keeffe, Ceron and Petersen 2017; the five states).
  - *Partly:* soft arm (MuJoCo link chain, the pseudo-rigid-body beam model of Howell
    2001; geometry after Nakajima et al. 2014, radii, modulus and damping assumed; passes
    the cantilever and first-mode textbook checks, equipartition and a grasp check; no
    published result reproduced yet); many-legged
    robot (physical side-view model, kinematic speed check; to be rebuilt in MuJoCo after
    Chong et al. 2023).
  - *Bird, awaiting the video check:* `gull_glider` ports the longitudinal gliding model
    of Harvey and Inman (2022, PNAS) from their code (AvianDynStab) and fitted coefficients
    (figshare c.5895032), with the alpha hull of the gull's measured joint angles. It
    reproduces the paper's counts and ranges exactly: 1,457 trimmed and 1,331 stable
    configurations, trim speed 11.8-29.8 m/s, shallowest glide 12.2 deg, short period
    8.9-41.0 rad/s, phugoid 0.45-1.10 rad/s, and the Fig. 6 decay times. Inputs:
    streamwise and vertical gusts. The old `bird` body (invented suspension model) is now
    a test body; it backs the provisional regimes note until that note is redone.
  - *Network, awaiting the video check:* `hauser_network` is ported from the authors'
    Matlab toolbox (Hauser et al. 2011; github.com/helmuthauser/Matlab_Morphological_
    Computation_Simulation, commit 1e7a17f): construction, time stepping, and the Volterra
    and NARMA task data, which our generators reproduce to 1e-11. Tested: the paper's Fig. 9
    result that a linear readout of the spring lengths emulates both systems while a linear
    model on the raw input does not (normalized test errors 0.04-0.28 against 2.0 and
    1.03). The paper prints no errors for the recurrent networks, so this is the
    reproduction available. The paper's numerical results (feedforward filter bank, robot
    arm) are not ported. The comparison note now uses `hauser_linear`, the network linearized about rest; the old linear `network` is a test body.
  - *Rimless wheel, awaiting the video check:* `rimless_wheel` (renamed from `walker`)
    follows McGeer (1990, Sect. 2.1) with rotational inertia. It reproduces his worked
    example (slope 0.02, leg 0.5 m, sigma 0.75: eta 0.90, 0.36 m/s); the simulated wheel
    settles on his Eq. 8 steady speed and balances gravity work against impact loss.
  - *Walker, awaiting the video check:* `walker` is the simplest walking model of Garcia
    et al. (1998). It reproduces the long step-period root 3.8121 of their Eq. 5, stable
    period-one gaits for 0 < gamma < 0.0151 (computed threshold 0.01509, an eigenvalue
    leaving through -1), the unstable short-period gait, the gamma^(1/3) law of Fig. 3
    (within 0.2% at small slopes), limping at 0.017, and falling above 0.019.
  - *Vibrissa, awaiting the video check:* `vibrissa` follows Birdwell et al. (2007) and Quist
    and Hartmann (2012): C2 geometry, a large-deflection rigid-link model and Birdwell's
    closed forms. It reproduces Birdwell's E2 area moment, his Eqs. 4, 6 and 8 at small
    angles (within 1.5%), and Quist's three claims (more curvature, more axial force; base
    forces spanning about three orders of magnitude with contact location; larger force
    with the concave side facing the object). The old `whisker` is now a test body (it backs
    the comparison note).
  - *Foil, awaiting the video check:* Theodorsen's typical section (NACA Report 496). The
    exact C(k) reproduces his Table II except three entries where the printed values
    differ from the exact function (F at k = 0.5; k = 0.1 and 0.025); the R. T. Jones lags
    the state-space model uses are within 0.015 of it; the model's flutter speed is within
    1% of the exact-Theodorsen flutter determinant (9.08 against 9.16 m/s, default section).
    An unchecked flutter number credited to Hodges and Pierce was removed.
  - *Bistable lattice, awaiting the video check:* `bistable_lattice` is the chain of
    Nadkarni, Daraio and Kochmann (2014), bistable from its spring geometry. It reproduces
    their double well (Eq. 8, Eq. 16), the discrete dispersion relation (Eq. 20), the small-
    amplitude wavelength, and a subsonic kink whose profile follows their Eq. 63 (RMS 0.03).
    Two printed equations disagree with their own definitions: Eq. 64 differs from the
    integral of Eq. 63 by a factor 2/sqrt(1 + d^2), and the bracket of Eq. 69 has the wrong
    sign; the code uses the definitions and the tests record both.
  - *Beam counter, awaiting the video check (2026-12-18):* `bodies/hysterons.py`
    (`beam_counter`) is the counting metamaterial of Kwakernaak and van Hecke (2023): a
    row of bistable beams in which each cycle of compression copies a state one cell
    along, with the printed critical and peak strains. It reproduces, as exact
    discrete-state matches, their Fig. 2b and 2c, the BAC pathway of Sect. III, Fig. 4c,
    4e and 4f, all 35 rows of supplement Tables III and IV, and the 23 states of
    supplement Fig. 8. Three statements in the paper's text disagree with the model:
    aaaa|bbb|ccc|bac under BAC ends in {1,1,2,0} where the text says {0,1,2,0}; the
    supplement says eight states and lists nine; the end state of Fig. 2c starts with a
    0. Declared noise: each critical strain shifted by a Gaussian of standard deviation
    $s$ per cycle (an assumption; the paper gives scatter between cells only). Baseline:
    11 cells hold 3.459 bits about the number of cycles with no noise and 2.294 at
    $s=0.003$; half is lost at $s=0.0048$ (note 2026-12-18 hysteron-memory). Bense and
    van Hecke (2021) was not built: its pathways are drawn, with too few thresholds
    printed to recompute them. This is the mechanical-memory benchmark that replaces the
    bistable chain.
  - *Owed:* gripper (the author will supply their Fin Ray model; more grippers may follow); a
    tapered soft arm with a logarithmic-spiral profile (Wang, Freris and Wei 2025, the
    SpiRob), which grasps by curling, as a body whose information varies along its length.
    Benchmarks must come from the literature (author, 2026-12-03).
    Standard results may be named without a source (author, 2026-12-03).
  - *Parked:* Raney et al. (2016) chain (`bodies/raney.py`, not registered). With the beam
    solved from the published dimensions and an assumed 5.4 mm depth, the element is
    bistable, but its forces are 2 to 2.4 times lower than Fig. S3B, it loses bistability at
    d = 16.7 mm where the measured element keeps it, and the predicted wave speed falls with
    d where the measured one rises (1.9 to 3.4 m/s). Depth only rescales force; the gap
    points to beam geometry not given in the paper. Not an active validation benchmark;
    resume only with the element drawing or the authors' V(x, d). Nadkarni et al. (2014) is
    the bistable-chain benchmark.
  - *Removed 2026-12-04:* `agents` (tethered agents), an invented body. The comparison study
    now uses the leg, the Hauser network (`hauser_linear`) and the vibrissa.
  - *Nakajima, task layer only (2026-12-04):* `bodies/nakajima.py` holds the input,
    targets, trial protocol and linear-regression baseline of Nakajima et al. (2013,
    Front. Comput. Neurosci.). It reproduces the baseline column of Table 2 within 15%
    and the target ranges of Fig. 4C. The printed Volterra scale A = 0.0001 contradicts
    both; A = 0.001 agrees with both and is the default. The arm is a discretized
    rigid-body model in MuJoCo (`NakajimaArm`, not registered): 20 plates on two hinges
    each, the 80 longitudinal springs as spatial tendons, the paper's drag and lift. It does
    not reproduce Table 2 yet (findings log). The missing values (ceiling mass and
    inertia, reference area, rho_o) are in Kang et al. 2011 (IROS) and Kang et al. 2012
    (Comput. Math. Appl. 64:1004-1016), requested from the user.
  - *Qiu curved beam, awaiting the video check (2026-12-04):* `bodies/qiu.py` (an element,
    not a registered body) has Qiu, Lang and Slocum's (2004) mode-superposition analysis
    and a discretized nonlinear beam. The analysis reproduces Eqs. 39-44; the beam
    reproduces the analysis with higher modes (f_top within 1%, zero crossings within
    0.01 h). It is the building block for the multistable assemblies of Shan et al. (2015).
  - *Shan tilted beam and assembly, work in progress (2026-12-04):* `bodies/shan.py` holds
    SI Tables I and II (`data/shan2015/tables.csv`), a 2D plane-strain FE of the tilted
    strip (Q1/P0, neo-Hookean, JAX derivatives) and the rows-in-series assembly of SI Eqs.
    S5-S9. Not yet a reproduction: Fig. 2c leaves the shape of the beam's ends open, and
    neither reading matches the tables (findings log).
  - *Parked:* many-legged robot. The real robot's geometry and the authors' simulator are
    not published, so the MuJoCo model cannot be checked against them.
  - *Test bodies, not from the literature:* `ladder_arm`, `network` (old random network), `bird` (old suspension
    model), `whisker` (old beam), `pendulum` (kept as a test body; the instability note now uses `gull_glider`),
    `bistable_chain` (nonlinear-comparisons note), `gripper` (until the Fin Ray model),
    `many_legged` (side-view model; the MuJoCo robot is parked).
  - *Sources requested (2026-11-27):* gull aerodynamic data (figshare c.5275490 and
    c.4334126; figshare is blocked from the container); Chong et al. 2023 PNAS and Chong
    et al. 2022 Bioinspir. Biomim. for the many-legged robot's leg length, module mass and
    friction; Hauser et al. 2011 supplementary material; the whisker, walker and foil
    sources.
  The soft arm and the tentacle are one benchmark. Order: soft arm, hopper, many-legged
  robot, network.
- **Licences to settle before a release.** The AvInertia port is a derivative of GPL-3
  code and carries GPL-3.0-or-later headers; the repository has no licence file yet, so
  how the subpackage fits needs deciding. The shipped specimen-data subset is from figshare
  item 14935659 (collection c.5503989); its licence could not be confirmed from here.
- **Simulator speeds (2026-11-27, this container, 4 cores).** Soft arm, simulated seconds
  per wall second: PyElastica Cosserat rod about 0.5 to 0.7, no gain from batching; SoRoMoX
  planar PCS, 5 segments, bending only, about 50 single and 65 batched with vmap (about 4
  with axial and shear strains, which force a 0.1 ms step); MuJoCo link chain, 20 links,
  about 16 single in a Python loop and 85 batched in MuJoCo's threaded rollout. MuJoCo was
  chosen for contact; SoRoMoX stays an option where parameter gradients matter.

**T13. Relating the approaches.** *Active.*

- Question: for each established way of measuring what a body computes or knows, what
  does it reduce to on a linear body with Gaussian noise, what does it assume, and what
  can it see that the book's measure cannot (and the reverse)? This is the working thread
  for the map of the 2026-11-25 decision.
- Approaches, with their place in the literature collection:
  - Zahedi and Ay (2013), morphological computation. Done for passive bodies and bodies
    with random actions (`bridges.zahedi_ay_linear`).
  - Geiger and Kubin (2013), information loss in deterministic input-output systems: an
    answer without noise. Done on the three linear families
    ([note](notes/2026-12-13-information-loss.qmd), `bench.approaches`).
  - Sinha and Vaidya (2018), information transfer in control systems, built to tell
    direct influence from indirect influence. Done on the leg, the network and the whisker
    ([note](notes/2026-12-13-information-transfer.qmd), `bench.approaches`).
  - Lozano-Durán and Arranz (2022), information-theoretic causality, modeling and
    control; Martínez-Sánchez, Arranz and Lozano-Durán (2024), SURD, which splits causal
    influence into redundant, unique and synergistic parts; Yuan and Lozano-Durán (2025),
    dimensionless learning (with T15).
  - Also Fisher transfer entropy, directed information (done), partial information
    decomposition (Williams and Beer), and the information bottleneck (with T9).
- For each: its reduction on linear Gaussian bodies, its place on the axes of the
  [landscape note](notes/2026-11-25-landscape.qmd), a computation on the benchmark
  families of `bench.compare`, and a test.
- Per-coordinate information (alone, added last, Shapley credit): done
  ([note](notes/2026-12-13-coordinate-credit.qmd)).
- Fisher transfer entropy: done ([note](notes/2026-12-13-fisher-transfer.qmd)).
- Lozano-Durán and Arranz (2022) and SURD (2024): done
  ([note](notes/2026-12-13-causality-leak-surd.qmd)).
- Information bottleneck (Tishby and colleagues): done with T9
  ([note](notes/2026-12-14-relevance.qmd)).
- Partial information decomposition beside SURD: done
  ([note](notes/2026-12-18-decomposition.qmd), `bench.decomposition`). Williams and Beer,
  SURD and the minimum-information split agree for a scalar Gaussian target and two
  sources; SURD equals Williams and Beer for any two sources; they separate on vector
  targets and with three sources. A closed form for two scalar readings gives the
  synergy from the two signal-to-noise ratios and the noise correlation. For a body
  under feedback, the synergy between state and action is set by the action noise and
  does not depend on the gain.
- Which measures are one function of a part's mode signal-to-noise ratios: done
  ([note](notes/2026-12-18-one-spectrum.qmd), `bench.spectrum`). Bits, memory capacity
  of the record, estimation error, capacity, the bottleneck curves and the noise-free
  loss are; Fisher information about a property, one-step transfer entropy and credit
  per coordinate are not. If one part's ratios dominate another's mode by mode, every
  measure of the first kind ranks them the same way, so such measures can disagree only
  where the lists cross (0 of 21 leg pairs, 120 of 378 network pairs).
- The map, redrawn ([note](notes/2026-12-18-map.qmd)): three questions place every
  measure computed so far on linear bodies. What is it about (an input, a property, the
  body's next state, a task)? Which record does it read (one step, one instant, a
  window, a rate)? Who reads it (any reader, a linear one, one with a limited rate, one
  coordinate among others)? Tested off the linear tier (note 2026-12-18
  records-beyond-linear, `bench.records_study`): on the bistable lattice the record
  still separates the measures; on the hopper at a 4 cm spread of ground height the
  linear reader also reorders them. The note gives the reduction of thirteen approaches in one
  table and two predictions that can fail. It is a working frame for the
  comparisons, not a chapter plan. "Who reads it" is split into what the reader can
  compute and what it sees (2026-12-19); "role of the number" is kept beside the three.
- Stationary covariance fixed (2026-12-19): the general Lyapunov solver was off on the
  vibrissa (diagonal up to 180%) and the whisker (5%); `LinearBody.stationary_cov` now
  uses $\sigma_T^2E^{-1}$ for thermal noise. Pins that moved: negative direct couplings on
  the whisker 749 to 800 of 1250; two whisker rows of the arrival note; SEA 70 rotor-only
  regret formula 2.50 to 2.63 (hold) and 1.53 to 1.63 (force), its Fisher anisotropy 9.0 to 9.6; the limited controller's
  prior-width information 0.499 to 0.487 and 0.098 to 0.101 (inside one standard error).
  The T11 window checks on the leg moved by 2e-4 and 3e-3, the size of the
  `window_fisher` round-off above. With `window_fisher` corrected (findings log,
  2026-12-19) they agree to 5e-6, and their tolerances are 1e-5.
- Numbers in the 2026-12-18 notes checked against their tests (2026-12-19). Allowing for
  rounding, most were pinned. New checks cover the rest of the comparison, arrival,
  estimator, design and probing tables. Left unpinned: numbers quoted from papers,
  numbers that repeat another note, sums of pinned numbers, and a few standard errors.
  Found and fixed on the way: a stale regret value (2.50 for 2.63) in the two-unknowns
  note. Index of what has been computed where: note 2026-12-19 coverage.
- Citations checked (2026-12-19). Yuan and Lozano-Durán (2025) read: the paper minimizes a
  Rényi error bound over the order; its public code maximizes Shannon mutual information
  (binning or nearest neighbours, CMA-ES), which is what `bench.groups.itpi_groups` does
  with another optimiser. Their code, run once on the 300 rotor designs, finds a leading
  group with cosine 0.967 (nearest neighbours) and 0.946 (binning) to ours; not pinned.
  Efroimovich (1979), read in the original: the bound in the limited-controller note is
  his Theorem 1 (Eq. 5) for a Gaussian prior, and the note now cites it.
- Measures about the body's own next state, in one table (note 2026-12-18 next-state,
  `bench.compare_state`): eleven measures on six families form no group at the 0.9 rule.
  Exact: total = self-prediction + leak; the leak equals Sinha and Vaidya's transfer from
  all other coordinates at once; $\mathrm{MC}_W$ is the sum of per-coordinate totals
  corrected by two total correlations. False: the sum of pairwise transfers equals the
  leak. Every one-step measure in bits grows like $\log_2(1/\Delta t)$ or falls to zero;
  rates into a noisy coordinate and differences between like bodies stay finite.
- Next step: a same-spectrum counterexample for one-step transfer entropy; an effective
  noise correlation for window records, to link the family results to the closed form;
  done (2026-12-19, findings log): `linear.window_fisher` now computes the Fisher
  information from the Kalman filter's derivative and is accurate at small readout noise
  (8.4685 at every readout noise from 1e-9 to 1e-7 on the pendulum case that gave 8.29
  and 26.39); the numbers that used it were rechecked.

**T14. How design shapes information.** *Active.*

- Question: which changes of a body's design (stiffnesses, dampings, masses, geometry,
  transmission ratio) change what it holds the most, which change it not at all, and do
  many designs fall into a few classes that hold the same information?
- Known so far: the whole body's information about a contact force depends on the
  contact damping only (@prp-contact), so every other design direction leaves it
  unchanged; parts are not covered by this.
- Next step: the gradient and Hessian of the whole body's and each part's information
  with respect to the logarithms of the design parameters on the legs; their leading
  directions and their null directions.
- Done (2026-12-18, `mibook.bench.design`, note 2026-12-18 design-directions): gradient
  and Hessian of the bits over the logarithms of the SEA leg's seven parameters. The
  whole body's bits move only with the contact damper, as @prp-contact says. Each part
  ignores the inertia or stiffness on its own coordinate (checked numerically, proof
  sketch). Every part ignores the change that scales the lever arm by $c$ and the
  rotor-side inertia, stiffness and damping by $c^2$ (proved). The rotor's gradient
  lies mostly along the stiffness ratio. The leading Hessian direction of the rotor and
  the link is not stable across series stiffnesses.
- Corrected (2026-12-18, note groups-that-govern): the own-coordinate rule is not exact
  for the sampled record. It holds to 0.001 bits within half an e-fold of the nominal
  design and fails by 0.07 to 0.72 bits per e-fold over a decade.
- Next step: say when the own-coordinate rule is exact (continuous time, noiseless
  reading); repeat on a second body.

**T15. Dimensionless coordinates from information.** *Active.*

- Question: can the Fisher information about a body's parameters find the dimensionless
  groups that govern what the body holds, without being told the quantity of interest?
- Approach: dimensional analysis says which products of parameters are dimensionless
  (the nullspace of the dimension matrix). Project the Fisher metric, written in the
  logarithms of the parameters, onto that nullspace; its leading eigenvectors are
  candidate groups. Compare with dimensionless learning (Yuan and Lozano-Durán 2025),
  which starts from a chosen output.
- Done (2026-12-18, same note): on the SEA leg the approach above does not find the
  group that governs what the rotor holds. With the noise temperature and the sampling
  time counted as parameters, the Fisher metric of a thermal record lies entirely on
  the dimensionless products (proved). Its leading groups are the sampling time against
  the rotor's period and the size of the thermal motion; the stiffness ratio carries
  0.6% of its trace. A regression of the rotor's bits on sampled designs, standing in
  for dimensionless learning (Yuan and Lozano-Durán 2025), finds the stiffness ratio.
  The Fisher metric finds what the record identifies best, which is a different thing
  from what governs a chosen output.
- Done (2026-12-18, `mibook.bench.groups`, note 2026-12-18 groups-that-govern): four
  metrics compared on the leg with ten log-quantities (the seven parameters, the noise
  temperature, the time step and the input scale), which make the bits exactly free of
  units. The gradient of the bits, the active subspace and a one-group search that
  maximizes mutual information with sampled bits (after Yuan and Lozano-Durán 2025,
  written from the published idea, not their code) agree on the leading group. The
  Fisher metric of the record's response to the force does not find it. The Fisher
  metric of the law of the error left about the force after the record is read does:
  every direction it ignores is ignored by the bits (proved), its leading direction has
  cosine 0.90 to 1.00 with the gradient, and it needs the input channel but no chosen
  output. Governing groups near the nominal design: rotor 5, link 4, spring deflection
  5, whole body 1, of the 7 that dimensional analysis allows.
- Next step: run the authors' estimator when their paper is in the collection; the
  two-group search failed with 200 samples; a second body; a proof of why the
  posterior-error metric ranks the governing groups first.

**T16. Robustness.** *Active.*

- Question: how much does a task's cost rise when the environment departs from what a
  body and its controller expect, and how does that rise depend on what the body holds?
- Approach: near a nominal environment, the Cramér–Rao bound links the best estimate of
  an environmental quantity to the Fisher information. A cost that is quadratic in the
  estimation error then rises, for any unbiased estimate, by at least
  $\tfrac12\operatorname{tr}(HF^{-1})$ to second order, where $H$ is the cost's curvature. Directions the body resolves poorly should cost the most.
  Find where passive estimation stops being enough and the controller must probe.
- Done (2026-12-14, prototype): LQR on the legs holding the foot still, tuned for a
  misjudged ground stiffness (`mibook.robustness`, note 2026-12-14 robustness). After
  85 ms of whole-body motion, $\tfrac12H/F$ is within 6% of the exact expected regret for
  every design. $F$ is the same for every design, so designs differ only through $H$.
  With little information (short windows, the rotor alone) the quadratic formula fails.
- Done (2026-12-18, `mibook.bench.robust2`, note 2026-12-18 two-unknowns): stiffness
  and damping of the ground unknown together, and a second task with a cost on the
  contact force. $\tfrac12\operatorname{tr}(HF^{-1})$ is within 4% of the exact expected
  regret for the whole body at 85 ms, for every design and both tasks. It fails for the
  rotor alone on the softer springs, where some tuning errors destabilize the loop. The
  statement that poorly resolved directions cost the most holds only when the Fisher
  matrix is lopsided (the rotor of soft springs, where the damping axis carries the
  regret); for the whole body the task decides the worst direction. The whole body's
  Fisher information about damping is not the same for every design (78.3 for the
  rigid leg, 87.7 to 88.8 with a series spring), unlike that about stiffness. A white
  contact force adds exactly $\sigma^2B_c^\top PB_c$ to the cost; for a repeating force
  profile the part a controller cannot cancel is $\sigma^2\sum m_i/(1+s_i)$ with the
  mode signal-to-noise ratios $s_i$ (proved for an ideal canceller at the contact). In
  open loop the cost's curvature in the stiffness error peaks just below the natural
  frequency of the leg on the ground.
- Next step: a closed-loop tracking task; why the damping entry for the stiffest spring
  does not approach the rigid leg's; a prior on the tuning error with bounded support,
  so that the exact regret is finite.

**T17. Moving to learn.** *Active.*

- Question: when a controller can choose how to move the body, how should it trade
  learning about the environment against doing the task, and does seeking information
  lead to recognizable behavior (probing, matching the environment's rhythm)?
- Approach: inputs that maximize the Fisher information the body gathers, compared with
  inputs that serve only the task and with mixtures of the two; also spreading effort in
  proportion to expected information, as proposed in work on movement for sensing.
- Done (2026-12-18, `mibook.bench.probing`, note 2026-12-18 moving-to-learn): with a
  known torque input $u$ the Fisher information about the ground stiffness is
  $F_0+u^\top Mu$, so the best probe of a given energy is the leading eigenvector of
  $M$ (proved). It sits at the ground's resonance for the rigid leg and stiff springs
  and far below it for soft springs, where the rule "match the environment's rhythm"
  fails; it also fails with heavy damping and with windows shorter than a period. The
  energy at which probing matches what standing still gives is about 2 thermal units
  for the rigid leg and 194 for the softest spring. With the regret of T16, probing
  pays only if the result is used for longer than a time that ranges from 32 s to 1457
  s across designs. Spreading effort in proportion to information keeps 55 to 73% of
  the gain with one unknown and is never better there.
- Second body (2026-12-19, `mibook.bench.probing_whisker`, note 2026-12-19
  whisker-probe): the vibrissa pressed against an object spring, probed by a torque at
  the follicle. The long-window gain always peaks at the object mode; the best probe sits
  there in 11 of 14 cases (7 stiffness ratios, 2 windows). For objects 1 and 3 times as
  stiff as the whisker the object mode needs about a second to ring up and the probe
  takes the next mode, 3.5 times better damped. So "probe at the ground mode" failed on
  the leg and "probe at the peak of the long-window gain" fails on the whisker; on both,
  the probe is a sinusoid at one of the body's modes.
- Next step: a tracking task; a probe designed for two unknowns; count the
  information that longer standing adds for free; a rule that predicts which mode the
  probe chooses.

## Findings log

Newest first. Each entry gives the finding, the test that pins it, and where it is
written up.

- **2026-12-19.** `linear.window_fisher` was inaccurate at small reading noise. It took
  [KL(theta || theta+h) + KL(theta || theta-h)] / h^2 with h = 1e-3. Each divergence is
  about h^2 F, a sum of terms of order one, so round-off was multiplied by 1/h^2 = 1e6.
  Against a 256-bit computation on the stacked record covariance, the old values were off
  by 3.6%, 120%, 7% and 0.1% at eps = 1e-9, 1e-7, 1e-6 and 1e-5 (pendulum, whole state,
  40 samples), and by 58%, 33%, 2% and 0.07% for its angle alone (100 samples). The SEA
  legs stayed within 0.3% at h = 1e-3 but were off by up to 32% at h = 1e-4. On the
  vibrissa the routine failed at every eps: the general Lyapunov solver gave it a
  stationary covariance with negative eigenvalues that missed the sampled Lyapunov
  equation by 5%, because position variances of about 1e-9 sit next to velocity variances
  of about 1e5 (`stationary_cov` now uses the closed form, entry under T13).
  The routine now sums the Fisher information of each innovation,
  E(de^T S^-1 de) + 1/2 tr((S^-1 dS)^2),
  from the Kalman filter and its exact derivative, in state coordinates balanced by
  `linear.state_scaling`. Every term is non-negative and the cost is still linear in the
  window. It agrees with the 256-bit reference to within 6e-8 on the pendulum, the SEA
  with k_s = 70 and the vibrissa at eps = 1e-9, 1e-6 and 1e-4, and with the Markov-chain
  formula for the whole state to 1e-10. Published numbers that moved: rotor of the SEA
  (k_s = 1e3) about log k_c, 3.3453 to 3.3456, now equal to the stacked value; window
  slope about the link's mass at the rotor, 31.13 to 31.15, now equal to the spectral
  rate; rotor of the softest SEA at eps = 1e-9, -0.011 to 0.01411. The others (71.213,
  8,398.1, 635.5, 43.2, 4.00 per hertz, F = 54.25 and its table, 6.31 and 0.390) are
  unchanged at the precision quoted. `tests/test_bench_linear.py` (stacked reference,
  Markov chain, smoothness in eps, soft rotor), `tests/test_bench_t11.py` (tolerances
  tightened to 1e-5), `tests/test_bench_rationality.py`; notes 2026-11-22 finite-answers
  and 2026-12-18 moving-to-learn. On the rotor in the limited-controller test,
  F = 3.3456 (the note's 3.346), and the error of the mean of the two sides now falls by
  four as h halves, to within 1%.
- **2026-12-18.** Beyond the linear tier. Nearest-neighbour estimator (k = 4), bias in
  bits at N = 500, 2000, 8000: joint dimension 4, -0.22, -0.06, +0.02; dimension 6,
  -0.75, -0.42, -0.16. Legs: low by 2 to 5%. Bistable lattice, force amplitude 1, 2, 4:
  nearest-neighbour 1.55, 2.75, 3.82 bits against linear 0.90, 1.06, 1.13. Rimless
  wheel: linear 2.0 to 2.5 bits, nearest-neighbour up to 4.8. Standard errors from three
  batches. `tests/test_bench_estimators.py`; note 2026-12-18 beyond-linear.
- **2026-12-18.** Design directions and dimensionless groups, SEA leg. Whole body: 37.74
  bits, -11.70 bits per e-fold of the contact damper, every other entry below 1e-4.
  Rotor gradient at k_s = 1e3 has norm 26.7 and cosine 0.88 with the stiffness ratio.
  Fisher metric of a 48-sample thermal record with nine parameters: rank 6, zero along
  every change of units. Leading groups for the rotor: 91.4% and 7.5% of the trace;
  stiffness ratio 0.6%. Regression on 60 designs: best dimensionless direction R^2
  0.951, cosine 0.90 with the stiffness ratio and 0.18 with the Fisher direction.
  `tests/test_bench_design.py`; note 2026-12-18 design-directions.
- **2026-12-18.** Arrival and persistence. Chain of 12 masses: fitted speed 299 links/s
  for half of the final bits against a wave speed of 316. Snapshot decay: rigid leg
  150.0 /s, chain 0.1919 /s, whisker 2.112 /s. Capacity offsets in bits: rigid -0.80;
  SEA rotor -0.54, -0.80, -1.23 at k_s = 200, 1e3, 1e4. Slow event on the chain: final
  bits ratio 0.4764 against the static path law 0.4762; one-sample event 0.031.
  `tests/test_bench_transient.py`; note 2026-12-18 arrival.
- **2026-12-18.** Moving to learn the ground. Probe frequency against the ground mode
  (92 to 98 Hz): SEA 70, 200, 1000 at 10.3, 22.0, 46.9 Hz; rigid 77.0 Hz. Crossover
  energy in thermal units, whole body, 85 ms: rigid 1.73; SEA 70 194; 1000 10.4; 1e5
  1.75. Time for probing to pay: rigid 139 s; SEA 70 1457; 3000 31.8. Reading noise
  1e-6. `tests/test_bench_probing.py`; note 2026-12-18 moving-to-learn.
- **2026-12-18.** Contact bodies. Hopper, muscle-fibre leg, ground height spread 1, 2,
  4 cm: nearest-neighbour 3.02, 3.94, 4.78 bits; linear 3.11, 3.35, 2.14. I(S';S|U):
  spring 2.37, muscle fibre 2.13, linearized muscle 1.26. Walker at slope 0.009, spread
  0.001, 0.002, 0.003: gap 0.00, 0.44, 2.20 bits with 0, 0.4%, 4.6% fallen.
  `tests/test_bench_contact_study.py`; note 2026-12-18 contact-bodies.
- **2026-12-18.** Groups that govern. Rotor at k_s = 1000, cosine with the leading
  active direction and variance explained by one group: gradient 0.970, 0.928; response
  Fisher metric 0.317, 0.104; posterior-error metric 0.950, 0.897; mutual-information
  search 0.970, 0.922 (three seeds: 0.965 to 0.989). Whole body: one group,
  sigma_a^2 dt / (sigma_T^2 b_c). `tests/test_bench_groups.py`; note 2026-12-18
  groups-that-govern.
- **2026-12-18.** Beam counter (Kwakernaak and van Hecke 2023). Bits about the number
  of cycles, 11 cells, threshold noise 0, 0.003: 3.459, 2.294 with cycle B; 3.459, 3.459
  with cycle C (margin 0.014 against 0.004). Bits about a three-letter word in
  aaa|bbb|ccc|bac: 3.778 of 4.755, 2.659 at noise 0.003. `tests/test_bench_hysterons.py`;
  note 2026-12-18 hysteron-memory.
- **2026-12-18.** Two unknowns. Expected regret in units of the no-control cost, whole
  body, 85 ms, hold task: rigid 8.57e-4, SEA 70 1.11e-4, SEA 1000 2.04e-3, SEA 3000
  3.12e-3. Force task against hold task: rigid 1.36 times, SEA 70 0.42 times. Remaining
  fraction of a repeating disturbance: whole body 0.046; rotor 0.046 rigid, 0.220 SEA
  1000. Open loop, rigid: curvature 2.26 at a quarter of the natural frequency, 22.7 at
  its peak (488.6 rad/s), 0.214 at twice. `tests/test_bench_robust2.py`; note
  2026-12-18 two-unknowns.
- **2026-12-18.** Records beyond the linear tier. Rank correlations, mean over 6 batches.
  Lattice, amplitude 3, early reading: window against one step 0.34 (the exact linear
  chain gives 0.29); window, general against linear reader, 0.98. Hopper, spread 0.5 cm
  and 4 cm: window, general against linear reader, 1.00 and -0.03; window against one
  step 0.83 and -0.57. `tests/test_bench_records_study.py`; note 2026-12-18
  records-beyond-linear.
- **2026-12-19.** Probing a whisker against an object. Whisker stiffness at contact
  0.0139. Best probe at 85 ms against object mode (Hz): ratio 1, 157.6 against 80.2;
  ratio 3, 172.3 against 100.5; elsewhere within 6 Hz of the object mode. Object-mode
  ring-up 0.78 to 0.98 s at ratios up to 3. `tests/test_bench_probing_whisker.py`; note
  2026-12-19 whisker-probe.
- **2026-12-18.** Next-state measures in one table. No group at 0.9; closest pair
  excess entropy and $\mathrm{MC}_W$ (lowest 0.89). Incoming transfer entropy minus leak
  from -0.08 to +5.0 bits. $\mathrm{MC}_W$ of the leg with series stiffness 1000: 18.40 =
  16.38 - 0.07 + 2.09. SEA leg, bits per doubling of the sampling rate: 4.00; gull 3.00.
  `tests/test_bench_compare_state.py`; note 2026-12-18 next-state.
- **2026-12-18.** Every approach in one table. Sixteen measures on six families. Lowest
  rank correlation inside each group: window record 0.93, one instant 0.96, one step
  1.00. Bits against one-step transfer entropy: legs 1.0, network 0.88, vibrissa 0.46,
  gull states -0.8, gull wrist angles -1.0, foil 1.0. Gull pitch rate: 140 bits alone,
  0.03 added last. `tests/test_bench_compare_all.py`; note 2026-12-18 all-approaches.
- **2026-12-18.** One spectrum, many measures. Memory capacity of the record =
  sum s_i/(1+s_i) = k - MMSE/sigma_a^2 = variance of the information density = slope of
  the nats against ln sigma_a. Crossing pairs: legs 0 of 21, network 120 of 378,
  vibrissa 10 of 21; bits and memory capacity reverse on one network pair (nodes 4 and
  5). Same spectrum, different answers: property Fisher 6.31 against 0.390 (pendulum,
  stiffness against damping); synergy 3.52 against 17.56 bits after a 45 degree turn of
  the readout. `tests/test_bench_spectrum.py`; note 2026-12-18 one-spectrum.
- **2026-12-18.** Decomposition. Two scalar readings with s_w <= s_b and noise
  correlation rho: R = 1/2 log2(1+s_w), Syn = 1/2 log2[1 + (sqrt s_w - rho sqrt s_b)^2 /
  ((1-rho^2)(1+s_b))], zero only at rho = sqrt(s_w/s_b). Vector target example: MMI
  redundancy 0.5, Williams-Beer and SURD 1/2 - 1/(2 pi ln 2) = 0.2704. Leg: rotor and
  link hold 2.2211 bits about the mean force at every stiffness, synergy below 0.01.
  Net synergy in 6 of 10 network pairs and 8 of 21 whisker pairs. Feedback (k_s = 1e3):
  synergy 0.0015, 0.1365, 2.2242 at action noise 1, 10, 100, at every gain.
  `tests/test_bench_decomposition.py`; note 2026-12-18 decomposition.
- **2026-12-18.** Limited controller. Rate for half the no-information error, rotor:
  rigid 9.11 bits, SEA 1000 13.12, SEA 70 and 200 cannot; a free first channel needs
  8.5. Reading the link saves 3.74 bits at k_s = 1000. Slow task: the rigid leg holds
  37.69 bits, 8.87 usable. Thresholds beta_2: rigid 0.524 to 0.527, SEA 70 1.15 to 14.0.
  Information about log k_c from the rotor at prior width 1: 0.487 +- 0.020 nats
  against 0.735 from 1/2 ln(1 + sigma^2 F). `tests/test_bench_rationality.py`; note
  2026-12-18 limited-controller.

- **2026-12-14.** The cost of not knowing the ground (prototype). LQR holding the foot,
  tuned for log k_c off by a Gaussian error of variance 1/F. Expected regret / (H / 2F) at
  85 ms (F = 71.2, every design): rigid 0.995, SEA 70 1.015, SEA 1000 1.057, SEA 1e4
  1.002; H / J: 0.244, 0.0104, 0.245, 0.355. Rigid at F = 10, 100, 1000: 0.970, 0.997,
  0.9997. Rotor-only estimate (SEA 1000, F = 3.3): 29 times the regret, ratio 1.46.
  `tests/test_robustness.py`; note 2026-12-14 robustness.
- **2026-12-14.** How many bits must a controller receive. Gaussian information
  bottleneck per mode, rho_i^2 = s_i / (1 + s_i); keeping fraction f of a mode costs
  f b_i + 1/2 log2(rho_i^2 / (1 - (1 + s_i)^-(1 - f))) bits, tending to 1/2 log2(1/(1 - f))
  for weak modes (1.66 bits at f = 0.9). Bits for 90% of what the part holds: rigid leg
  49.6 for 37.7 held, SEA k_s = 70 23.8 for 2.27 held. Network: 19 of 378 pairs of parts
  swap order at a rate of 1 bit (node 7 beats node 6 below 2.5 bits). Whisker: every
  rho^2 <= 0.056. `tests/test_bench_relevance.py`; note 2026-12-14 relevance.
- **2026-12-14.** Any input, any port. Proposition: if the input column B lies in the
  range of G G^T, g <= dt kappa and g = dt kappa (1 + O(dt)), kappa = B^T (G G^T)^+ B.
  At dt = 1e-5 s the ratio is within 1e-5 of 1 for eight channels on the legs, network and
  gull; the whisker reaches 0.9997. kappa = 8.333 for every leg. Quasi-steady bird with
  noise on the air damping: kappa = c / (2 sigma_T^2) for five shoulders; whole-body bits
  equal for k_s = 5, 50, 500 while the body velocity's bits are 168, 197, 386. Gull: kappa
  for the vertical gust falls from 2.0e12 to 1.3e10 as the wrist goes from 106 to 146 deg.
  `bird` and `foil`: gust outside the noise range, whole state unbounded.
  `tests/test_bench_ports.py`; [note](notes/2026-12-14-ports.qmd).
- **2026-12-13.** Lozano-Durán and Arranz's information leak and SURD. Observing only the
  SEA's motor side, the fraction of the rotor rate's next value that only the link explains
  rises with k_s: 2.1e-4 (70) to 0.675 (1e5), the same ordering as the rotor's share about
  the contact force. Proposition: for a scalar Gaussian target SURD depends only on the
  mutual informations of the source groups and equals the minimum-mutual-information
  split; only the best source has unique information, and the synergy is the total minus
  the best single value. Checked against SURD's assignment on exact specific information
  (quadrature), 100 random cases, 1e-12. Leg: unique 1.4616 (link angle) of 2.2222,
  synergy 0.0103. Whisker: unique only for dof 15; synergy 0.014 of 0.054.
  `tests/test_bench_approaches.py`; [note](notes/2026-12-13-causality-leak-surd.qmd).
- **2026-12-13.** Fisher transfer entropy about the Hauser network's hold stiffness, from
  thermal motion at 50 Hz. Knowing the rest of the body raises one step's Fisher
  information for 24 of 28 nodes (node 2: 0.0073 to 0.0629) and lowers it for four, clearly
  for nodes 11 and 20 (node 11: 0.00027 to 0.000052). A toy copy example gives -1/2. For
  the whole state one step equals the record's Fisher information per sample (network
  4.5030; leg 0.44447 against 0.44448); for node 2 the record gives 0.0687 per sample.
  `tests/test_bench_approaches.py`; [note](notes/2026-12-13-fisher-transfer.qmd).
- **2026-12-13.** Credit for single coordinates, in the history view with thermal noise.
  Leg (SEA 1e3): the four coordinates hold 102.5 bits alone against 37.74 together; every
  pair overlaps; none adds more than 1.81 bits last. Network (five nodes): Shapley ranking
  equals the ranking by bits alone; one weakly synergistic pair (+0.033 bits). Whisker: the
  base angle holds 0.030 bits alone, adds 0.072 last and earns 0.094 Shapley; every pair
  with the base is synergistic; dof 15 leads alone but dof 19 leads in Shapley credit.
  Proposition: readings with independent noise given the input cannot be synergistic.
  `tests/test_bench_approaches.py`; [note](notes/2026-12-13-coordinate-credit.qmd).
- **2026-12-13.** Sinha and Vaidya's information transfer (freezing the source). From the
  force to the SEA rotor: one step is the one-step transfer entropy (9.16e-7 bits); the
  sum over 120 steps is the window information (9.940 bits); the per-step value climbs to
  the directed-information rate (0.0933 against 0.0934). Between coordinates, the transfer
  can be negative although the coupling is direct: -0.0118 and -0.0123 bits across the
  SEA's spring, 594 of 1296 direct couplings on the Hauser network, 800 of 1250 on the
  whisker. So their Thm. 8 holds only in one direction. On a sampled body no one-step
  transfer is zero; from 16 to 64 kHz it falls 4-fold along direct couplings and 16-fold
  along chains of two, while the conditional transfer entropy falls 4-fold for both.
  `tests/test_bench_approaches.py`; [note](notes/2026-12-13-information-transfer.qmd).
- **2026-12-13.** Geiger and Kubin's information loss on the linear families of
  `bench.compare`. Every part (7 legs, 28 network nodes, 7 whisker coordinates) is lossless
  without noise: the map from the input profile to the part's trajectory has full rank
  (largest condition number about $10^3$), so the loss is zero for every part. The relative
  loss of a snapshot only counts coordinates (0.75 for every SEA rotor). The book's bits at
  noise scale $c$ are $k\log_2(1/c)$, the same for every design, plus a design term
  $\tfrac12\log_2\det(\sigma_a^2Z^\top Z)$, plus $O(c^2)$: the gap is $5.9\times10^{-7}$
  bits for the whole leg at $c=10^{-3}$. The design term ranks parts like the shares
  (Spearman 1.00, 0.99, 0.96 on legs, network, whisker); the noise-free condition number
  does not (1.00, 0.67, $-0.71$). `tests/test_bench_approaches.py`;
  [note](notes/2026-12-13-information-loss.qmd).
- **2026-12-04.** Shan et al. (2015) tilted beam, 2D FE with the SI's material and loading.
  With square ends (a rectangle clamped on its end faces), the bistable region matches
  Tables I and II at the four converged points checked, and E_in is 0.78-0.84 of Table I.
  E_out is 0.2-4.8 times Table II. With ends cut by the horizontal layers, the bistable
  region starts 5-10 deg higher in theta, and E_in at (theta + 5, t/L) matches Table I at
  (theta, t/L) within 2-6% for theta = 35-40. Table II's values sit near multiples of
  3.85e-4, so its small entries are coarse. The printed fit S4 is unusable beyond about
  2.3 mm because its coefficients are rounded; its peak (0.371 N, x8 = 2.97 N) agrees
  with the measured row collapse force of about 3.1 N. Mesh not converged (40 x 4); some
  runs fail to converge in Newton. `tests/test_bench_shan.py` pins the present state.
- **2026-12-04.** Qiu et al. (2004) curved beam at Q = 10, centre rotation held: a
  discretized nonlinear beam (80 segments, no modal truncation) gives f_top = 738 and
  f_bot = 366 E I h / l^3 against 743 and 369 from Qiu's analysis with higher modes (printed
  rounded: 740 and 370). Zero force at 1.334 h and 1.986 h (printed 4/3 h and 1.99 h).
  Eq. 38's printed coefficients (4.18, 2.18) and threshold (1.67) correspond to
  N2 = 2.89 pi, while the root of Eq. 4 is 2.86 pi, which gives 4.09, 2.09 and 1.65.
  `tests/test_bench_qiu.py`.
- **2026-12-04.** Nakajima arm with extensible compartments (prismatic strut, transverse
  springs, Eq. 8 volume force; spring masses lumped at their ends). Default masses, one
  trial: MSE ratios to the linear regressor 1.39, 0.78, 0.86 at R = 15 and 0.39, 0.20,
  0.61 at R = 60, so the arm beats the regressor at R = 60 and the error falls with R as
  in Fig. 5A (`tests/test_bench_nakajima.py`). Table 2's margins (0.18, 0.0075, 0.096) are
  not reached; the Volterra ratio stays at 0.5-0.8 for mass scales 0.1-1. At R = 60 the
  base turns at up to 28 rad/s and the compartments near the base stretch to about twice
  their rest length (mean 41 mm), against 18-22 mm in Fig. 4B. With the printed springs
  (4 x 196 N/m axially) and the printed input, centrifugal loading alone stretches the arm
  this far; the paper's arm must differ in something not printed, or the input is applied
  differently from how Eq. 16 reads.
- **2026-12-04.** Why the MuJoCo Nakajima arm differs (one trial each, sensitivity runs, not
  fits). (1) Linearity: at R = 15 the 80 spring lengths have 7 components holding 99% of
  their variance. Adding their pairwise products to the readout lowers the MSE ratio to
  the linear regressor from 0.82 to 0.072 (2nd order) and from 0.35 to 0.080 (Volterra),
  below Table 2's 0.18 and 0.096, but only from 0.23 to 0.10 on the 10th-order task
  (Table 2: 0.0075). At R = 60 the larger readout overfits. The paper's extensible
  compartments (strut, transverse springs, volume constraint) are a likely source of such
  squared terms; our compartments have fixed length. (2) Inertia: scaling the compartment
  mass (not printed) by 0.1 brings the R = 60 spring lengths to 13-27 mm (Fig. 4B:
  18-22 mm) and the ratios to 0.049, 0.006 and 0.36 (Table 2: 0.18, 0.0075, 0.096); by 2
  the arm goes unstable at this timestep. No single mass matches all three tasks. With
  results this sensitive to unprinted values, Table 2 cannot serve as a test target.
- **2026-12-04.** The MuJoCo version of the Nakajima arm, with the parameters the 2013 paper
  prints and stated stand-ins for the rest, moves about four times more than the paper's
  arm: at R = 60 its spring lengths span 0.010-0.033 m against 0.018-0.022 m in Fig. 4B.
  Its readout beats the linear regressor by factors of 1.0, 2.0 and 1.2 on the three tasks
  (Table 2: 5.5, 134 and 10), and its error grows with R from R = 5 to 60, where Fig. 5A
  shows the error falling from R = 15 to about 45-60. One trial each; not tuned. Not yet a
  benchmark.
- **2026-12-04.** Nakajima et al. (2013), Eq. 22 prints the Volterra scale A = 0.0001. That
  value gives a target ten times smaller than Fig. 4C plots and a linear-regressor MSE
  about 100 times below Table 2. A = 0.001 matches both (MSE 8.2e-4 against 9.28e-4).
  With it, the regressor's MSEs over 20 trials are 9.3e-7, 4.8e-4 and 8.2e-4 against the
  printed 1.01e-6, 5.05e-4 and 9.28e-4. Pinned by `tests/test_bench_nakajima.py`.

- **2026-11-27.** Many-legged robot (MuJoCo, after Chong et al. 2023): flat-ground speed
  grows with the number of modules N (0.18 m/cycle at N = 3 to 0.37 at N = 8), against the
  Science paper's Prop. 2 and text. Not caused by friction, mass, band stiffness, hip height
  or period (all tried), nor by yaw recoil (holding the head's heading leaves the trend),
  nor by the shorter body wave alone (the SM thrust model given the amplitude a short
  chain reaches drops only 13% at N = 3). The cause is roll: with xi = N/6 a robot shorter
  than six modules holds less than one wave of the contact pattern, so for long stretches
  most stance legs are on one side; the body rolls (sd 11 deg at N = 3, 2 deg at N = 8),
  30% of stance feet lose contact and the belly touches down. The size of the effect
  depends on the robot's lateral geometry (hip offset, leg sprawl, body width), which the
  papers do not give. Scratch diagnostics; `bodies/myriapod.py` stays unregistered.
- **2026-11-26.** Unstable bodies handled generally: window measures from a declared prior;
  steady-state rates from the Riccati equation (no stationary law needed); the canonical
  least-energy stabilization (unstable eigenvalues reflected) with its control power and
  the data-rate bound, for stationary measures; the same feedback for nonlinear bodies at an
  equilibrium. @prp-contact holds without stability, so the whole body's information about a
  push is the same for stable and unstable bodies. Redone 2026-12-03 on the gull glider:
  the unstable bird and the same bird under the canonical feedback hold the same
  information about a vertical gust, to $5\times10^{-4}$ at 3.2 kHz. `tests/test_bench_unstable.py`;
  [note](notes/2026-11-26-instability.qmd).
- **2026-11-25.** Nonlinear comparisons: the soft arm's degree-2 capacity comes mainly from
  large deflections (0.37 at 0.1 N with linear springs, 0.51 with strong stiffening, about
  0.03 at 0.02 N) and costs a little linear memory; the bistable chain keeps 1.38 of 1.46 bits
  about its peak force for 800 time units behind a 12 $\sigma_T^2$ barrier and 0.10 of 1.20 behind
  6 $\sigma_T^2$, for 50 to 97 $\sigma_T^2$ of work per write. `tests/test_bench_nonlinear_study.py`;
  [note](notes/2026-11-25-nonlinear-comparisons.qmd).
- **2026-11-25.** The T11 checks: exact finite-window Fisher information (linear time, no
  Whittle formula) matches the spectral rates on the leg to four digits; the link's mass
  grows by 4.00 per hertz, the rotor's stays at 31.1 per second; the several-coordinate
  form $\operatorname{tr}[(c^{-1}\partial c)^2]$ matches a chain to three decimals; Ljung (1999)
  confirms the Whittle-type formula. `tests/test_bench_t11.py`.
- **2026-11-25.** Compliance mapped across stiffness and frequency on the leg and the bird.
  A series spring raises ground force per torque from about $f_r/3$ to $1.1f_r$ (up to
  5.1 times) and lowers it above; it amplifies shocks at the rotor in that band and isolates
  above $1.25f_r$. The rotor never perceives the ground better than the rigid leg's rotor,
  and the spring never saves mechanical work per unit ground force (both proved); motor heat
  per unit force falls in the resonance band. The bird's shoulder perceives gusts equally at
  every stiffness (proved). `tests/test_bench_regimes.py`;
  [note](notes/2026-11-25-holding-acting-paying.qmd).
- **2026-11-25, redone 2026-12-04.** Measures compared on three families of linear
  benchmarks (the leg, the Hauser network linearized, the C2 vibrissa): measures about the
  contact force rank leg designs identically while $\mathrm{MC}_W$ reverses them; the motor's
  empowerment over the foot peaks at intermediate series stiffness; on the network the
  measures about the input largely agree (memory capacity against window information 0.80)
  and the hold is read at the springs to the fixed nodes; along the vibrissa the force and
  the contact point are held in different places ($-0.46$). Withdrawn with the invented
  bodies: the 0.35 and $-0.79$ of the first network, and the input's band as a new axis.
  `tests/test_bench_compare.py`; [comparison note](notes/2026-11-25-comparison.qmd).
- **2026-11-25.** Four links from the literature checked: with the whole state observed, the
  book's information about a white force is accumulated one-step transfer entropy and equals
  directed information; for a part, one-step transfer entropy misses nearly everything
  ($9\times10^{-7}$ against 0.093 bits per sample on the SEA rotor). Zahedi and Ay's measures
  coincide for a passive body and separate under random actions; feedback raised
  $\mathrm{MC}_W$ on the SEA, against the reading notes' guess. Empowerment bounds the
  information at equal power (5.10 against 1.69 bits). A part's effective contact damping is
  the dissipation, hence the entropy production, per squared contact speed when the part is
  shaken. `tests/test_bridges.py`; [landscape note](notes/2026-11-25-landscape.qmd).
- **2026-11-25.** The constant in @prp-contact is proved: $g\le\Delta t\,JD^+J^\top/(2\sigma_T^2)$
  at every sampling step, with equality to first order as $\Delta t\to0$. The information
  held about a force equals the KL control cost of applying it (@rem-kl). Four further links
  between the book and other approaches are proved: memory capacity and information share
  one Gramian spectrum; the thermal-force Gramian is the Gibbs law; $\mathrm{MC}_W$ is the
  excess entropy of the thermal motion; and the energy-share rule for a spring in series
  with the ground. `tests/test_bridges.py`;
  [landscape note](notes/2026-11-25-landscape.qmd).

- **2026-11-22.** Erasing a mechanical bit costs at least $\sigma_T^2(\ln2-H(p))$ for error
  $p$; the simulated four-stage erasure costs 1.372 down to 0.695 $\sigma_T^2$ as each stage
  lengthens from 5 to 200 time units, with a $1/\tau$ excess ($B=4.2$), and stays above
  its bound at every speed (`tests/test_erasure.py`;
  [research note](notes/2026-11-22-erasing-a-bit.qmd)).

- **2026-11-22.** A bit inside a body: a part reads it only through a load path. A
  bistable series element on the SEA moves the rotor by its full stroke and the link by
  exactly zero; a bistable motor latch is read by the link at 0.38 bits from a snapshot
  and 0.98 bits from 10 ms, and needs a barrier of 12 thermal energies to keep 8 inside the
  body. A nonlinear simulation matches the link's predicted shift to 3% and spread to 1%
  (`tests/test_bitbody.py`; [research note](notes/2026-11-22-bit-in-a-body.qmd)).

- **2026-11-22.** Writing a mechanical bit: a steady push at 1.1 to 1.3 times the critical
  force writes 98.5% to 99.4% of the time (0.93 to 0.96 bits) for 3.6 to 4.3 barriers of
  work; the best sharp kick records 0.72 bits because the element bounces back. At a
  barrier of $4\sigma_T^2$, 8% flip on their own and no write beats 0.57 bits
  (`tests/test_bistable.py`; [research note](notes/2026-11-22-writing-a-bit.qmd)).

- **2026-11-22.** A mechanical bit: from a barrier of 2 to 10 $\sigma_T^2$ the half-life of
  a bit in a bistable element grows 1,100-fold, while the same push in a harmonic element
  is forgotten after 1.3 to 2.2 time units. A window of a Markov body's history holds
  exactly what its first state holds about a past event (checked to $10^{-9}$ on the rigid
  leg) (`tests/test_bistable.py`; [research note](notes/2026-11-22-mechanical-bit.qmd)).

- **2026-11-22.** A part's history holds a finite amount per second about a property
  exactly when the property leaves the part's leading high-frequency coefficient
  $p^\top H^{-1}DH^{-1}p$ unchanged; otherwise the information grows by
  $(\partial_\theta\log c)^2$ per hertz. On the SEA all ten property-part pairs match: the
  rotor holds a finite 31.2 per second about the link mass while the link gains 4 per
  hertz (`tests/test_scale.py`; [research note](notes/2026-11-22-finite-answers.qmd)).

- **2026-11-22.** Information about masses and dampings grows with the band of motion
  resolved, because inertia sets the motion above a body's modes: on the rigid leg the
  link mass gains $(2\varepsilon)^2=2.25$ per second per hertz ($\varepsilon=0.75$) and the
  ground damping 1 per hertz, with white noise or with a bath of 0.1 or 1 ms memory. The
  0 to 100 Hz band holds 205 per second about the mass. Ground stiffness settles at 833
  per second. A velocity snapshot carries $\frac12\varepsilon^2$ about the mass
  (`tests/test_parameters.py`, `tests/test_bath.py`;
  [research note](notes/2026-11-22-mass-and-resolution.qmd)).
- **2026-11-22.** Correction before release: the first draft of the mass note blamed white
  thermal noise and proposed a bath with finite memory as the fix. Building that bath
  showed the growth is unchanged, and the note now gives the inertia explanation.

- **2026-11-22.** The body learns the ground's stiffness from its own thermal motion. A
  snapshot of a part carries Fisher information $\frac12\varepsilon^2$ about $\log k_c$
  ($\varepsilon$: the ground spring's energy share under a push at the part); the whole
  body learns at $k_c/(2b_c)=833$ per second in every design (71.2 in 85 ms, the
  stiffness to about 12%). The SEA's rotor holds 0.02% of that at $k_s=70$, against 6% of
  the force information (`tests/test_parameters.py`;
  [research note](notes/2026-11-22-ground-stiffness.qmd)).

- **2026-11-21.** Terrain height reaches the body as the force $k_cz+b_c\dot z$. Every
  design holds 38.21 bits about it, and each part's share matches its share of force
  information. On the rigid leg, height bits rise from 13.7 to 71.2 as the ground
  stiffens 16-fold while force bits stay at 37.74; ground damping lowers force bits
  monotonically but height bits only down to a minimum near $b_c=k_c/\omega$
  (`tests/test_terrain.py`; [research note](notes/2026-11-21-terrain.qmd)).

- **2026-11-21.** Two feet on the ground: the body always knows the total load through
  the contact dampers alone (47.22 bits in the stance example, whatever the internal
  damping), while the split between the feet pays for the dampers on the path between
  them (47.06 down to 37.24 bits as that damping grows 100-fold). Each foot holds its own
  force; the trunk holds the total load (8.45 bits) much better than the split (3.34)
  (`tests/test_contacts.py`; [research note](notes/2026-11-21-two-contacts.qmd)).

- **2026-11-21.** A part with several coordinates holds the force through the best
  pattern of forces on it. Statically a group of chain nodes holds what its nearest node
  holds, and in a tree only the path to the contact counts; in band a far node adds (node
  1 of the uniform chain holds 0.381, nodes 1 and 7 together 0.499) and side branches
  feed back (heavier swing-leg damping lowers the trunk from 0.242 to 0.214)
  (`tests/test_chain.py`; [research note](notes/2026-11-21-branching.qmd)).

- **2026-11-21.** Reciprocity gives the cost of every internal damper: drive the body at
  the part, and a damper costs $b_j|\text{stretch}_j/\text{contact motion}|^2$. Along a
  chain the costs of dampers on the way accumulate, and statically each costs
  $b_j(k_c/k_j)^2$. On a free rod the share converges under mesh refinement, and the
  contact point holds the least in band, losing near the modes of the rod clamped at the
  contact. The SEA's spring deflection holds 57% to 36% of the body's information,
  falling with stiffness (`tests/test_chain.py`;
  [research note](notes/2026-11-21-chains.qmd)).

- **2026-11-21.** Information is lost on its way through the body only at internal
  dampers. A part holds the contact force through
  $b_{\rm eff}(\omega)=b_c+1/(2\sigma_T^2q)$; with no internal damper every part holds
  everything. On the SEA at $k_s=70$ the link holds 98% of the body's information and the
  rotor 6%, and lowering the series damping raises the rotor's share
  (`tests/test_propagation.py`;
  [research note](notes/2026-11-21-information-propagation.qmd)).
- **2026-11-21.** Energy is the unique noise metric under five requirements, and
  invariance under free motion is equivalent to "free motion never creates
  information" (`test_uniqueness_step_four_identity`,
  `test_free_motion_creates_information_only_without_energy_noise`; @sec-right).
- **2026-11-21.** The frequency-weighted family $W_p$ converges in the stiff limit
  exactly when $p<2$; only action weighting ($p=-1$) also passes mesh refinement
  (`test_frequency_weighted_stiff_limit_threshold_is_p_equals_two`,
  `test_frequency_weighted_mesh_behaviour`; @sec-alternatives).
- **2026-11-21.** Data-driven whitening gives every body the same bits
  (`test_data_driven_whitening_erases_the_body`; @prp-datadriven).
- **2026-11-21.** Langevin body: the whole body holds the same bits in every design, set
  by the contact damping $JD^+J^\top=1/b_i$. The rigid leg's rotor holds 99.9% of that;
  the SEA's rotor climbs from 6% to 99.5% with stiffness. Static energy noise ranks the
  rotors the same way, while a fixed angle noise lets a resonant SEA win by up to 5.9 bits
  (`test_langevin_full_state_information_depends_only_on_contact_damping`,
  `test_langevin_information_reaching_the_rotor`; @sec-langevin).
- **2026-11-20.** Coordinate invariance, the port-Hamiltonian structure, the stiff-SEA
  limit with explicit rates, the 8.4716-bit double-counting artifact, SNR asymptotics,
  consistent Shapley noise, the closed form for $\mathrm{MC}_W$, mesh independence and
  the floating-base condition (the remaining tests in `tests/test_energy_whitening.py`;
  Part I).

## Decisions log

- **2026-11-21.** The work becomes a live textbook on GitHub Pages, published as results
  are checked; important results go to venues later. The book is not planned in advance.
- **2026-11-21.** Quarto for authoring (one source for the website and the PDF; numbered
  theorems with cross-references; figures from code).
- **2026-11-21.** A dedicated repository, `CyPhiLab/mechintelligence`, owned by the lab.
  It depends on the analysis library in `zpatty/quadruped-mech-info`, pinned to commit
  `2b25bca`, so the book's numbers stay reproducible.
- **2026-11-21.** The book is served at `mechintelligence.cyphilab.com` and linked from
  the lab website's navigation bar (CyPhiLab/CyPhiLab.github.io pull request 3).
- **2026-11-21.** Two-tier publishing: dated research notes, and chapters that absorb them
  once stable.
- **2026-11-21.** All prose goes through the humanizer skill.
- **2026-11-21.** Branch workflow: direct pushes to `main` for book content; pull
  requests for other repositories.
- **2026-11-21.** The book is live at `mechintelligence.cyphilab.com`, tagged `v0.1`. The
  Publish workflow installs Quarto and TinyTeX with `quarto-dev/quarto-actions/setup`,
  because `quarto install tinytex` hit GitHub's anonymous API rate limit on the shared
  runners.

- **2026-11-21.** Scope rule: the book is about information in the mechanism. Sensors,
  encoders and readout noise are out of scope until the mechanism is understood, and
  return later as their own threads. Thread T2 was reframed from a sensor's routing
  efficiency to the share of information held by a part of the body. The Langevin
  chapter now compares the whole body and the rotor, and Part I's noise is called static
  noise.

- **2026-11-21.** Environments are more than forces. Contact force stays the running
  example, but terrain geometry, ground parameters, payload and contact state are in
  scope, and results name the quantity they are about. New thread T11.

- **2026-11-21.** Thread T2 and the first T11 result are folded into a new Part III,
  "Information inside the body" (@sec-inside), rather than into the Langevin chapter:
  the material is about where information sits, not about whether energy is the right
  metric. Promoted notes become short dated records so theorem labels stay unique.

- **2026-11-22.** The live book is no longer updated as results come in. Work goes to
  the `drafts` branch, which tests and renders but does not deploy; the live book changes
  only when the reviewer approves a release pull request from `drafts` to `main`, with a
  quality-control checklist.
- **2026-11-22.** Nonlinear bodies are in scope for later: thread T7 widened from
  multistable elements to nonlinear springs, configuration-dependent inertia, switching
  contact and mechanical memory.

- **2026-11-22.** The book keeps the history view: what a part holds is what its whole
  trajectory holds, because computation over time will need it. Defining "holding" by the
  instantaneous state was considered and set aside.

- **2026-11-22.** Masses and dampings are reported for a stated band, 100 Hz by default,
  where the criterion of the finite-answers note says a band is needed. Accepted with
  reservations; the checks listed under T11 come first.

- **2026-11-25.** The live site is taken offline until the reviewer has polished the book;
  work continues on `drafts`, and the next release republishes it. The nonlinear notes
  are folded into a new Part IV, "Nonlinear bodies".

- **2026-11-25.** The book's goal is a map of mechanical intelligence: a way to classify
  it, and the relationships between the different ways people have thought about it. Other
  approaches are treated as other views of the same subject, not as rivals, and they are
  woven into the chapters where they bear on the question rather than kept in a separate
  related-work section. Where two approaches overlap, the book should say how they relate:
  when one reduces to the other, what each assumes, and what each can see that the other
  cannot. The literature informs the map but does not limit it; new ideas are welcome
  where the map has gaps.

- **2026-12-11.** A concept figure for proposals, the website and talks lives in
  `_figures/concept-figure/`, on the branch `claude/brave-clarke-rng04i` for now. It shows
  the Spirob, simulated with the lab's MuJoCo model and rendered in Blender, grasping a bar,
  with the world, body and controller in a row and three questions along the bottom. The
  glow along the body is a placeholder. Once the general body of thread T12 exists, the
  glow should show each link's computed share of the information.
  On 2026-12-14 the layout moved to its printed size, 6.5 inches wide with 8 pt labels, so
  it fits a standard page. The SVG is the file to edit; the README says how.

- **2026-12-13.** The scope widens to the theory of control that uses the body's
  information: task relevance, controllers with limited capacity, robustness, and moving
  to learn (threads T9, T16, T17). Learned controllers, neural networks and hardware stay
  outside the book. Results are stated for a general environmental quantity and checked
  on more than one benchmark (the "Generality" rule). New threads T13 (relating the
  approaches), T14 (how design shapes information) and T15 (dimensionless coordinates).

## Paper candidates

- **The energy metric is unique, and free motion cannot create information under it.**
  @thm-unique and @prp-work, with the comparison of alternatives. Possible venues: a
  robotics venue (RSS, ICRA, IEEE Transactions on Robotics) or a physics or
  information-theory venue.
- **The contact sets the ceiling; internal dissipation decides where information sits.**
  @prp-contact and @sec-inside (reciprocity, path laws, two contacts, terrain), ideally
  after threads T3 and T5.
