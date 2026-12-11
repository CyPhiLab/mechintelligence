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
- **Releases.** Dated tags (`v0.1`, `v0.2`, ...) with a changelog entry. Before a result
  goes to a venue, check that venue's preprint policy.
- **Scope.** The subject is information in the mechanism: what the body holds about the
  world, how it moves through the body, and what dissipation does to it. The world is
  more than forces: terrain geometry, ground stiffness and damping, payload mass,
  friction and contact state are environmental quantities too. Contact force is the
  running example, and results should say which quantity they are about. Sensors,
  readout noise and controllers come later, as their own threads. Results are stated
  for the body and its parts.
- **Generality.** A result is stated for a general body (any mass matrix $H$, damping
  $D$, stiffness $K$ and contact map $J$) and any environmental quantity, and checked on
  the benchmark systems of thread T12 and on randomly drawn bodies. No result rests on one
  model. A number in the text names the benchmark it comes from.
- **Branches.** Book content goes straight to `main`, which deploys the site. Changes to
  other repositories, such as the lab website, go through pull requests. This is a
  default and can change.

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

**T3. The Langevin body as the default noise model.** *Queued.*

- Question: can the discrete-time constant in @prp-contact be proved, not only checked?
- Next step: expand $B_d^\top Q_d^{-1}B_d$ in $\Delta t$, including the position-block
  terms, and show the leading coefficient is $J D^+J^\top/(2\sigma_T^2)$.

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

**T7. Nonlinear and multistable bodies.** *Queued.*

- Question: what does the framework say about mechanical memory, where the noise law is
  the Gibbs law on a non-quadratic potential?
- Next step: a bistable element with an energy barrier; bits stored against barrier
  height and noise energy.

**T8. Latency.** *Queued.*

- Question: when does information about the contact arrive at each part of the body,
  and how does that depend on the transmission? Extends the temporal Shapley analysis.

**T9. Relevance.** *Queued.*

- Question: which measures capture information relevant to the controller or the task,
  such as $I(W;X\mid A)$ or control information?

**T11. Environments beyond force.** *Active.*

- Question: can one method measure what the body holds about any environmental quantity
  (a force, the height of the ground, ground stiffness or damping, a payload mass,
  friction, where the contact is, whether there is contact at all), and do the T2 results
  carry over?
- Proposed method (2026-12-10, not yet checked). Collect the unknown environmental
  quantities in a vector $\theta$. For a given $\theta$, the body's recorded motion is
  Gaussian with a mean $\mu(\theta)$ and a covariance $\Sigma(\theta)$. The Fisher
  information measures how sharply the motion pins down $\theta$:
  $F=\partial_\theta\mu^\top\Sigma^{-1}\partial_\theta\mu
  +\tfrac12\operatorname{tr}(\Sigma^{-1}\partial_\theta\Sigma\,\Sigma^{-1}\partial_\theta\Sigma)$.
  The first term counts what $\theta$ changes in the average motion, and the second what
  it changes in the noise. When $\theta$ moves the mean linearly and leaves the noise
  alone, a Gaussian prior with covariance $\Sigma_\theta$ turns $F$ into the mutual
  information the book already computes, $\tfrac12\log_2\det(I+\Sigma_\theta F)$. The
  method needs only $H$, $D$, $K$ and $J$ as functions of $\theta$, so it works the same
  way on every benchmark.
- What the method predicts for each kind of quantity, to be checked:
  - A force or a prescribed motion (contact force, terrain height) moves the mean
    linearly. This is the case already treated.
  - A parameter of the dynamics (ground stiffness or damping, payload mass, geometry)
    changes $H$, $D$, $K$ or $J$. To first order, a small change $\delta\theta$ acts on
    the body as the extra force
    $-(\partial_\theta H\,\ddot{\bar q}+\partial_\theta D\,\dot{\bar q}+\partial_\theta K\,\bar q)\,\delta\theta$,
    where $\bar q$ is the motion without the change. The mean motion therefore reveals
    such a parameter only while the body is loaded or moving, and how much it reveals
    depends on that motion.
  - The body's thermal motion carries information through the second term. In the
    Langevin body the positions spread with covariance $k_BT\,K^{-1}$ and the
    velocities with $k_BT\,H^{-1}$, so a body at rest learns stiffness from how far it
    jiggles and mass from how fast. Damping changes neither spread, only how quickly the
    jiggling forgets its past.
  - A discrete state (contact or not, contact location) changes $J$. The measure is then
    how well the two Gaussian models can be told apart (their relative entropy), in
    place of Fisher information.
- Open: under static energy noise the noise covariance $\sigma^2E^{-1}$ depends on $K$
  and $H$, so a change in a parameter of the dynamics also changes the noise. In the
  Langevin body this dependence is physical. Decide whether it is physical for static
  noise too.
- Done (2026-11-21, [research note](notes/2026-11-21-terrain.qmd)): terrain height
  enters as the force $k_cz+b_c\dot z$. Inside the body nothing changes (each part holds
  the same spectral share as for force); at the contact the two questions part ways.
  Stiffer ground helps for height and not for force; damping always hurts for force and
  hurts for height only up to $b_c=k_c/\omega$.
- Folded into @sec-terrain.
- Next step: implement $F$ for a general body (see T12) and check that it reproduces the
  force and height results. Then treat ground stiffness on benchmark B1, where every
  quantity has a closed form, both from the mean motion under load and from thermal
  motion alone.

**T12. Benchmarks and generality.** *Active.*

- Question: which results hold for any body, and which are features of the SEA leg?
- Audit (2026-12-10). Most theorems in Parts I to III are proved for a general body, and
  the chain, tree and two-foot results are checked on random bodies. Most numbers and
  figures, though, come from the rigid and series elastic legs of the Go2 study, and so
  do the default constants in the analysis library: the noise scale is built from the
  leg's encoder resolution, contact stiffness and gear radius, and the time window
  (85 ms), the band of the input (100 Hz) and the sampling rate (4 kHz) are the leg's.
  Results stated or checked only on the legs: @prp-sea, @prp-sea-parts,
  @prp-deflection, the invariance and free-motion figures, the 8.4716-bit gap in the
  stiff-limit figure, the Langevin rotor shares and the terrain sweeps.
- Plan:
  1. A general body in `mibook`: $H$, $D$, $K$, a contact map $J$, the environmental
     quantities as functions of $\theta$, and named parts. Every quantity is written in
     dimensionless groups (mass and stiffness ratios, damping ratios, the band and window
     in units of a natural frequency of the body, and a signal-to-noise ratio), so no
     constant of the leg enters.
  2. A suite of benchmark systems. Each is small, standard and shows one effect clearly,
     in the way the cart-pole is used to teach nonlinear control.
  3. Every check in `tests/` runs on the whole suite and on random bodies.
- Proposed suite, to be settled together:
  - B1. One mass on a ground spring and damper. Everything has a closed form: the
    contact ceiling, force against height, and ground stiffness from thermal motion.
  - B2. Two masses joined by a spring and damper, one of them on the ground: the
    smallest body with an inside. The SEA, a tuned-mass damper and a padded foot are
    points on one map of mass ratio, stiffness ratio and damping ratios. Shows the
    stiff limit, the double-counting artifact and the share held by each mass.
  - B3. A uniform chain of $N$ masses and its limit, the elastic rod. Shows how
    information fades with distance from the contact and independence from the mesh.
    Already in `chain.py`.
  - B4. A hanging double pendulum whose pivot is moved by the environment, or a
    cart-pole near its stable hanging position. Geometry enters through link lengths
    and angles, and gravity acts as a stiffness. The natural first step to nonlinear
    bodies (T7).
  - B5. A trunk on two legs, both feet down (the tree in `contacts.py`). Shows two
    contacts, the total load and its split.
  - B6. A bistable element, such as a buckled beam or a Duffing oscillator with two
    wells. Mechanical memory (T7).
  - B7. A free body that lands on the ground, such as a linearized spring-loaded
    inverted pendulum. Floating bases (T6).
  The SEA leg stays in the book as a worked application, no longer the main example.
- Next step: build the general body and B1 and B2 in dimensionless form, rerun the
  Part I and Part III checks on them and on random bodies, and list every result that
  changes.

**T10. Literature.** *Queued.*

- Confirm the *secondary* citations (see T1), then survey morphological computation,
  physical reservoir computing and the thermodynamics of computation.

## Findings log

Newest first. Each entry gives the finding, the test that pins it, and where it is
written up.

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
- **2026-12-03.** All prose is also written in plain textbook language, so that a student
  new to the subject can follow it.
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

- **2026-12-10.** The book's results lean too much on the SEA leg. From now on results
  are stated for a general body and any environmental quantity, and checked on a suite
  of small standard benchmark systems and on random bodies (new thread T12, new
  "Generality" rule). T11 is recast around one method for any environmental quantity:
  the Fisher information of the body's Gaussian motion, which contains the current
  force and height results as a special case.

- **2026-11-21.** Thread T2 and the first T11 result are folded into a new Part III,
  "Information inside the body" (@sec-inside), rather than into the Langevin chapter:
  the material is about where information sits, not about whether energy is the right
  metric. Promoted notes become short dated records so theorem labels stay unique.

- **2026-12-11.** A concept figure for proposals, the website and talks lives in
  `_figures/concept-figure/`, on the branch `claude/brave-clarke-rng04i` for now. It shows
  the Spirob, simulated with the lab's MuJoCo model and rendered in Blender, grasping a bar,
  with the world, body and controller in a row and three questions along the bottom. The
  glow along the body is a placeholder. Once the general body of thread T12 exists, the
  glow should show each link's computed share of the information.

## Paper candidates

- **The energy metric is unique, and free motion cannot create information under it.**
  @thm-unique and @prp-work, with the comparison of alternatives. Possible venues: a
  robotics venue (RSS, ICRA, IEEE Transactions on Robotics) or a physics or
  information-theory venue.
- **The contact sets the ceiling; internal dissipation decides where information sits.**
  @prp-contact and @sec-inside (reciprocity, path laws, two contacts, terrain), ideally
  after threads T3 and T5.
