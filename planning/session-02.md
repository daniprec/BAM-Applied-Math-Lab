# Session 2: A first model: the spruce budworm

Instructor plan. Not rendered on the website (the Quarto `render` list does not include `planning/`).

- **Syllabus:** Madrid session 2; Segovia second half of block 1–2 (after the course overview).
- **Type:** lecture, 80 minutes (theory session).
- **Student pages (in this order):**
  1. `modules/low-dimensional-dynamics/budworm-model.qmd`
  2. `modules/low-dimensional-dynamics/fixed-points-stability.qmd`
  3. `modules/low-dimensional-dynamics/bistability.qmd`

## Goals

By the end of the session students can:

1. Explain each term of the budworm equation and the assumption behind it, in particular the type III predation term (saturation and switching).
2. Nondimensionalize the model and say what the two groups $r = RA/B$ and $k = K/A$ mean.
3. Find the equilibria graphically (line against a fixed curve) and classify them with the sign of $f'(x^*)$ or by alternation.
4. Define bistability and basins of attraction, and explain the threshold between refuge and outbreak.
5. Say why the one-variable model cannot produce repeated outbreaks (foreshadowing session 4).

## Timing (80 min)

| Time | Block | Page | Notes |
|---|---|---|---|
| 0–8 | The puzzle | The Spruce Budworm Model, intro | Decades of quiet, outbreak in a few years, collapse, period of about 35–40 years. Ask: is there an external 40-year cause? Separation of timescales: budworm months, foliage 7–10 years, trees 100–150 years (Ludwig et al. p. 316). |
| 8–22 | The model | Same page | Logistic growth (recall session 1). Predation: saturation and switching; Holling types I/II/III figure. Term-by-term reading of the equation. What is left out. |
| 22–35 | Removing units | Same page | Board derivation $N = Ax$, $t = (A/B)\tau$. Strogatz's heuristic: push the parameters into the logistic part. Interpret $r$, $k$, and the time unit $A/B \approx 0.65$ years. Remark on five quantities ($K = K'S$, $A = \alpha'S$): $r \propto S$, $k$ independent of $S$. |
| 35–52 | Fixed points and stability | Fixed Points and Stability | Line against hump; one, two or three intersections. Cubic and Descartes' rule (1 or 3 positive roots). Linear stability theorem, $f'(0) = r > 0$. Worked example $r = 0.5$, $k = 10$: roots $4 \pm \sqrt{11}$ and $2$; slopes and timescales. Alternation argument. |
| 52–65 | Bistability | Bistability | Basins are intervals; threshold $x_b = 2$; trajectories figure and the browser explorer (question 1 and 2 live). Two ways to trigger an outbreak: kick vs slow drift of $r$. Foreshadow saddle-node and hysteresis only (one sentence each). |
| 65–75 | Exercise | Fixed Points and Stability, exercise 3; Bistability, exercise 1 | Pairs, 6 min: count intersections for $r = 0.3$ and $0.65$ at $k = 10$ from the graph. Then threshold kick in larvae per acre. |
| 75–80 | Wrap-up | Bistability, "What the model cannot do" | Outbreak never ends with constant parameters; the forest must become a variable (session 4). Lab next session. Exit question. |

**If running short:** skip the Descartes proof (state the result) and the remark on five quantities; leave Exercise 4 of the model page (type II predation) for home.
**If running long:** the alternation proposition can be read at home; the explorer questions 3–4 become homework.

## Board plan

- Left: dimensional equation with each term labelled; units table ($N, K, A$: density; $R$: 1/time; $B$: density/time). Below it, the rescaling and the result with $r$, $k$.
- Centre: the graph of $r(1 - x/k)$ against $x/(1+x^2)$, with the three intersections $a$, $b$, $c$; underneath, the phase line with arrows.
- Right: linear stability $\dot\eta = f'(x^*)\eta$; the worked example table ($x^*$, $f'(x^*)$, type).

## Exit question

"With $r = 0.5$ and $k = 10$, the budworm sits at the refuge $x \approx 0.68$. Name two different ways an outbreak could start." (Expected: a kick above the threshold $x = 2$, e.g. immigration; or a slow increase of $r$ as the forest grows until the refuge disappears.)

## Before class

- [x] Check that the three pages render with the new citations (`planning/bib/s02-s03.bib` merged into `tex/references.bib`).
- [ ] Open the budworm explorer on the Bistability page and test it on the classroom projector.
- [x] Slides: build `slides/manim/decks/session02/` with `python build.py session02`; the PDF goes to `slides/manim/pdf/session02.pdf`.
- [ ] Remind students that session 3 is a lab: Python environment must already work (requirements in the README).

## References

| Reference | Role | Access |
|---|---|---|
| Strogatz (2024), *Nonlinear Dynamics and Chaos*, 3rd ed., Section 3.7 and Sections 2.2–2.4 | Compulsory reading; model, scaling, refuge/outbreak, threshold | IE Library, digital, doi:10.1201/9780429398490 |
| Ludwig, Jones & Holling (1978), *J. Anim. Ecol.* 47, 315–332, doi:10.2307/3939 | Original model: timescales (p. 316), predation form (p. 317), scaling eqns 6–9 (p. 318), regimes (p. 320), $K = K'S$, $A = \alpha'S$ (p. 323), parameter estimates (pp. 325–327) | `papers/` in the course folder |
| Murray (2002), *Mathematical Biology I*, 3rd ed., Section 1.2, doi:10.1007/b98868 | Second treatment of the model | IE Library |
| Holling (1959), *Canadian Entomologist* 91, 385–398, doi:10.4039/Ent91385-7 | Functional response types | Cambridge Core |
| May (1977), *Nature* 269, 471–477, doi:10.1038/269471a0 | Thresholds and multiple stable states | Nature |
| Royama (1984), *Ecological Monographs* 54, 429–462, doi:10.2307/1942595 | Field-data critique of the two-equilibrium explanation | JSTOR / Wiley |
| Scheffer et al. (2001), *Nature* 413, 591–596, doi:10.1038/35098000 | Regime shifts in ecosystems | `papers/` |
| Buckingham (1914), *Phys. Rev.* 4, 345–376, doi:10.1103/PhysRev.4.345 | $\Pi$ theorem (two units, two groups) | Open access |

New entries (Holling, May, Royama, and for session 3 Harris et al., Hairer et al.) are in `planning/bib/s02-s03.bib`; the others are already in `tex/references.bib`.

## Open points

- The syllabus says "a messy model with five parameters becomes a clean one with two". The standard budworm equation has four ($R, K, A, B$); the notes reconcile this through Ludwig et al.'s $K = K'S$, $A = \alpha'S$, which gives five quantities. Check that David is happy with this reading.
- Royama (1984) is cited as a dissenting view on the equilibrium explanation. Decide whether to mention it in class or leave it in the notes.
- Session 4 will compute the bifurcation curves and the cusp; in this session the values $r \approx 0.384$ and $0.560$ for $k = 10$ and the bound $k > 3\sqrt3$ are quoted without derivation.
- Slides: `slides/manim/decks/session02/`. Speaker notes (key `S` in the HTML) hold the narration for every click.
