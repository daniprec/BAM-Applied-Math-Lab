# Session 1: Course overview. What is mathematical modeling?

Instructor plan. Not rendered on the website (the Quarto `render` list does not include `planning/`).

- **Syllabus:** Madrid session 1; Segovia first half of block 1–2 (followed by the budworm, session 2).
- **Type:** lecture, 80 minutes.
- **Student pages (in this order):**
  1. `modules/low-dimensional-dynamics/how-the-course-works.qmd`
  2. `modules/low-dimensional-dynamics/what-is-a-model.qmd`
  3. `modules/low-dimensional-dynamics/modeling-workflow.qmd`

## Goals

By the end of the session students can:

1. State how the course is organized, how it is assessed (30 / 40 / 30, exam minimum 3.5) and what they must have ready before session 3.
2. Name the three parts of a model (state variables, parameters, rules) and the three purposes (explain, predict, decide).
3. Explain, with an example, why a good fit is not evidence for a model and why a model with wrong numbers can still be useful.
4. List the stages of the modelling workflow.

## Timing (80 min)

| Time | Block | Page | Notes |
|---|---|---|---|
| 0–30 | Course overview | How the Course Works | Introductions. Course map table: point at a few headline models (forest, fireflies, bridge, flocks, markets, animal coats, blackout, traffic). Assessment table and the 3.5 rule. Attendance 80%. AI policy. Python environment must work before session 3. |
| 30–40 | What is a model | What Is a Mathematical Model?, first two sections | Variables, parameters, rules. Purposes: explain, predict, decide. Levins' trade-off in one sentence. |
| 40–55 | All models are wrong | Same page | Box quote. Show the overfitting figure: ask the room which curve is better *before* revealing the extrapolation. Then SIR and Lorenz as "wrong numbers, right message". |
| 55–62 | Recurring ideas | Same page, table | Thresholds and bifurcations as the thread; the next session's budworm is the first instance. |
| 62–68 | Workflow | The Modelling Workflow | Formulate, nondimensionalize, analyse, simulate, validate, criticize. Lab steps: mention only, they return in session 3. |
| 68–80 | Exercise and questions | What Is a Mathematical Model?, exercises | Pairs, 6 min: logistic assumptions (exercise 1). Collect answers on the board. Exercise 2 (purposes) if time remains, otherwise as homework. |

**If running short:** drop the recurring-ideas table to a single sentence and leave exercise 2 for home.
**If running long:** the workflow page can be read at home; session 2 opens by using it.

## Board plan

- Left: the three parts of a model, with the logistic equation as the running example: $\dot N = rN(1 - N/K)$, state $N$, parameters $r, K$.
- Centre: "explain / predict / decide" and Levins' triangle (generality, realism, precision).
- Right: the workflow loop, drawn as a cycle, not a line.

## Exit question

"Give one reason why a model that fits the data perfectly might still be a bad model." Collect orally or on a slip of paper.

## Before class

- [ ] Final syllabus PDFs uploaded to Blackboard for both sections.
- [ ] Python installation guide and `requirements.txt` announced, with a deadline before session 3 (see `todo.md` in the course folder).
- [ ] Check that the overfitting figure renders on the site (it is computed at build time).
- [ ] Projector: open the course map and the assessment table in the browser.

## References

| Reference | Role | Access |
|---|---|---|
| Strogatz (2024), *Nonlinear Dynamics and Chaos*, 3rd ed., Ch. 1 | Compulsory reading | IE Library, digital |
| Box (1976), Science and statistics, *JASA* 71, 791–799, doi:10.1080/01621459.1976.10480949 | "All models are wrong" (p. 792), parsimony | JSTOR |
| Box (1979), Robustness in the strategy of scientific model building, in *Robustness in Statistics*, pp. 201–236 | Section titled "All models are wrong but some are useful" (p. 202) | Library |
| Levins (1966), The strategy of model building in population biology, *American Scientist* 54, 421–431 | Generality, realism, precision | JSTOR |
| Epstein (2008), Why model?, *JASSS* 11(4), 12 | Sixteen reasons to model other than prediction | Open access: https://www.jasss.org/11/4/12.html |
| Dyson (2004), A meeting with Enrico Fermi, *Nature* 427, 297, doi:10.1038/427297a | Von Neumann's elephant | Nature |
| Kermack & McKendrick (1927), *Proc. R. Soc. A* 115, 700–721 | SIR as "wrong numbers, right message" | Open access |
| Lorenz (1963), Deterministic nonperiodic flow, *J. Atmos. Sci.* 20, 130–141 | Crude model, right lesson | AMS |
| Ludwig, Jones & Holling (1978), *J. Anim. Ecol.* 47, 315–332 | Parsimony; bridge to session 2 | `math_modeling_literature/` in the course folder |

All entries are in `tex/references.bib`.

## Open points

- The 2025-26 overview deck (`2026-Mathematical modeling/lectures/unit_1_course_overview.pptx`) included classroom rules (phones, punctuality). They are not in the syllabus or on the website; decide whether to keep them as a slide.
- Slides: `slides/manim/decks/session01/` (28 pages). Build with `python build.py session01` in `slides/manim/`; the PDF is published at `slides/manim/pdf/session01.pdf`, the animated HTML stays local. Speaker notes (key `S` in the HTML) hold the narration for every click.
