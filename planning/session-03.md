# Session 3: Laboratory: numerical tools for one-dimensional models

Instructor plan. Not rendered on the website (the Quarto `render` list does not include `planning/`).

- **Syllabus:** Madrid session 3; Segovia first half of block 3–4 (followed by the budworm hysteresis lecture, session 4).
- **Type:** computer laboratory, 80 minutes (application session).
- **Student pages (in this order):**
  1. `modules/low-dimensional-dynamics/solve-ivp.qmd`
  2. `modules/low-dimensional-dynamics/budworm-implementation.qmd` (core)
  3. `modules/low-dimensional-dynamics/budworm-integration.qmd` (core)
  4. `modules/low-dimensional-dynamics/budworm-streamlit.qmd` (core)
  5. `modules/low-dimensional-dynamics/michaelis-menten.qmd` (optional)
  6. `modules/low-dimensional-dynamics/practice-budworm-app.qmd` (ungraded practice, at home)
  7. `modules/low-dimensional-dynamics/reproducibility.qmd` (read at home)

## Goals

By the end of the session students can:

1. Integrate a scalar ODE with `solve_ivp`, plot it, and explain what `rtol` and `atol` control.
2. Verify a solver against an exact solution and measure the order of Euler's method (1) and RK4 (4).
3. Implement the budworm model, find its equilibria on a grid, and confirm the exact roots and decay rates from session 2.
4. Run a Streamlit app with sliders for $r$ and $k$ and an "Evolve" button that keeps state in `st.session_state`.

## Timing (80 min)

| Time | Block | Page | Notes |
|---|---|---|---|
| 0–8 | Setup check | Solving IVPs, "Before you start" | Everyone runs the one-line import test. Pair students whose environment fails with a neighbour; fix after class. Lab workflow headings: prediction, implementation, verification, experiment, interpretation, limitations. |
| 8–22 | Solvers | Solving IVPs | Five-minute board summary: Euler, order, RK4, adaptive steps with $\texttt{atol} + \texttt{rtol}\,|y|$. Students run the decay example and the convergence table; ask for the predicted ratios (2 and 16) *before* they run it. |
| 22–40 | Core task 1 | Budworm: the Model in Code | Prediction exercise (three equilibria for $r = 0.5$, $k = 10$). Write `spruce_budworm` and `plot_spruce_budworm_rate`. Checkpoint: grid crossings 0.691, 2.002, 7.317 vs exact 0.683, 2, 7.317. |
| 40–55 | Core task 2 | Budworm: Integration and Time Series | `evolve_spruce_budworm` and `plot_spruce_budworm`. Checkpoint: $x(50) \approx 0.683$ from $x_0 = 1$; measured decay rate $-0.203$. Two experiment questions: bistability ($x_0 = 1$ vs $8$) and slow escape from $x_0 = 2.01$ (about 27 time units). |
| 55–72 | Core task 3 | Budworm: a Streamlit App | Prediction (raise $r$ to 0.6, then return to 0.5). Run the app. Checkpoint: the population does not return to the refuge. Tell them this is the hysteresis of session 4. |
| 72–80 | Wrap-up | — | Collect the exit question. Extensions for those who finished: Michaelis–Menten verification with the implicit solution, Heun's method. Practice app and Reproducible Code for home. |

**If running short:** give the solution code for `plot_spruce_budworm_rate` at minute 35 so that everybody reaches the integration step; the app can be finished at home.
**If running long:** move fast students to the Michaelis–Menten page and the Euler stability experiment ($h = 5$).

## Board plan

- Left: Euler step $y_{n+1} = y_n + h f(t_n, y_n)$; local error $O(h^2)$, global error $O(h)$; RK4 global error $O(h^4)$.
- Centre: the `solve_ivp` call with its arguments labelled (`fun(t, y, *args)`, `t_span`, `y0`, `t_eval`, `args=(r, k)`, `rtol`, `atol`).
- Right: checkpoint values for the budworm with $r = 0.5$, $k = 10$: equilibria, slopes, $x(50)$, escape time.

## Exit question

"You halve the step of Euler's method and the error at $t = 10$ drops by a factor of 16 instead of 2. What is the most likely explanation?" (Expected: the code is not Euler, e.g. it calls an RK4 routine, or the comparison uses the wrong reference solution; a correct Euler code cannot gain four orders.)

## Before class

- [ ] Announce again (session 2) that the environment must work before the lab; link the README.
- [ ] Check that `solve-ivp.qmd` and the budworm pages render (they execute code at build time).
- [ ] Test `streamlit run` with the reference app in `streamlit/` on a classroom machine.
- [ ] Slides: build `slides/manim/decks/session03/` with `python build.py session03`; PDF at `slides/manim/pdf/session03.pdf`.

## References

| Reference | Role | Access |
|---|---|---|
| Strogatz (2024), *Nonlinear Dynamics and Chaos*, 3rd ed., Section 2.8 | Compulsory: Euler, improved Euler, RK4 | IE Library, digital, doi:10.1201/9780429398490 |
| Virtanen et al. (2020), SciPy 1.0, *Nature Methods* 17, 261–272, doi:10.1038/s41592-019-0686-2 | `solve_ivp` | Open access |
| Dormand & Prince (1980), *J. Comput. Appl. Math.* 6, 19–26, doi:10.1016/0771-050X(80)90013-3 | The RK45 pair | ScienceDirect |
| Hairer, Nørsett & Wanner (1993), *Solving ODEs I*, 2nd ed., Chapter II, doi:10.1007/978-3-540-78862-1 | Convergence theorem, step size control | IE Library / Springer |
| Harris et al. (2020), Array programming with NumPy, *Nature* 585, 357–362, doi:10.1038/s41586-020-2649-2 | NumPy | Open access |
| Hunter (2007), Matplotlib, *Comput. Sci. Eng.* 9, 90–95, doi:10.1109/MCSE.2007.55 | Matplotlib | IEEE |
| Sandve et al. (2013), Ten simple rules for reproducible computational research, *PLoS Comput. Biol.* 9, e1003285, doi:10.1371/journal.pcbi.1003285 | Reproducibility | Open access |
| Murray (2002), *Mathematical Biology I*, 3rd ed., Section 6.1, doi:10.1007/b98868 | Michaelis–Menten (optional page) | IE Library |
| Michaelis & Menten (1913), *Biochem. Z.* 49, 333–369 | Original rate law (optional page) | — |

New entries (Harris et al., Hairer et al.) are in `planning/bib/s02-s03.bib`.

## Open points

- The reference script `amlab/odes_1d/michaelis_menten.py` integrates $\dot s = +V_{\max}s/(K_m+s)$, which grows without bound. The optional page now also implements the physical depletion model $\dot s = -V_{\max}s/(K_m+s)$ and verifies it with the implicit solution. Consider changing the sign in the script (and its figure) for consistency.
- Streamlit slider for $k$ stops at 10, so students cannot reach the $k$ range where hysteresis in $k$ appears at $r = 0.5$; the app page uses $r$ for the hysteresis experiment instead. Extend the slider if desired.
- Students without a working environment: decide whether to allow Google Colab for the first two core tasks (Streamlit does not run there).
- Slides: `slides/manim/decks/session03/`. Speaker notes (key `S` in the HTML) hold the narration for every click.
