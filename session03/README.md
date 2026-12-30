# Session 3 laboratory: numerical tools for one-dimensional models

You will build the budworm model in code, solve it with a tool that already exists, play with it, and only then build your own solver and measure how good it is. You do not write plotting code. You write the mathematical core, and a dashboard that is already built shows what your code does.

**Before anything else:** your computer must be set up. Follow `SETUP.md` in the course folder (we do it together in the first 20 minutes). It ends with `uv run python check_setup.py` printing `SETUP OK`.

**How to run commands.** Open a terminal, go to this folder, and start every command with `uv run`:

```
cd C:\bam\BAM-Applied-Math-Lab-main\session03        (Windows)
cd ~/bam/BAM-Applied-Math-Lab-main/session03           (macOS)
```

## Files

| File | Who writes it | What it is |
|---|---|---|
| `lab03.py` | **You** | Function templates with docstrings and `TODO` markers. This is the only file you edit. |
| `checks.py` | Provided | Checks each step and tells you what failed. |
| `viz.py` | Provided | The plots. |
| `app.py` | Provided | The Streamlit dashboard. It calls your functions. |

## The plan

| Part | Step | You write | Core idea | Dashboard tab |
|---|---|---|---|---|
| A. The model | 1 | `spruce_budworm` | The model of session 2 as a function that works on arrays | A. The model |
| | 2 | `find_equilibria` | Zeros and stability from the sign of the rate | A. The model |
| B. Use the solver | 3 | `evolve` | Hand your model to `solve_ivp`: right-hand side, `t_span`, `y0`, `args`. Continue from where you stopped. | B. Solve and play |
| | | **Play** | No code. Explore the model. Does the rate plot predict what the solver shows? | B. Solve and play |
| C. Your own solver | 4 | `euler` | What a solver does inside: one tangent step at a time | C. Your own solvers |
| | 5 | `observed_order` | Measure the order of a method from errors at `h` and `h/2`, with `solve_ivp` as the ruler | C. Your own solvers |
| Stretch | 6 | `sweep_k` | Slow parameter sweep and hysteresis. Session 4 explains it. | Hysteresis |

`rk4` and `convergence_study` are given to you in full. Read `rk4`: it is Euler with four slope evaluations per step.

## The rhythm of each step

1. **Read** the goal and the core idea in the comment block of the step.
2. **Predict.** Write your guess in the `PREDICT` comment before you run anything.
3. **Write** the function. Replace the `raise NotImplementedError` line.
4. **Check** it: `uv run python checks.py 2`.
5. **Look** at it in the dashboard.

Run `uv run python checks.py` with no number to check everything. It stops at the first step that does not pass, so you always know what to do next. If a check fails, read its message: it says what was tested, what you got and what was expected.

## Run the dashboard

```
uv run streamlit run app.py
```

A tab works as soon as the steps it needs are written. The sidebar shows your progress. After you edit `lab03.py`, save it and press `R` in the browser.

Questions to answer with the dashboard:

- **A.** Raise `r` from 0.5 to 0.6. What happens to the equilibria? At what `r` does the refuge disappear?
- **B.** Start at `x0 = 1` and `x0 = 8` with `r = 0.5`, `k = 10`. Where does each end? Then evolve at `r = 0.5`, raise `r` to `0.6`, evolve, and lower `r` back to `0.5`. Where does the population stay?
- **C.** What is the largest `h` for which Euler still follows `solve_ivp`? What does Euler do at `h = 12`, and why? Does the measured order match your prediction?
- **Stretch.** At about which `k` does the population jump up? At which `k` does it jump down? Why are they different?

## Using an AI assistant

The syllabus lets you use AI to learn the contents and to help write code for the laboratories, as long as you acknowledge it. Two good uses today:

- Ask it to **explain** what `solve_ivp` returns, or why `args=(0.5)` fails, before you write your function.
- Ask it to **restyle the dashboard** (`viz.py`, `app.py`): colours, layout, extra plots. This is design work, and the maths does not change.

The checks are there so that you learn whether your own function is right, whoever helped you write it. A function you cannot explain will not help you in the next lab.

## Website pages for the same lab

The course website has the reference pages. The names differ in two places, so match them like this:

| This kit | Website page |
|---|---|
| `euler`, `rk4`, `observed_order` | Solving Initial Value Problems |
| `spruce_budworm`, `find_equilibria` | Budworm: the Model in Code |
| `evolve` (the website calls it `evolve_spruce_budworm`; its `t_eval` is `duration` here) | Budworm: Integration and Time Series |
| `app.py` | Budworm: a Streamlit App |

## Finished early

- Michaelis-Menten on the website: verify your solver against its exact implicit solution.
- Code Heun's method (improved Euler). Predict its order, then measure it with `observed_order`.
- Run Euler on the budworm with `h = 12` and explain what goes wrong, using the slope of `f` near the refuge.

## Before you leave

You halve the step of your Euler code and the error falls by a factor of 16, not 2. What is the most likely explanation?
