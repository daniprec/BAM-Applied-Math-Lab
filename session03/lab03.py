"""Session 3 laboratory: numerical tools for one-dimensional models.

YOUR FILE. Fill in the functions marked TODO, one step at a time.

The plan for today
------------------
  PART A  Build the budworm model in code and test it, so you see what it does.
  PART B  Use the solver that already exists (solve_ivp) and play with the model.
  PART C  Now that you trust the solver, build your own, and measure how good it is.

How this lab works
------------------
1. Read the step: the goal and the core idea.
2. Write your prediction in the PREDICT comment (a number, a sketch, a word).
3. Replace the `raise NotImplementedError` line with your code.
4. Check it:            uv run python checks.py 2
   Check every step:    uv run python checks.py
5. The dashboard works with your code. A tab unlocks when its steps pass:
                        uv run streamlit run app.py

You do not write any plotting code. `viz.py` and `app.py` are provided. If your
functions are correct, the pictures are correct. Use an AI assistant to restyle
the dashboard if you like.

Function signatures, argument names and return shapes are fixed: the checks and
the dashboard rely on them. Do not rename them.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# #############################################################################
# PART A. THE MODEL
# #############################################################################

# =============================================================================
# STEP 1. The budworm model in code
# =============================================================================
#
# GOAL     Implement the model of session 2 as a right-hand side function.
#
# CORE IDEA
#   Dimensionless budworm model (Strogatz, Section 3.7):
#
#       dx/dt = r x (1 - x/k)  -  x^2 / (1 + x^2)
#               logistic growth   predation by birds (saturating)
#
#   Write it with NumPy operations only (no `if`, no `math` module), so it works
#   for one number AND for a whole array of x values at once.
#
#   The first argument is the time t. The model does not depend on t, but every
#   function you hand to a solver is called as f(t, x, ...) with t first.
#
# PREDICT: r = 0.5, k = 10. What is dx/dt at x = 2? (Use your session 2 notes.)


def spruce_budworm(t: float, x, r: float = 0.5, k: float = 10.0):
    """Right-hand side of the dimensionless budworm model.

    Parameters
    ----------
    t : float
        Time. Not used, but solvers pass it first.
    x : float or np.ndarray
        Budworm population (dimensionless).
    r : float
        Intrinsic growth rate.
    k : float
        Carrying capacity of the forest.

    Returns
    -------
    float or np.ndarray
        dx/dt, same shape as x.
    """
    # TODO: return the derivative
    raise NotImplementedError("Step 1: write spruce_budworm")


# =============================================================================
# STEP 2. Find the equilibria numerically
# =============================================================================
#
# GOAL     Locate the equilibria and decide their stability from the sign of f.
#          After this step the dashboard draws the rate plot of YOUR function:
#          look at it and say what will happen to a population starting at 1, at 3
#          and at 8, before any solver runs.
#
# CORE IDEA
#   An equilibrium is where f(x) = 0. On a fine grid, f changes sign between two
#   neighbouring points:
#
#       f[i] > 0 and f[i+1] < 0   curve goes DOWN through zero   -> STABLE
#       f[i] < 0 and f[i+1] > 0   curve goes UP through zero     -> UNSTABLE
#
#   Refine each crossing by linear interpolation between the two grid points:
#
#       x* = x[i] - f[i] * (x[i+1] - x[i]) / (f[i+1] - f[i])
#
#   Useful NumPy: np.sign, np.diff, np.where.
#   Start the grid slightly above 0 (x = 0 is always an equilibrium; we only look
#   for the positive ones), and stop at k (f < 0 for x > k, so nothing hides there).
#
# PREDICT: r = 0.5, k = 10. How many positive equilibria? Which are stable?


def find_equilibria(r: float, k: float, n_grid: int = 2000):
    """Positive equilibria of the budworm model, split by stability.

    Parameters
    ----------
    r, k : float
        Model parameters.
    n_grid : int
        Number of grid points on (0, k].

    Returns
    -------
    stable : np.ndarray
        Sorted positive stable equilibria (possibly empty).
    unstable : np.ndarray
        Sorted positive unstable equilibria (possibly empty).
    """
    x = np.linspace(1e-3, k, n_grid)
    f = spruce_budworm(0.0, x, r, k)
    # TODO: 1) find the indices i where f changes sign between x[i] and x[i+1]
    #       2) classify each as stable (f goes down) or unstable (f goes up)
    #       3) refine each crossing by linear interpolation
    raise NotImplementedError("Step 2: write find_equilibria")


# #############################################################################
# PART B. USE THE SOLVER THAT ALREADY EXISTS
# #############################################################################

# =============================================================================
# STEP 3. Evolve the population in time with solve_ivp
# =============================================================================
#
# GOAL     Hand your model to solve_ivp and get the population over time.
#          This is the function the "Evolve" button of the dashboard calls.
#
# CORE IDEA
#   An initial value problem is   dx/dt = f(t, x),   x(t0) = x0.
#   solve_ivp needs four things:
#       1. the function f, written as  f(t, x, *args)  (t ALWAYS comes first)
#       2. the time interval           t_span = (t0, t_end)
#       3. the initial state           y0 = [value]    (a list, even for one variable)
#       4. optional: where you want the answer, t_eval, and the extra
#          parameters, args=(p1, p2) (a TUPLE: one parameter needs a trailing comma)
#
#   It returns an object `sol` with
#       sol.t        times, shape (n,)
#       sol.y        states, shape (n_variables, n)   <- note: variables on rows
#       sol.success  True if it worked
#
# WORKED EXAMPLE (logistic growth, NOT the model you code here)
#
#       def logistic_rhs(t, y, r, K):
#           return r * y * (1 - y / K)
#
#       sol = solve_ivp(logistic_rhs, (0, 20), [0.1], args=(0.8, 5.0),
#                       t_eval=np.linspace(0, 20, 100))
#       sol.y[0]            # the population over time (row 0 = first variable)
#
# YOUR TASK: the state of the simulation is the pair of arrays (t, x). To continue
#   it, start from the LAST values t[-1], x[-1], integrate for `duration` more time
#   units, and append the new points. Do not repeat the starting point (it is
#   already in the arrays). Your spruce_budworm is the right-hand side, and
#   args=(r, k) passes the parameters.
#
# PREDICT: r = 0.5, k = 10, x0 = 1 and x0 = 8. Where does each end up? Does it
#          agree with the rate plot you looked at after Step 2?


def evolve(
    t: np.ndarray,
    x: np.ndarray,
    r: float,
    k: float,
    duration: float = 20.0,
    n_points: int = 200,
):
    """Continue a budworm simulation for `duration` more time units.

    Parameters
    ----------
    t, x : np.ndarray
        Time and population so far (1D arrays of equal length, at least one point).
    r, k : float
        Model parameters.
    duration : float
        Extra time to simulate.
    n_points : int
        Number of NEW points to append.

    Returns
    -------
    t_new, x_new : np.ndarray
        The arrays t and x with the n_points new values appended at the end.
        Populations are never negative.
    """
    # TODO: 1) times for the new points: np.linspace(t[-1], t[-1] + duration, n_points + 1)[1:]
    #       2) solve_ivp from t[-1] to t[-1] + duration, starting from [x[-1]],
    #          with t_eval=<those times> and args=(r, k)
    #       3) np.concatenate the old and the new values; keep x >= 0 with np.clip
    raise NotImplementedError("Step 3: write evolve")


# #############################################################################
# PLAY (no code). Open the dashboard, tab "Solve and play".
# #############################################################################
#
# Your model and your solver work. Use them to explore, and write down answers:
#   * x0 = 1 and x0 = 8 at r = 0.5, k = 10. Where does each one end?
#   * x0 = 2.1 and x0 = 1.9. Same start, almost, very different ending. Why?
#   * Evolve at r = 0.5. Raise r to 0.6 and evolve. Lower r back to 0.5 and evolve.
#     Where does the population stay? Is that what the rate plot predicts?
#   * Make k large. How many equilibria are left? What does that mean for a forest?
#
# You have just trusted solve_ivp with a model you cannot solve by hand. Why
# should you? That is Part C.

# #############################################################################
# PART C. BUILD YOUR OWN SOLVER, AND MEASURE HOW GOOD IT IS
# #############################################################################

# =============================================================================
# STEP 4. The simplest solver: Euler's method
# =============================================================================
#
# GOAL     See what a solver does inside, so you can judge when to trust one.
#
# CORE IDEA
#   Follow the tangent for a short time h, then look again:
#
#       y_{n+1} = y_n + h * f(t_n, y_n)
#
#   Same conventions as solve_ivp: fun(t, y, *args), and the output y has the
#   variables on the rows, shape (n_variables, n_times).
#
# The fourth-order Runge-Kutta method `rk4` is PROVIDED below. Read it: it calls
# f four times per step and mixes the results. You will compare the two.
#
# PREDICT: r = 0.5, k = 10, x0 = 1, step h = 0.5. By hand, what is the population
#          after one step? (You computed f(1) in Step 1.)


def euler(fun, y0, t_end, h, args=()):
    """Forward Euler with a fixed step h from t = 0 to t = t_end.

    Parameters
    ----------
    fun : callable
        Right-hand side with signature fun(t, y, *args).
    y0 : float or list
        Initial state.
    t_end : float
        Final time. Assume t_end / h is a whole number.
    h : float
        Step size.
    args : tuple
        Extra parameters for fun.

    Returns
    -------
    t : np.ndarray, shape (n_steps + 1,)
    y : np.ndarray, shape (n_variables, n_steps + 1)
    """
    n_steps = int(round(t_end / h))
    t = np.linspace(0, t_end, n_steps + 1)
    y = np.zeros((np.size(y0), n_steps + 1))
    y[:, 0] = y0
    # TODO: loop over the steps and fill y[:, n + 1] from y[:, n]
    #       Update rule: y[:, n + 1] = y[:, n] + h * np.asarray(fun(t[n], y[:, n], *args))
    raise NotImplementedError("Step 4: write euler")


def rk4(fun, y0, t_end, h, args=()):
    """PROVIDED. Classical fourth-order Runge-Kutta, fixed step. Same interface as euler."""
    n_steps = int(round(t_end / h))
    t = np.linspace(0, t_end, n_steps + 1)
    y = np.zeros((np.size(y0), n_steps + 1))
    y[:, 0] = y0
    for n in range(n_steps):
        k1 = np.asarray(fun(t[n], y[:, n], *args))
        k2 = np.asarray(fun(t[n] + h / 2, y[:, n] + h / 2 * k1, *args))
        k3 = np.asarray(fun(t[n] + h / 2, y[:, n] + h / 2 * k2, *args))
        k4 = np.asarray(fun(t[n] + h, y[:, n] + h * k3, *args))
        y[:, n + 1] = y[:, n] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# =============================================================================
# STEP 5. Measure the order of a method
# =============================================================================
#
# GOAL     Turn "Euler is first order, RK4 is fourth order" into a number you
#          measure on the budworm, using solve_ivp as the ruler.
#
# CORE IDEA
#   A method of order p has global error  e(h) ~ C h^p.
#   Halve the step:  e(h/2) ~ C (h/2)^p,  so  e(h) / e(h/2) = 2^p.
#   Take log base 2 of the ratio and you read off p.
#
#   The budworm has no formula for its solution, so there is no exact answer to
#   compare with. `convergence_study` below (provided) uses solve_ivp with a very
#   tight tolerance as the reference. This is why Part B came first: you needed
#   a solver you can trust.
#
# PREDICT: when you halve h, by what factor does the error of Euler fall?
#          And the error of RK4?  (Write both numbers here.)


def observed_order(err_coarse: float, err_fine: float) -> float:
    """Order p estimated from the errors at step h (coarse) and h/2 (fine).

    Returns
    -------
    float
        log2(err_coarse / err_fine).
    """
    # TODO: one line
    raise NotImplementedError("Step 5: write observed_order")


def convergence_study(
    method, r=0.5, k=10.0, x0=2.1, t_end=20.0, steps=(1.0, 0.5, 0.25, 0.125)
):
    """PROVIDED. Error at t_end of `method` on the budworm, for each step size.

    The reference is solve_ivp with a tight tolerance (DOP853, rtol 1e-12).

    Returns (steps, errors, orders) where orders[i] is observed_order(errors[i], errors[i+1]).
    Uses your spruce_budworm and observed_order.
    """
    ref = solve_ivp(
        spruce_budworm,
        (0, t_end),
        [x0],
        args=(r, k),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    ).y[0, -1]
    errors = []
    for h in steps:
        _, y = method(spruce_budworm, x0, t_end, h, args=(r, k))
        errors.append(abs(y[0, -1] - ref))
    orders = [observed_order(errors[i], errors[i + 1]) for i in range(len(errors) - 1)]
    return np.array(steps), np.array(errors), np.array(orders)


# #############################################################################
# STRETCH
# #############################################################################

# =============================================================================
# STEP 6 (STRETCH, ungraded). Hysteresis: sweep a parameter slowly
# =============================================================================
#
# GOAL     Raise k slowly, then lower it, and see that the population does not
#          come back along the same path. Session 4 explains why.
#
# CORE IDEA
#   Quasi-static sweep: for each k in the list, let the system settle for a
#   while STARTING FROM THE PREVIOUS STATE, then record the final population.
#   Carrying the state over from one k to the next is the whole point.
#
# PREDICT: r = 0.56, k from 5 to 15 and back. At about which k does the population
#          jump up? At which k does it jump back down? Same k, or different?


def sweep_k(r: float, k_values, x0: float, settle: float = 200.0):
    """Population reached for each k, carrying the state from one k to the next.

    Parameters
    ----------
    r : float
        Growth rate.
    k_values : array-like
        Values of k, in the order they are visited.
    x0 : float
        Initial population, used for the first k.
    settle : float
        Time given to the system at each k.

    Returns
    -------
    np.ndarray
        Final population for each k, same length as k_values.
    """
    # TODO: loop over k_values; for each, solve_ivp from the previous state for `settle`
    #       time units and keep the last value (np.clip at 0 is optional here).
    raise NotImplementedError("Step 6: write sweep_k")
