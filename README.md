# Mathematical Modelling: laboratory code

Code for the laboratories of Mathematical Modelling (Bachelor in Applied Mathematics, IE University).

1. **Set up your computer:** follow [SETUP.md](SETUP.md). About 30 minutes, once. We do it together at the start of Session 3.
2. **Open the dashboard:** `uv run streamlit run app.py`
3. **Write your code** in the `labs/` folder, one file per laboratory. The dashboard updates when you save.
4. **Check the corners** with the tests: `uv run pytest`

You never need to `cd` into a lab folder: every command runs from this folder.

## What is in this folder

| Path | What it is | You edit it? |
|---|---|---|
| `labs/` | One file per laboratory, with templates to complete (`lab03.py` for Session 3) | **Yes. Only this.** |
| `app.py`, `dashboard/` | The dashboard. It runs your code and shows what it does. One page per laboratory | No (restyle it with AI if you like) |
| `tests/` | The tests: the corner cases that the dashboard cannot show | No |
| `SETUP.md`, `requirements.txt`, `check_setup.py` | Installation and a check that your computer is ready | No |
| `update.py` | Gets the next laboratories (`uv run python update.py`). Never overwrites your code | No |

## The laboratories

| File | Lab |
|---|---|
| `labs/lab03.py` | Session 3: numerical tools for one-dimensional models. The spruce budworm, `solve_ivp`, and your own solver |

New laboratories appear after you run `uv run python update.py`.

## Links

- Course website (notes, readings, exercises): [daniprec.github.io/Mathematical-Modelling](https://daniprec.github.io/Mathematical-Modelling/)
- Course materials: [github.com/daniprec/Mathematical-Modelling](https://github.com/daniprec/Mathematical-Modelling)

## Using AI

You may use AI tools to learn the contents and to help write the code of the laboratories, as long as you acknowledge it. Two good uses: ask it to explain what a function returns before you write yours, and ask it to restyle the dashboard. The dashboard and the tests tell you whether your own code is right, whoever helped you write it.
