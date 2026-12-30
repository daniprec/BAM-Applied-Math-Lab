# Set up your computer for Mathematical Modeling

You do this once. We do it together in the first 20 minutes of Session 3, and you can also do it before class. It takes about 20 minutes, mostly downloading.

**You need**

- Windows 10 or 11 (Intel or AMD), or macOS 12 or later (Apple Silicon or Intel).
- 3 GB of free disk space and an internet connection.
- No administrator rights. You do not need Python installed. If you have it, leave it alone.

**What gets installed**

| What | Why | Size |
|---|---|---|
| `uv` | A small tool that installs Python and the packages for you | 20 MB |
| Python 3.12 | The version the whole course is tested on. `uv` keeps its own copy, private to the course | 40 MB |
| The packages | NumPy, SciPy, Matplotlib, NetworkX, pandas, Streamlit | about 400 MB |
| The lab folder | The code templates for every lab | under 1 MB |

Nothing else on your computer changes. To remove everything later, delete the course folder and uninstall `uv`.

> **If you use Anaconda or Miniconda:** your terminal may show `(base)` at the start of the line. Type `conda deactivate` before the steps below (twice if it still shows brackets). You do not have to uninstall anything.

## Open a terminal

- **Windows:** press the Start key, type `PowerShell`, press Enter. Use PowerShell, not Command Prompt.
- **macOS:** press Cmd+Space, type `Terminal`, press Enter.

Copy each block below into the terminal and press Enter. Wait for it to finish before the next one.

## Install uv

**Windows**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Now **close the terminal and open a new one**. Then check:

```
uv --version
```

It prints a version number, for example `uv 0.11.0`. If you see "not recognized" or "command not found", see the table at the end.

Alternatives if the line above fails. Windows: `winget install --id=astral-sh.uv -e`. macOS with Homebrew: `brew install uv`.

## Download the course folder

**Windows**

```powershell
mkdir C:\bam
cd C:\bam
curl.exe -L -o course.zip https://github.com/daniprec/BAM-Applied-Math-Lab/archive/refs/heads/main.zip
tar -xf course.zip
cd BAM-Applied-Math-Lab-main
```

**macOS**

```bash
mkdir -p ~/bam
cd ~/bam
curl -L -o course.zip https://github.com/daniprec/BAM-Applied-Math-Lab/archive/refs/heads/main.zip
unzip -q course.zip
cd BAM-Applied-Math-Lab-main
```

The folder is `C:\bam\BAM-Applied-Math-Lab-main` on Windows and `~/bam/BAM-Applied-Math-Lab-main` on macOS. We use a short path outside OneDrive and iCloud on purpose, because those services slow down and sometimes break Python environments. **Do not move or rename this folder** after the next step.

## Create the environment

The same two commands on both systems, from inside the course folder:

```
uv venv --python 3.12
uv pip install --python .venv -r requirements.txt
```

The first command creates a private environment named `.venv` inside the folder. The second installs the packages. It takes 3 to 10 minutes. If it stops or the connection drops, run the same command again: downloaded files are kept.

## Check that it works

```
uv run python check_setup.py
```

You should see a list of `PASS` lines and then:

```
SETUP OK. You are ready for the course.
```

The script also saves `setup_check.png` in the folder. Open it: you should see a curve rising from 0.1 to 5. A `WARN` line is usually harmless. A `FAIL` line says what to do. If you get stuck, copy the block between "Copy from here" and "until here" and send it to us.

## Every time you work

1. Open a terminal.
2. Go to the course folder: `cd C:\bam\BAM-Applied-Math-Lab-main` on Windows, `cd ~/bam/BAM-Applied-Math-Lab-main` on macOS.
3. Start every command with `uv run`. You never need to go into another folder:

```
uv run streamlit run app.py     the dashboard: it runs your code and shows what it does
uv run pytest                   the tests: they check the corner cases
```

You write your code in the `labs/` folder, for example `labs/lab03.py`. Save the file and the dashboard updates by itself.

You never need to "activate" anything. `uv run` uses the course environment for you.

## Get the next laboratories

When we publish a new lab, we tell you in class. Run:

```
uv run python update.py
```

It downloads the new files and adds the new lab to `labs/`. **It never overwrites a lab file you already have**, so your code is safe. If you changed a provided file (for example to restyle the dashboard), it saves your version in `.update_backup/` before replacing it. You never need to install again, unless the script tells you so.

## Editor

Use any editor you like. If you have none, install [Visual Studio Code](https://code.visualstudio.com), then:

1. Install the extensions **Python** and **Jupyter** (both by Microsoft).
2. Choose **File, Open Folder**, and open the course folder.
3. Press Ctrl+Shift+P (Cmd+Shift+P on macOS), type `Select Interpreter`, and pick the one inside `.venv`.

Run commands in the VS Code terminal (**Terminal, New Terminal**). It opens in the course folder.

## When something goes wrong

| What you see | What to do |
|---|---|
| `uv` is not recognized, or `command not found: uv` | Close the terminal and open a new one. On Windows, if it still fails, restart the computer. |
| The install is very slow or stops | Run the same command again. On a crowded network, use your phone as a hotspot. |
| The terminal line starts with `(base)` or `(something)` | Type `conda deactivate`, then repeat the command. |
| `cannot find path`, `No such file or directory`, or `No virtual environment found` | You are not in the course folder. Use the `cd` command from "Every time you work". |
| `FAIL: Python 3.14 is not supported`, or any Python version message | You ran `python` directly. Start the command with `uv run`. Do not install another Python. |
| Windows: the `uv` install line is blocked or shows a red error | Use the `winget` alternative above. If your antivirus blocks it, tell us. |
| macOS older than 12, Windows on ARM (Snapdragon), or a 32-bit system | Tell us now. These need a different setup. |
| Anything else | Run `uv run python check_setup.py` and send us the block it prints. |

## What the commands did

- `uv venv --python 3.12` downloaded Python 3.12 if needed and created the `.venv` folder.
- `uv pip install ... -r requirements.txt` installed the exact package versions the course is tested with, listed in `requirements.txt`. It includes `pytest`, the tool that runs the tests.
- `uv run` runs a command with that environment.
