from pathlib import Path
from src.driver import run_simulation


if __name__ == "__main__":
    cwd = Path(__file__).resolve().parent
    input_file = cwd / "params.inp"
    run_simulation(input_file, cwd)