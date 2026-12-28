"""Run one analysis, or all of them: python -m foundations [name ...]"""

import argparse
import json
from pathlib import Path

from . import churn, insurance, loan, news, visa

ANALYSES = {"insurance": insurance, "loan": loan, "visa": visa, "churn": churn, "news": news}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="foundations", description=__doc__)
    parser.add_argument("names", nargs="*", metavar="name", help=f"one or more of: {', '.join(ANALYSES)}. Leave out for all.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder with the CSV files")
    parser.add_argument("--reports", type=Path, default=Path("reports"), help="folder for the results")
    args = parser.parse_args(argv)
    unknown = set(args.names) - set(ANALYSES)
    if unknown:
        parser.error(f"no analysis called {', '.join(sorted(unknown))}")
    args.reports.mkdir(parents=True, exist_ok=True)
    for name in args.names or ANALYSES:
        try:
            result = ANALYSES[name].run(args.data)
        except (FileNotFoundError, ValueError) as error:
            parser.exit(1, f"{name}: {error}\nSee data/README.md for the files.\n")
        target = args.reports / f"{name}.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        print(f"{name}: {target}")


if __name__ == "__main__":
    main()
