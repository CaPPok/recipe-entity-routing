"""Execute the two model notebooks from the repo root using the active environment."""
import argparse
import asyncio
import os
import sys

import nbformat
from nbclient import NotebookClient

from src.data.io import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["04","05"])
    args = parser.parse_args()
    os.environ["PATH"] = str(ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")) + os.pathsep + os.environ["PATH"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in ("04_models_and_predictions", "05_results_and_errors"):
        if args.only and not name.startswith(args.only):
            continue
        path = ROOT / "notebooks/demos" / (name+".ipynb")
        book = nbformat.read(path, as_version=4)
        client = NotebookClient(book, kernel_name="python3", timeout=240,
                                resources={"metadata":{"path":str(ROOT)}})
        if sys.platform == "win32":
            # Use a selector loop for ZMQ so Tornado needs no helper thread at shutdown.
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(client.async_execute())
        else:
            client.execute()
        nbformat.validate(book)
        nbformat.write(book, path)
        print(path.name, "executed with", sys.executable, flush=True)


if __name__ == "__main__":
    main()
