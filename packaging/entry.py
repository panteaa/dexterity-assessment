"""What the built app runs when it is opened (see dexterity_assessment.spec).

The analysis starts worker processes, which run this same program again: everything
before multiprocessing.freeze_support() also runs in each of them, and nothing after it.
"""

import multiprocessing
import os
import sys


def prepare() -> None:
    # A Windows program without a console has no standard output. The launcher writes
    # its own messages to app.log; without this, a worker's writes would fail.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    from ue_assess.config import DATA_ROOT

    # The hand models load matplotlib, which takes about 12 s to list the computer's
    # fonts. PyInstaller gives every process a fresh temporary folder for that list, so
    # keep it in the data folder: it is then built once, not in every worker of every
    # analysis.
    cache = DATA_ROOT / "cache" / "matplotlib"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)
    except OSError:
        pass
    # matplotlib never draws on screen here.
    os.environ["MPLBACKEND"] = "Agg"


if __name__ == "__main__":
    prepare()
    multiprocessing.freeze_support()
    from ue_assess.launcher import main

    sys.exit(main())
