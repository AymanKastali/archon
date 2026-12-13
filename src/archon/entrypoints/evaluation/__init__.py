"""The evaluation commands: draft and review a golden set, then score the pipeline against it."""

import os

# DeepEval reads this when it is imported, so it is set before any submodule can import it.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
