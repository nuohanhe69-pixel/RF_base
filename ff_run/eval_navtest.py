"""Launch the original navtest pipeline with a strictly checked V1-B agent."""
import hashlib
from pathlib import Path
import sys


def model_identity():
    root = Path(__file__).resolve().parents[1]
    files = ("ff_run/agent.py", "ff_run/eval_navtest.py", "orig_run/eval_navtest_orig.py",
             "orig_run/navtest_pdm_worker.py")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    return {"id": "ff_v1b", "source_sha256": hashes}


def main(argv=None):
    # The multi-weight runner invokes a file path. Spawned PDM workers must skip ML imports.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from orig_run import eval_navtest_orig as base
    from ff_run.agent import build_ff_agent

    return base.main(argv, agent_factory=build_ff_agent, model_identity=model_identity())


if __name__ == "__main__":
    main()
