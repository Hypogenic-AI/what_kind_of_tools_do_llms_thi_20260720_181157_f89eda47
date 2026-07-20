"""
End-to-end pipeline driver. Every stage is resumable (LLM calls and embeddings are cached), so
re-running this after a failure only redoes the missing work.

    python src/run_all.py

Stage order and why:
  1. build_data        corpus (350 problems) + catalog (49,047 real tools)
  2. embed             GPU sentence-encoder index over the catalog, two views
  3. retrieve_context  8 nearest real tools per problem -> the GAP_FORCED condition's context
  4. elicit            E1: 7 models x 350 problems x 2 conditions
  5. match             E2: rectangular thresholded matching + threshold calibration
  6. audit             E3: adversarial existence audit (the falsification test)
  7. rate              E6: blind two-judge utility rating
  8. converge          E4/E5: convergence vs permutation null + demand map
  9. analyze           statistics, multiple-comparison correction, figures
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# `rate` and `taxonomy` are in the optional tail: they are implemented but were not run in the
# reported study because the judge API throttled (see REPORT.md section 6). They are safe to run and
# analyze.py picks their outputs up automatically if results/ratings.json / taxonomy.json exist.
STAGES = ["build_data", "embed", "retrieve_context", "elicit", "match",
          "audit", "converge", "rate", "taxonomy", "analyze"]

ENV = dict(os.environ)
ENV.setdefault("HF_HOME", os.path.join(ROOT, ".cache/hf"))
ENV.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ENV.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")


def main():
    only = sys.argv[1:] or STAGES
    for s in only:
        print(f"\n{'='*70}\n== {s}\n{'='*70}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "src", f"{s}.py")],
                           cwd=ROOT, env=ENV)
        print(f"== {s} finished rc={r.returncode} in {time.time()-t:.0f}s", flush=True)
        if r.returncode != 0:
            print(f"!! stage {s} failed; stopping")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
