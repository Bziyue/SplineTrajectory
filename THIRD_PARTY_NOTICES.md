# Third-party notices

## Frozen planner benchmark sources

`benchmarks/planners/upstream/GCOPTER` contains unmodified numerical source snapshots from
GCOPTER commit `e0444f6d47b84f972ced91746b05feb36ce1fd4f`. Its MIT license and original
copyright notices are retained in that directory and in the files.

`benchmarks/planners/upstream/SUPER` contains unmodified numerical source snapshots from
SUPER commit `2ad3419c127a617c6d7df6925e81a14175a9c096`. Original MIT and/or
LGPL-3.0-or-later notices are retained as supplied. LGPL and GPL license texts accompany the
snapshot. The generated standalone bindings retain the corresponding notices. SUPER-derived
point-penalty adapters in `benchmarks/planners/PlannerCosts.hpp` are LGPL-3.0-or-later.

The GCOPTER L-BFGS snapshot is also used by the runnable examples; SUPER dependencies are benchmark-only. The authoritative source manifest is
[upstream/manifest.json](benchmarks/planners/upstream/manifest.json).
The [benchmark guide](benchmarks/planners/README.md) records the exact extraction and portability
adaptations, update process, and numerical verification. No original solver/adjoint algorithm
is reformatted or patched in the stored snapshots. The three public library headers retain
their existing MIT license.
