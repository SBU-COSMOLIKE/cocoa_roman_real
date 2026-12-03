"""One-parameter profile of the roman_real hybrid example 1.

The hybrid examples emulate the distances and the matter power spectra
(use_emulator: 2), and cosmolike computes the survey projections.
Example 1 is roman_real.cosmic_shear (cosmic shear) with NLA on example1.dataset;
its configuration is EXAMPLE_EMUL2_EVALUATE1.yaml (--input selects
another). It holds one sampled parameter at each value of a grid around
a saved minimum (--minfile, the JSON record of the matching minimization)
and minimizes the others; the minimized -2 ln(posterior) against the
held value is the profile, priors included.

run() of cocoa_hybrid_sampling.py (in cosmolike_core) does the work; its
docstring explains every mode and option. From cocoa/Cocoa:

    mpirun -n 2 --bind-to none python ./projects/roman_real/prof/EXAMPLE_EMUL2_PROFILE1.py
        --profile ns --nstw 200 --numpts 11 --factor 1 --outroot hybrid_profile1
        --minfile ./projects/roman_real/chains/hybrid_min1.json

The mpirun command is one line, wrapped here. The project README covers
MPI runs across nodes.
"""

from pathlib import Path
import sys

# project = the roman_real folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is prof/,
# parents[1] is roman_real/). core = Cocoa/external_modules/code/
# cosmolike_core, which holds cocoa_hybrid_sampling.py; putting it
# first on the import path (sys.path) lets the import below find it.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# The run starts only when the file is executed as a script, not when
# it is imported.
if __name__ == "__main__":
    run(
        mode="profile",
        project=project,
        example=1,
    )
