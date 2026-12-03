"""Nautilus nested sampling of the roman_real hybrid example 1.

The hybrid examples emulate the distances and the matter power spectra
(use_emulator: 2), and cosmolike computes the survey projections.
Example 1 is roman_real.cosmic_shear (cosmic shear) with NLA on example1.dataset;
its configuration is EXAMPLE_EMUL2_EVALUATE1.yaml (--input selects
another). It samples the posterior with Nautilus, a nested sampler that
also estimates the Bayesian evidence, and saves weighted samples and a
YAML convergence record.

run() of cocoa_hybrid_sampling.py (in cosmolike_core) does the work; its
docstring explains every mode and option. From cocoa/Cocoa, with Cocoa
activated (start_cocoa.sh), check the setup without sampling:

    python ./projects/roman_real/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --check

then sample:

    mpirun -n 2 --bind-to none python \\
        ./projects/roman_real/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py \\
        --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

--nlive is the number of live points and --neff the target number of
effective posterior samples; --maxfeval (default 5000000) caps the total
likelihood calls. The results go to projects/roman_real/chains/ under the
--outroot name. An existing result is never overwritten: --resume
continues an unfinished checkpoint with the same prefix and settings.
The project README covers MPI runs across nodes.
"""

from pathlib import Path
import sys

# project = the roman_real folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is mcmc/,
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
        mode="nautilus",
        project=project,
        example=1,
    )
