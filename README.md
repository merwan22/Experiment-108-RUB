# Experiment-108-RUB
Simulation of electron trajectories, Monte Carlo methods, and particle decay at RUB

## Files

- `labcourse.jl` contains the Julia Pluto notebook.
- `resonance.dat` contains the measured mass-bin centres and counts.

## Run the notebook

1. Download the repository and keep `labcourse.jl` and `resonance.dat` together in the same folder.
2. Start Julia. If Pluto is missing, type `import Pkg` and then `Pkg.add("Pluto")` in the Julia prompt.
3. Launch Pluto.

   ```julia
   import Pluto
   Pluto.run()
   ```

4. Open `labcourse.jl` from the Pluto home page. Let Pluto install the notebook dependencies on the first run, then check that the plots and results appear.

The peak-width resampling and chi-square calibration use fixed random seeds. Individual outcomes in the unseeded sampling and decay simulations can vary between runs.
