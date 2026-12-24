# Bounded split lookahead for XGBoost CPU hist

This patch adds a bounded root split search to XGBoost 2.1.4. It supports the native split score and an exact absolute-error score that evaluates the residual median on each side of a candidate split. The patched trainer exports standard XGBoost models.

## Parameters

| Parameter | Default | Behavior |
| --- | --- | --- |
| `hist_lookahead_depth` | `1` | Greedy splitting at `1`, bounded root lookahead at higher values. Tree depth and leaf limits still apply. |
| `hist_lookahead_node_budget` | `256` | Maximum number of temporary node scoring operations per tree. |
| `hist_split_score` | `native` | `native` uses XGBoost split gain. `exact_mae` uses the reduction in summed absolute residuals. |

The experimental training path targets in-memory CPU `hist`, single-output numerical data, no sample weights, and full row and column sampling. Missing feature values retain an explicit split direction. For `exact_mae`, use `reg:absoluteerror` and set `reg_lambda` and `reg_alpha` to zero.

## Build and test on Windows x64

The tested configuration uses MinGW-w64 UCRT GCC 16.2.0, Ninja 1.12.1 and CMake 3.31.6. Put the toolchain on `PATH` and set `$gccBin` to the MinGW `bin` directory. The packaging helper requires the official XGBoost 2.1.4 Python wrapper and the `wheel` module. The tested Python version is 3.12. Run from this project directory.

```powershell
git clone --branch v2.1.4 --recursive https://github.com/dmlc/xgboost.git work/official
git clone --branch v2.1.4 --recursive https://github.com/dmlc/xgboost.git work/experiment
git -C work/experiment apply (Resolve-Path ./lookahead.patch).Path
python -m pip install xgboost==2.1.4 wheel
foreach ($variant in @('official', 'experiment')) {
    cmake -S "work/$variant" -B "work/build-$variant" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON -DUSE_CUDA=OFF -DPLUGIN_FEDERATED=OFF
    if ($LASTEXITCODE) { throw 'CMake configuration failed' }
    cmake --build "work/build-$variant" --parallel 5
    if ($LASTEXITCODE) { throw 'CMake build failed' }
    python -B package.py "work/$variant/lib/xgboost.dll" $gccBin "work/wheel-$variant"
    if ($LASTEXITCODE) { throw 'Wheel packaging failed' }
}
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path work/wheel-official/site).Path
python -B checks.py control work/checks
$env:PYTHONPATH = (Resolve-Path work/wheel-experiment/site).Path
python -B checks.py experiment work/checks
Remove-Item Env:\PYTHONPATH
python -B checks.py reload work/checks
```

To use the built package in another application, install the wheel in that application's isolated Python environment or put `work/wheel-experiment/site` first on the Python import path for that process. The tests cover two-, three- and four-variable parity, bounded search, missing values, and loading exported models with the official package.

## Upstream

The patch targets XGBoost `v2.1.4` at commit `62e7923619352c4079b24303b367134486b1c84f`. Keep the submodule revisions pinned by that commit. The Apache 2.0 license is included. [Upstream XGBoost release](https://github.com/dmlc/xgboost/releases/tag/v2.1.4)
