# MixPFN-v2

Mineral composition estimation from ordered SWIR spectra. Built with PriorLabs-TabPFN.

## Quick start

Use Python 3.11. To rescore the paper evidence, install NumPy, extract the paper experiment archive, and run:

```sh
python -m pip install "numpy>=1.24,<3"
python run.py score /path/to/extracted-archive/evidence --output scores.csv
```

For inference, see [the user guide](docs/inference.md). For data layouts and evaluation settings, see [paper experiments](docs/paper-experiments.md).

## License

Apache-2.0 covers the MixPFN-v2 source files. The upstream TabPFN 2.0.9 runtime and checkpoint have separate [Prior Labs terms](docs/Prior-Labs-License.txt).
