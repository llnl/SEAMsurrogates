# SEAM Surrogate Modeling and Design Optimization Course

![](SEAM_Logo_2025-01.png)

## Overview  

This repository contains materials for an introductory course on "Surrogate Modeling and Design Optimization," originally developed for the Shared Education in Applied Machine learning (SEAM) professional development program at Lawrence Livermore National Laboratory (LLNL).
It features the `surmod` Python package, which implements core techniques including Feedforward Neural Networks (FFNNs) and Gaussian Processes (GPs) as surrogates, basic Bayesian Optimization (BO) for design optimization, and Sensitivity Analysis (SA).
Weekly workflow scripts in the `scripts` directory demonstrate these methods in practice.
Example datasets included in the `data` directory are used to support hands-on learning and experimentation.  

For more detailed documentation on the modules in the `surmod` package, please view our [documentation](https://seamsurrogates.readthedocs.io/en/latest/index.html).

Information about the SEAM program is available to employees of Lawrence Livermore National Laboratory at https://seam.llnl.gov.

Please send correspondence about this code to seam@llnl.gov.

## Getting Started

**Requirements:** Python 3.10–3.13 (check with `python3 --version`).

1. **Clone the repository**
```bash
    git clone https://github.com/LLNL/SEAMsurrogates.git
    cd SEAMsurrogates
```

2. **Create a virtual environment**
```bash
    python3 -m venv .venv
```

3. **Activate the virtual environment**
```bash
    source .venv/bin/activate
```

4. **Install the `surmod` package and dependencies locally**
```bash
    pip install -e .
```

5. **For development (optional)**: Install development dependencies for testing and linting
```bash
    pip install -e ".[dev]"
```

## Datasets

The datasets in the `data` directory are from different sources:

- The JAG ICF dataset is from this [repo](https://github.com/llnl/macc/tree/master).
- The borehole dataset was simulated from the [borehole function](https://www.sfu.ca/~ssurjano/borehole.html).
- The datasets that start with `hst` are from satellite drag simulations of the Hubble Space Telescope (HST) and are sampled from larger datasets in the [Gramacy Lab `tpm` repository](https://bitbucket.org/gramacylab/tpm/src/master/). See Sun et al. (2019), ["Emulating satellite drag from large simulation experiments"](https://arxiv.org/abs/1712.00182), *SIAM/ASA Journal on Uncertainty Quantification* 7(2), 720-759, and Mehta et al. (2014), "Modeling satellite drag coefficients with response surfaces", *Advances in Space Research* 54(8), 1590-1607.

## Course Outline

| Week | Topic                                            | Driver Scripts                                                                                                                 |
| ---- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| 1    | Deep Learning, PyTorch, and Surrogate Modeling   |                                                                                                                                |
| 2    | Neural Network (NN) Surrogate Models             | [`nn_sandbox.py`](scripts/neural_network/nn_sandbox.py)                                                                        |
| 3    | NN Surrogates with Example Data                  | [`nn_fromdata.py`](scripts/neural_network/nn_fromdata.py)                                                                      |
| 4    | Gaussian Process (GP) Surrogate Models           | [`gp_sandbox.py`](scripts/gaussian_process_regression/gp_sandbox.py)                                                           |
| 5    | GP Surrogates with Example Data                  | [`gp_fromdata.py`](scripts/gaussian_process_regression/gp_fromdata.py)                                                         |
| 6    | Bayesian Optimization (BO) for Design            | [`bo_sandbox.py`](scripts/bayesian_optimization/bo_sandbox.py)                                                                 |
| 7    | BO with Example Data                             | [`bo_fromdata.py`](scripts/bayesian_optimization/bo_fromdata.py)                                                               |
| 8    | Sensitivity Analysis (SA)                        | [`sa_sandbox.py`](scripts/sensitivity_analysis/sa_sandbox.py), [`sa_fromdata.py`](scripts/sensitivity_analysis/sa_fromdata.py) |
| 9    | Final Project Problem Formulation                |                                                                                                                                |
| 10   | Final Project Development                        |                                                                                                                                |
| 11   | Final Project Development                        |                                                                                                                                |
| 12   | Final Project Presentations                      |                                                                                                                                |

## Contributors

- Jason Bernstein ([bernstein8@llnl.gov](mailto:bernstein8@llnl.gov))
- Emily Bogle ([bogle4@llnl.gov](mailto:bogle4@llnl.gov))
- Andrew Gillette ([gillette7@llnl.gov](mailto:gillette7@llnl.gov))
- Kevin Quinlan ([quinlan5@llnl.gov](mailto:quinlan5@llnl.gov))

## License

This software is distributed under the terms of the BSD-Commercial license.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

## Release

LLNL-CODE-2010455
