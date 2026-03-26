# Boolion

A Python library for Taylor series decomposition of Boolean functions and continuous-domain simulation of Boolean networks.

## Paper

> Manicka, S., Johnson, K., Levin, M., & Murrugarra, D. (2023). The nonlinearity of regulation in biological networks. *npj Systems Biology and Applications*, 9, 10.

## Overview

**Boolion** provides a mathematical framework for analyzing Boolean functions and networks by decomposing them into their multilinear Taylor expansion. This enables:

- **Continuous relaxation:** Evaluate Boolean functions on inputs in the continuous domain [0, 1]^n rather than just {0, 1}^n, revealing the smooth landscape underlying discrete logic
- **Order-by-order analysis:** Decompose a Boolean function into its 0th-order (bias), 1st-order (individual variable effects), 2nd-order (pairwise interactions), and higher-order terms
- **Network simulation:** Simulate Boolean network dynamics using Taylor expansions at any approximation order, showing how dynamics change as higher-order interactions are included
- **Comparative analysis:** Compare biological Boolean network models against random ensembles to identify distinctive dynamical signatures

The Taylor decomposition uses finite differences to compute all mixed partial derivatives of the Boolean function, yielding a complete polynomial representation that is exact on Boolean inputs and provides a principled interpolation on continuous inputs.

## Core Components

### `boolion.py` — Boolean Function Decomposition

The `boolion` class handles individual Boolean functions:

- `loadLUT(LUTtoOne)` — Load a Boolean function from its truth table (rows mapping to output 1)
- `decomposeFunction()` — Compute the full Taylor decomposition (all derivatives up to order n)
- `computeFunctionValueTaylor(inputs, approxUpto)` — Evaluate using Taylor expansion at a given approximation order
- `computeFunctionValueProbabilistic(inputs)` — Evaluate using probabilistic (mean-field) computation

### `boolionnet.py` — Boolean Network Simulation

The `boolionnet` class handles networks of Boolean functions:

- `set(state)` — Set network state (supports batched inputs)
- `update(iters, approxUpto, saveIntermediateOrders)` — Iterate the network using Taylor expansions, optionally saving states at each approximation order

## Repository Structure

```
├── boolion.py                   # Core: Taylor decomposition of Boolean functions
├── boolionnet.py                # Core: Boolean network simulation via Taylor series
├── SimulateModels.py            # Simulate biological + random network ensembles
├── AnalyzeBooleanModel.py       # Analyze network dynamics
├── AnalyzeSimulationData.py     # Process and visualize simulation results
├── PrepareModelsForSimulation.py        # Prepare network models from databases
├── RandomNetworkGeneratorExample.py     # Generate random Boolean network ensembles
├── BoolionnetModelCheck.py              # Model validation checks
├── canalizing_function_toolbox_v1_9.py  # Canalization analysis utilities
├── Data/                        # Simulation and analysis output files
├── derivatives_bio_models/      # Pre-computed Taylor derivatives for biological models
├── derivatives_random_models/   # Pre-computed Taylor derivatives for random models
├── inputs_funcs_bio_models/     # Input wiring and functions for biological models
└── inputs_funcs_random_models/  # Input wiring and functions for random models
```

## Getting Started

### Requirements

- Python 3
- PyTorch
- NumPy

### Basic Usage

```python
from boolion import boolion
import torch

# Define a Boolean function via its truth table rows that output 1
# Example: 3-input majority function (outputs 1 when ≥2 inputs are 1)
LUTtoOne = torch.tensor([[0,1,1], [1,0,1], [1,1,0], [1,1,1]])

b = boolion()
b.loadLUT(LUTtoOne)
b.decomposeFunction()

# Evaluate on continuous inputs
inputs = torch.tensor([[[0.3, 0.7, 0.5]]])  # shape: (1, 1, 3)
value = b.computeFunctionValueTaylor(inputs, approxUpto=3)
```

### Simulating a Boolean Network

```python
from boolionnet import boolionnet
import torch

# Define network: list of input indices and Boolean functions per node
inputsList = [[0, 1], [1, 2], [0, 2]]
functionsList = [torch.tensor([0,0,0,1]), torch.tensor([0,1,1,0]), torch.tensor([0,1,1,1])]

bn = boolionnet(inputsList=inputsList, functionsList=functionsList)
bn.set(torch.tensor([[0.5, 0.5, 0.5]]))
bn.update(iters=10, approxUpto=2, saveIntermediateOrders=True)
```

### Running Batch Simulations

```bash
# Simulate biological models and their random ensembles
python SimulateModels.py

# Analyze simulation results
python AnalyzeSimulationData.py
```
