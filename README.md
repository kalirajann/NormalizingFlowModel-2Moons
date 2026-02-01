# RealNVP Normalizing Flow - Notebook Structure

This project implements a RealNVP normalizing flow model to map the 2D make_moons dataset to a 2D standard Gaussian. The implementation is broken down into multiple notebooks for better organization and modularity.

## Notebook Structure

### 1. `01_data_preparation.ipynb`
**Purpose**: Data generation and preprocessing

- Sets up random seeds for reproducibility
- Generates the make_moons dataset (30,000 samples, noise=0.05)
- Normalizes data using Keras Normalization layer
- Creates TensorFlow dataset with batching
- Saves data artifacts to `data_artifacts.pkl` for use in subsequent notebooks

**Output**: `data_artifacts.pkl`

### 2. `02_model_architecture.ipynb`
**Purpose**: Model implementation

- Implements `AffineCouplingBlock`: Custom coupling layer with separate scale and translation networks
- Implements `NormalizingFlowModel`: RealNVP model that stacks multiple coupling layers
- Tests model architecture with forward/inverse pass verification

**Key Components**:
- Affine coupling transformation with alternating masks
- Separate Dense stacks for scale (tanh activation) and translation (linear activation)
- 4 coupling layers with alternating mask patterns

### 3. `03_training.ipynb`
**Purpose**: Model training

- Loads preprocessed data from `data_artifacts.pkl`
- Builds the model (includes model class definitions for standalone execution)
- Trains the model for 350 epochs using Adam optimizer (lr=0.001)
- Plots and saves training loss curve
- Saves model weights and training history

**Outputs**:
- `trained_model_weights.weights.h5`: Model weights
- `training_history.pkl`: Training history
- `training_loss_curve.png`: Loss curve plot

### 4. `04_evaluation.ipynb`
**Purpose**: Evaluation and visualization

- Loads trained model and data artifacts
- Visualizes data → latent space transformation
- Visualizes latent → generated samples
- Computes and displays metrics summary:
  - Mean of latent space
  - Covariance matrix
  - Skewness and kurtosis (normality proxies)

**Outputs**:
- `data_latent_generated.png`: Side-by-side visualization plots
- Console output with metrics summary

## Running the Notebooks

### Start Jupyter Notebook

```bash
# Make sure you're in the project directory and have activated the environment
conda activate realnvp-flow  # if using conda
jupyter notebook
```

Or use JupyterLab:

```bash
jupyter lab
```

This will open Jupyter in your browser. Then navigate to and run the notebooks in order.

### Execution Order

Run the notebooks in the following order:

1. **First**: `01_data_preparation.ipynb` - Generate and preprocess data
2. **Second**: `02_model_architecture.ipynb` - Define model architecture (optional, classes are redefined in training notebook)
3. **Third**: `03_training.ipynb` - Train the model
4. **Fourth**: `04_evaluation.ipynb` - Evaluate and visualize results

### Quick Start Commands

```bash
# 1. Activate environment
conda activate realnvp-flow

# 2. Start Jupyter
jupyter notebook
# or
jupyter lab

# 3. In Jupyter, open and run notebooks in order:
#    - 01_data_preparation.ipynb
#    - 02_model_architecture.ipynb (optional)
#    - 03_training.ipynb
#    - 04_evaluation.ipynb
```

## Setup

### Python Version Requirements

**Important**: TensorFlow requires Python 3.8-3.11. If you're using Python 3.12+, you'll need to create a conda environment with a compatible version.

### Option 1: Using Conda (Recommended)

**Quick setup with environment.yml:**
```bash
# Create environment from file
conda env create -f environment.yml
conda activate realnvp-flow

# Install Jupyter kernel
python -m ipykernel install --user --name realnvp-flow --display-name "Python 3 (RealNVP Flow)"
```

**Or manual conda setup:**
```bash
# Create a new conda environment with Python 3.11
conda create -n realnvp-flow python=3.11
conda activate realnvp-flow

# Run the setup script
./setup.sh
```

### Option 2: Manual Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Setup Jupyter kernel
python -m ipykernel install --user --name realnvp-flow --display-name "Python 3 (RealNVP Flow)"
```

### Setup Jupyter Kernel (Optional)

To use a custom kernel for the notebooks:

```bash
# Install ipykernel if not already installed
pip install ipykernel

# Install the kernel
python -m ipykernel install --user --name realnvp-flow --display-name "Python 3 (RealNVP Flow)"
```

Or use the provided `kernel.json` configuration file.

## Dependencies

All dependencies are listed in `requirements.txt`:
- numpy>=1.21.0
- tensorflow>=2.10.0
- tensorflow-probability>=0.18.0
- scikit-learn>=1.0.0
- matplotlib>=3.5.0
- scipy>=1.9.0
- jupyter>=1.0.0
- ipykernel>=6.0.0

## Design Choices

- **Coupling layers**: 4 layers with alternating masks
- **Hidden architecture**: 2 hidden layers with 64 units per Dense stack
- **Learning rate**: 0.001 (standard Adam learning rate)
- **Batch size**: 128
- **Epochs**: 350
- **Scale clamping**: tanh activation scaled by 0.5 for numerical stability

## Files Generated

- `data_artifacts.pkl`: Preprocessed data and normalizer statistics
- `trained_model_weights.h5`: Trained model weights
- `training_history.pkl`: Training loss history
- `training_loss_curve.png`: Training loss visualization
- `data_latent_generated.png`: Data transformation visualizations
