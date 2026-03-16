# Mini AI Model Trainer Framework

A lightweight Python framework that demonstrates core Object‑Oriented Programming (OOP) concepts by training simple machine‑learning models.

## Features
- **Class & Instance attributes**
- **Abstraction** using `ABC` and `@abstractmethod`
- **Single inheritance** and `super()`
- **Method overriding** for `train` and `evaluate`
- **Magic methods** (`__repr__`) for readable config objects
- **Composition** (`BaseModel` owns a `ModelConfig`)
- **Aggregation** (`Trainer` receives a `DataLoader`)
- **Polymorphism** – `Trainer` works with any subclass of `BaseModel`
- **Simple demo models** – Linear Regression and a Neural Network

## Project Structure
```
mini-ai-model-trainer/
├── model_config.py   # (optional) config class – defined in main.py
├── base_model.py     # abstract base class – defined in main.py
├── linear_regression.py  # concrete subclass – defined in main.py
├── neural_network.py     # concrete subclass – defined in main.py
├── data_loader.py        # aggregation object – defined in main.py
├── trainer.py            # orchestrator – defined in main.py
├── main.py               # entry point and demo script
├── pyproject.toml        # project metadata
└── README.md             # this file
```
*(All classes are currently defined in `main.py` for simplicity.)*

## Installation
```bash
# Clone the repository
git clone <repo-url>
cd mini-ai-model-trainer

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/Scripts/activate  # on Windows PowerShell use `.venv\Scripts\activate`

# Install dependencies (none beyond the standard library)
pip install -r requirements.txt  # if a requirements file exists
```

## Usage
Run the demo script to see the framework in action:
```bash
python main.py
```
The script will:
1. Create two `ModelConfig` objects.
2. Instantiate a `LinearRegressionModel` and a `NeuralNetworkModel`.
3. Print the configuration objects via `__repr__`.
4. Show the total number of model instances (`BaseModel.model_count`).
5. Load a small synthetic dataset with `DataLoader`.
6. Run a `Trainer` for each model, demonstrating polymorphic `train` and `evaluate` methods.

## Example Output
```
[Config] LinearRegression | lr=0.01 | epochs=10
[Config] NeuralNetwork   | lr=0.001 | epochs=20
Models created: 2

--- Training LinearRegression ---
LinearRegression: Training on 5 samples for 10 epochs (lr=0.01)
LinearRegression: Evaluation MSE = 0.042

--- Training NeuralNetwork ---
NeuralNetwork [64, 32, 1]: Training on 5 samples for 20 epochs (lr=0.001)
NeuralNetwork: Evaluation Accuracy = 93.7%
```

## License
This project is licensed under the MIT License.

---
*Built to illustrate OOP principles in a concise, runnable example.*
# mini-ai-model-trainer
