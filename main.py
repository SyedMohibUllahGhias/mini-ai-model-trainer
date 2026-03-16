"""
Mini AI Model Trainer Framework
================================
Demonstrates all core OOP concepts:
  - Class & Instance Attributes
  - Abstraction (ABC + @abstractmethod)
  - Single Inheritance
  - Method Overriding
  - super()
  - Polymorphism
  - Composition
  - Aggregation
  - Magic Methods (__repr__)
  - Instance Methods
"""

from abc import ABC, abstractmethod
import random


# ─────────────────────────────────────────────
# 1. ModelConfig  (Composition object)
# ─────────────────────────────────────────────
class ModelConfig:
    """Stores hyperparameters for a model.

    Demonstrates:
      - Instance attributes  (model_name, learning_rate, epochs)
      - Magic method         (__repr__)
    """

    def __init__(self, model_name: str, learning_rate: float = 0.01, epochs: int = 10):
        self.model_name    = model_name        # instance attribute
        self.learning_rate = learning_rate     # instance attribute
        self.epochs        = epochs            # instance attribute

    def __repr__(self) -> str:
        """Magic method – human-readable representation."""
        return (
            f"[Config] {self.model_name:<15} | "
            f"lr={self.learning_rate} | "
            f"epochs={self.epochs}"
        )


# ─────────────────────────────────────────────
# 2. BaseModel  (Abstract Base Class)
# ─────────────────────────────────────────────
class BaseModel(ABC):
    """Abstract base for every model type.

    Demonstrates:
      - Abstraction        (@abstractmethod)
      - Class attribute    (model_count)
      - Composition        (owns a ModelConfig instance)
    """

    model_count: int = 0   # ← class attribute shared by all instances

    def __init__(self, config: ModelConfig):
        self.config = config              # composition: BaseModel *owns* config
        BaseModel.model_count += 1        # increment class-level counter

    @abstractmethod
    def train(self, data: list) -> None:
        """Train the model on the provided dataset."""
        ...

    @abstractmethod
    def evaluate(self, data: list) -> None:
        """Evaluate the model and report a metric."""
        ...


# ─────────────────────────────────────────────
# 3. LinearRegressionModel  (Concrete subclass)
# ─────────────────────────────────────────────
class LinearRegressionModel(BaseModel):
    """Linear Regression implementation.

    Demonstrates:
      - Single Inheritance  (→ BaseModel)
      - super()             (calls BaseModel.__init__)
      - Method Overriding   (train, evaluate)
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)          # ← super() calls parent __init__

    def train(self, data: list) -> None:
        """Override: simulate gradient-descent training."""
        n      = len(data)
        lr     = self.config.learning_rate
        epochs = self.config.epochs
        print(
            f"LinearRegression: Training on {n} samples "
            f"for {epochs} epochs (lr={lr})"
        )

    def evaluate(self, data: list) -> None:
        """Override: report a simulated MSE."""
        mse = round(random.uniform(0.01, 0.09), 3)
        print(f"LinearRegression: Evaluation MSE = {mse}")


# ─────────────────────────────────────────────
# 4. NeuralNetworkModel  (Concrete subclass)
# ─────────────────────────────────────────────
class NeuralNetworkModel(BaseModel):
    """Neural Network implementation.

    Demonstrates:
      - Single Inheritance  (→ BaseModel)
      - super()             (calls BaseModel.__init__)
      - Extra instance attr (layers)
      - Method Overriding   (train, evaluate – different output)
    """

    def __init__(self, config: ModelConfig, layers: list[int] = None):
        super().__init__(config)                          # ← super()
        self.layers = layers if layers is not None else [64, 32, 1]  # extra attr

    def train(self, data: list) -> None:
        """Override: simulate forward/back-prop training."""
        n      = len(data)
        lr     = self.config.learning_rate
        epochs = self.config.epochs
        print(
            f"NeuralNetwork {self.layers}: Training on {n} samples "
            f"for {epochs} epochs (lr={lr})"
        )

    def evaluate(self, data: list) -> None:
        """Override: report a simulated accuracy (different metric from LR)."""
        accuracy = round(random.uniform(85.0, 99.0), 1)
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy}%")


# ─────────────────────────────────────────────
# 5. DataLoader  (Aggregation object)
# ─────────────────────────────────────────────
class DataLoader:
    """Holds a dataset independently.

    Demonstrates:
      - Aggregation: Trainer *uses* DataLoader but does not own it
    """

    def __init__(self, dataset: list):
        self.dataset = dataset            # instance attribute

    def get_data(self) -> list:
        """Return the dataset."""
        return self.dataset


# ─────────────────────────────────────────────
# 6. Trainer  (Orchestrator – uses Aggregation)
# ─────────────────────────────────────────────
class Trainer:
    """Orchestrates the full train → evaluate pipeline.

    Demonstrates:
      - Aggregation    (receives DataLoader externally)
      - Polymorphism   (run() works with ANY BaseModel subclass)
      - Instance method (run)
    """

    def __init__(self, model: BaseModel, data_loader: DataLoader):
        self.model       = model           # aggregation: passed in, not created here
        self.data_loader = data_loader     # aggregation

    def run(self) -> None:
        """Polymorphic: calls train() + evaluate() on whatever model is stored."""
        data = self.data_loader.get_data()
        name = self.model.config.model_name
        print(f"\n--- Training {name} ---")
        self.model.train(data)     # ← polymorphism: correct override is dispatched
        self.model.evaluate(data)  # ← polymorphism


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # --- Configs (composition objects) ---
    lr_config  = ModelConfig("LinearRegression", learning_rate=0.01,  epochs=10)
    nn_config  = ModelConfig("NeuralNetwork",    learning_rate=0.001, epochs=20)

    print(lr_config)   # __repr__
    print(nn_config)   # __repr__

    # --- Instantiate models ---
    lr_model = LinearRegressionModel(lr_config)
    nn_model = NeuralNetworkModel(nn_config, layers=[64, 32, 1])

    print(f"Models created: {BaseModel.model_count}")  # class attribute

    # --- DataLoader (aggregation: exists independently) ---
    loader = DataLoader(dataset=[1.2, 3.4, 5.6, 7.8, 9.0])

    # --- Trainers demonstrate polymorphism ---
    Trainer(lr_model, loader).run()
    Trainer(nn_model, loader).run()