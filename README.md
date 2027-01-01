# AI Library

A small machine learning library written from scratch in C#. It has no external dependencies: the autograd engine, layers, optimizers and data utilities are all implemented in this repo.

It is a learning project, built for understanding how things work rather than for speed. Every number is its own node in the computation graph, and everything runs on the CPU.

## Features

| Area | What's included |
| --- | --- |
| **Autograd** | Scalar `Value` type with operator overloading and `Backward()` |
| **Layers** | `LinearLayer`, `EmbeddingLayer`, `LayerNorm`, `Dropout`, `ReLU`, `Tanh`, `ActivationLayer` |
| **Models** | `MLP`, `RNN`, `GRU`, stacked `RNNStack` / `GRUStack`, and a `Model` base class for your own |
| **Optimizers** | `SGD` (optional L1/L2 regularization) and `Adam` (with weight decay), both with optional gradient clipping |
| **LR schedulers** | `StepLRScheduler`, `LambdaLRScheduler` |
| **Losses** | Cross-entropy, binary cross-entropy, MSE |
| **Weight init** | Kaiming (default), Xavier, sparse, uniform random, constant |
| **Data** | Toy, file and text datasets, a word-level `Vocab`, and a pandas-inspired `Series` |

## Getting started

You need the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0).

```bash
git clone https://github.com/TediBalint/AI-Library.git
cd AI-Library
dotnet build
```

To use the library in your own project, add a reference to it:

```bash
dotnet add reference path/to/AI-Library/AI_Library/AI_Library.csproj
```

## Quick start

### Autograd

```csharp
using AI_Library.Machine_Learning.Neural_Networks.Engine;

Value a = new Value(2);
Value b = new Value(-3);
Value c = new Value(5);

Value o = (a * b + c) ^ 2;   // ^ is power
o.Backward();

Console.WriteLine(o.data);   // 1
Console.WriteLine(a.grad);   // 6
```

`^` has lower precedence than `+` and `*` in C#, so use parentheses around powers.

### Training a classifier

This trains an MLP to tell whether a point is inside a circle:

```csharp
using AI_Library.Data.Datasets;
using AI_Library.Machine_Learning.Neural_Networks;
using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Optim;
using AI_Library.Utils;

RandomGen.SetSeed(42);

var dataset = new CircleClassifierDataset(samples: 100, center_X: 0.5, center_Y: 0.5, radius: 1.0, area: 1.2);
var model = new MLP(2, [16, 16, 1], [Functional.ReLU, Functional.ReLU, Functional.Sigmoid]);
var optimizer = new Adam(model.Parameters(), _lr: 0.01);

for (int epoch = 1; epoch <= 100; epoch++)
{
    Value loss = 0;
    foreach ((List<Value> X, Value y) in dataset)
        loss += Functional.BCE(model.Forward(X)[0], y);

    optimizer.zero_grad();
    loss.Backward();
    optimizer.step();

    if (epoch % 10 == 0)
        Console.WriteLine($"Epoch {epoch} | Loss: {loss.data / dataset.Count:F4}");
}

model.Save("circle_model.txt");
```

The loss falls from about 0.59 at epoch 10 to 0.04 at epoch 100.

`Save` stores only the parameters, so create a model with the same architecture before calling `Load`.

### Defining your own model

Inherit from `Model`, then fill in `forward_layers` (run in order) and `param_layers` (trained and saved):

```csharp
public class MyModel : Model
{
    public MyModel()
    {
        forward_layers = [
            new LinearLayer(27, 32),
            new ReLU(),
            new LinearLayer(32, 27)
        ];
        param_layers = [.. forward_layers];
    }
}
```

Call `model.Train()` before training and `model.Eval()` before inference. This turns gradients and dropout on or off.

## Examples

`TestProject` is a console app with runnable examples:

| Example | Description |
| --- | --- |
| `BaseTests` | Autograd, single neuron, line fitting and circle classification |
| `ModelTest` | Custom model with layer normalization |
| `SeriesTests` | Basic `Series` operations |
| `MakeMore` | Character-level name generation with an MLP or GRU, trained on `names.txt` |
| `LLMProject` | Word-level GRU language model trained on Hungarian text |

Choose which one to run by editing `Main` in `TestProject/Program.cs`, then run it from the `TestProject` folder, since data paths are relative:

```bash
cd TestProject
dotnet run -c Release
```

The recurrent models are slow to train, so start with a small `max_words` or `max_sentences`.

## Project structure

```
AI_Library/
├── Data/
│   ├── DataFrame/           # Placeholder
│   ├── Datasets/            # Toy, file and NLP datasets
│   ├── NLP/                 # Vocab
│   └── Series/              # 1D labelled data
├── Machine Learning/
│   ├── Decision Trees/      # Work in progress
│   └── Neural Networks/
│       ├── Engine/          # Value (autograd) and Neuron
│       ├── Layers/
│       └── RecurrentNeuralNetworks/
├── Optim/                   # Optimizers and LR schedulers
└── Utils/                   # Functional ops, RNG, weight init
TestProject/                 # Runnable examples
```

## Status

Work in progress:

- `DecisionTreeClassifier` has splitting and entropy helpers, but can't be trained yet
- `DataFrame` is an empty placeholder
- `Dataloader` and some `Series` methods (`sample`, `value_counts`, index-based `loc`) don't work yet