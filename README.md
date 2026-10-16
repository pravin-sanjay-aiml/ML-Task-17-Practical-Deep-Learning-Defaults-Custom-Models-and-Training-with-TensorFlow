#  Deep Learning & Neural Networks Fundamentals

## Overview
This repository contains a comprehensive, 8-phase practical guide to understanding and building Neural Networks using TensorFlow and Keras. It covers everything from default DNN configurations, custom loss functions, and layers, to writing custom training loops and utilizing TensorFlow's Autodiff.

##  Project Phases

* **Phase 1: Default DNN Configurations & Practical Guidelines**[cite: 26]
  * Configuration comparisons between Default DNN and Self-normalizing networks[cite: 26].
  * Guidelines for initialization (He/LeCun), activation (ELU/SELU), and normalization[cite: 26].
* **Phase 2: A Quick Tour of TensorFlow & Using It Like NumPy**[cite: 27]
  * Tensors, indexing, and mathematical operations[cite: 27].
  * NumPy to TensorFlow conversions, type casting, and differences in nomenclature[cite: 27].
  * Introduction to variables and specialized data structures (Sparse, Ragged, String, Sets, Queues)[cite: 27].
* **Phase 3: Custom Loss Functions & Saving Custom Components**[cite: 28]
  * Implementation of Huber loss from scratch to handle noisy regression data[cite: 28].
  * Subclassing `keras.losses.Loss` and handling `get_config()` for proper model saving and loading[cite: 28].
* **Phase 4: Custom Activations, Initializers, Regularizers, Constraints & Metrics**[cite: 29]
  * Building custom function-style components like Softplus, Glorot initializer, L1 regularizer, and non-negative weights[cite: 29].
  * Streaming metrics vs. standard metrics (implementing `HuberMetric` and `HuberMean`)[cite: 29].
* **Phase 5: Custom Layers, Custom Models & Losses Based on Model Internals**[cite: 30]
  * Weightless layers (`Lambda`) and stateful layers (`MyDense`)[cite: 30].
  * Multi-input/multi-output layers and training-aware layers (e.g., Gaussian Noise)[cite: 30].
  * Building a custom `ResidualRegressor` and adding internal model losses via reconstruction error[cite: 30].
* **Phase 6: Computing Gradients with Autodiff**[cite: 31]
  * Using `tf.GradientTape` for automatic differentiation and reverse-mode autodiff[cite: 31].
  * Handling numerical stability and stopping gradients with `@tf.custom_gradient` (e.g., stable Softplus implementation)[cite: 31].
  * Calculating Jacobians and working with persistent tapes[cite: 31].
* **Phase 7: Custom Training Loops**[cite: 32]
  * Writing full training loops from scratch using `tf.GradientTape` and `apply_gradients`[cite: 32].
  * Applying different optimizers and learning rates to different model layers (e.g., lower vs. upper layers)[cite: 32].
  * Handling metrics, validation passes, and constraints manually within the loop[cite: 32].
* **Phase 8: TensorFlow Functions, Graphs & Capstone**[cite: 33]
  * Converting Python functions to optimized TensorFlow graphs using `@tf.function`[cite: 33].
  * Understanding AutoGraph, tracing rules, polymorphism, and performance speed-ups[cite: 33].
  * Capstone A: Building a Layer Normalization layer from scratch[cite: 33].
  * Capstone B: Custom Fashion MNIST training loop with dual optimizers and `@tf.function` integration[cite: 33].

## Technologies & Libraries Used
* **Language:** Python 3[cite: 26, 33]
* **Core Libraries:** NumPy, Pandas, Matplotlib[cite: 26, 33]
* **Deep Learning Framework:** TensorFlow 2.20.0, Keras 3.13.2[cite: 33]

## 📊 Datasets Handled
* California Housing Dataset[cite: 32]
* Fashion MNIST[cite: 33]
