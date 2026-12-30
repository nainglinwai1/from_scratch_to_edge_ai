# Week 4 References — Neural Networks from Scratch

This list supports the Week 4 module and the bridge to PyTorch in Week 5. Use section
(a) for exact API names and behaviour of the tools used in the demos and exercises; use
section (b) for explanations and visual intuition; use section (c) for the original
papers behind the methods; and section (d) for optional deeper reading. The module is
verified on NumPy 1.26.4 and Matplotlib 3.10.9 with Python 3.12; **no deep-learning
framework is required in Week 4**, and the PyTorch links are for the Week 5 bridge.

Every URL below was opened and checked on 2026-12-30. Documentation sites follow the
latest release; if a live page and a pinned package disagree, the installed function
signature or the versioned source is authoritative.

## (a) Official documentation and tools

**1. NumPy.** *`numpy.dot`* (NumPy documentation). https://numpy.org/doc/stable/reference/generated/numpy.dot.html. Accessed 2026-12-30.
Annotation: Reference for the dot product used for a single neuron (`np.dot(w, x)`) and for matrix multiplication of batches (`X @ W`). Covers the 1D and 2D shape rules; the course stores samples in rows, so a batch is `X @ W`, not `W @ X`.

**2. NumPy.** *Broadcasting* (NumPy user guide). https://numpy.org/doc/stable/user/basics.broadcasting.html. Accessed 2026-12-30.
Annotation: Explains how a bias of shape `(n_out,)` or `(1, n_out)` is added to every row of a batch output `(m, n_out)` without a loop. The shape-compatibility rules in this guide are what Demo 1 uses to check the `(4, 2) @ (2, 3) + (3,)` layer and the 2D label-reshaper in the loss.

**3. NumPy.** *Random Generator* (`numpy.random.default_rng`). https://numpy.org/doc/stable/reference/random/generator.html. Accessed 2026-12-30.
Annotation: Documents the modern seeded generator used throughout the module (`default_rng(42)`): data generation, stratified splits, and Glorot-style weight initialisation. Reproducibility in the demos and solutions depends on this API.

**4. Matplotlib.** *Pyplot tutorial* (Matplotlib documentation). https://matplotlib.org/stable/tutorials/pyplot.html. Accessed 2026-12-30.
Annotation: The plotting interface used in Demo 1 (activation curves and softmax bars), Demo 2 (loss curves, learning-rate comparison, decision boundary), and Exercise 2. Covers figures, subplots, labels, and saving images.

**5. PyTorch.** *`torch.nn.Linear`* (PyTorch documentation). https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html. Accessed 2026-12-30.
Annotation: Week 5 bridge for the Week 4 dense layer. `nn.Linear(n_in, n_out)` stores a weight matrix and bias and applies `x W^T + b`, the same affine map as `X @ W + b` with a transposed weight convention to check when moving to PyTorch.

**6. PyTorch.** *`torch.nn.BCEWithLogitsLoss`* (PyTorch documentation). https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html. Accessed 2026-12-30.
Annotation: Week 5 bridge for binary cross-entropy. It combines a sigmoid layer and the BCE loss in one numerically stable operation; the corresponding Week 4 function is `bce_loss` on sigmoid probabilities with clipping.

**7. PyTorch.** *`torch.nn.BCELoss`* (PyTorch documentation). https://docs.pytorch.org/docs/stable/generated/torch.nn.BCELoss.html. Accessed 2026-12-30.
Annotation: The unfused BCE loss that expects probabilities in `[0, 1]`. Useful for comparison with `BCEWithLogitsLoss` and for understanding why clipping or the fused class matters when predictions reach 0 or 1.

**8. PyTorch.** *`torch.Tensor.backward`* (PyTorch documentation). https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html. Accessed 2026-12-30.
Annotation: Documents the call that replaces the hand-written `backward` function of Demo 2. Explains that gradients accumulate into `.grad` (hence `zero_grad()`), which is the mechanism behind the Week 4 "backpropagation computes gradients" idea.

**9. PyTorch.** *`torch.optim.SGD`* (PyTorch documentation). https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html. Accessed 2026-12-30.
Annotation: The optimizer that performs the Week 4 update `θ ← θ − η ∇L` when `step()` is called. The `lr` argument is the same learning rate compared on validation data in Demo 2.

**10. PyTorch.** *Neural Networks* (Deep Learning with PyTorch: A 60 Minute Blitz). https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html. Accessed 2026-12-30.
Annotation: A short end-to-end Week 5 preview: define a module, run a forward pass, compute a loss, call `backward()`, and step an optimizer. Read it after Session 2 to see each hand-written component replaced by the library.

## (b) Teaching references and intuition

**11. Nielsen, M. A.** *Neural Networks and Deep Learning* (online book). http://neuralnetworksanddeeplearning.com/. Accessed 2026-12-30.
Annotation: A free, widely used introduction. Chapters 1–2 cover perceptrons, sigmoid neurons, the quadratic cost, gradient descent, and backpropagation with worked examples; Chapter 3 discusses overfitting and validation. The book's notation differs slightly from the course (column vectors, `(w, b)` pairs), but the mathematics matches.

**12. Stanford CS231n.** *Neural Networks Part 1: Setting up the Architecture.* https://cs231n.github.io/neural-networks-1/. Accessed 2026-12-30.
Annotation: A compact reference for neurons, common activation functions (sigmoid, tanh, ReLU and variants), architecture, and parameter counting. Supports Sections 3–5 of Lesson 1.

**13. Stanford CS231n.** *Optimization: Stochastic Gradient Descent.* https://cs231n.github.io/optimization-1/. Accessed 2026-12-30.
Annotation: Explains the loss as a function of parameters, gradients, numerical gradient checking, and gradient descent with learning-rate effects. Supports Lesson 2 Sections 2–5; note that its examples use only our general concepts, and the course uses its own two-moons network.

**14. Stanford CS231n.** *Neural Networks Part 3: Learning and Evaluation.* https://cs231n.github.io/neural-networks-3/. Accessed 2026-12-30.
Annotation: Covers the training loop, gradient checks in practice, validation and test splits, and sanity checks for overfitting. Useful background for Demo 2's evaluation protocol and the assignment's three-way split.

**15. Goodfellow, I., Bengio, Y., & Courville, A.** *Deep Learning*, Chapter 6: Deep Feedforward Networks. https://www.deeplearningbook.org/contents/mlp.html. Accessed 2026-12-30.
Annotation: The authoritative textbook treatment of feedforward networks, hidden units, output units, cost functions, and backpropagation. More mathematical than this week; use it to confirm why sigmoid + BCE gives `a − y` and why cross-entropy is preferred over MSE for classification.

**16. 3Blue1Brown.** *Neural Networks* (video series). https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi. Accessed 2026-12-30.
Annotation: Visual intuition for what a network computes, how weights and biases shape activations, and how gradient descent and backpropagation work. Best watched alongside Lessons 1–2; formulas are stated more loosely than in the course, so use the lesson text for precise definitions.

**17. TensorFlow.** *TensorFlow Playground.* https://playground.tensorflow.org/. Accessed 2026-12-30.
Annotation: An interactive browser tool for experimenting with features, hidden layers, activations, learning rate, and the two-moons-like datasets. Good for building intuition about underfitting and overfitting; it is not a required dependency of the module.

**18. scikit-learn.** *`sklearn.datasets.make_moons`* (scikit-learn documentation). https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html. Accessed 2026-12-30.
Annotation: Documentation for the standard two-moons synthetic dataset. Week 4 implements an equivalent generator in pure NumPy (`demos/week04_support.py`) so the module needs no scikit-learn dependency; this page is the reference for the dataset's definition and noise parameter.

**19. scikit-learn.** *Metrics and scoring: quantifying the quality of predictions.* https://scikit-learn.org/stable/modules/model_evaluation.html. Accessed 2026-12-30.
Annotation: Definitions and formulas for accuracy, precision, recall, confusion matrices, and regression metrics such as MSE. Demo 2 computes the classification metrics by hand in NumPy; this page is the reference for the conventions.

## (c) Original papers and foundational sources

**20. Rumelhart, D. E., Hinton, G. E., & Williams, R. J.** *Learning representations by back-propagating errors* (1986). *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0. Accessed 2026-12-30.
Annotation: The classic paper that popularised backpropagation for multilayer networks. Historical anchor for the chain-rule algorithm implemented in Demo 2; note that the idea has earlier precursors (for example, Linnainmaa and Werbos).

**21. Glorot, X., & Bengio, Y.** *Understanding the difficulty of training deep feedforward neural networks* (2010). *Proceedings of AISTATS*, PMLR 9, 249–256. https://proceedings.mlr.press/v9/glorot10a.html. Accessed 2026-12-30.
Annotation: The source of the Glorot/Xavier initialisation used (with a `sqrt(2 / (n_in + n_out))` variant) in Demo 2 and the assignment. Explains why naive initialisation slows or destabilises deep sigmoid networks.

**22. Nair, V., & Hinton, G. E.** *Rectified Linear Units Improve Restricted Boltzmann Machines* (2010). *Proceedings of ICML*. https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf. Accessed 2026-12-30.
Annotation: A key paper popularising ReLU in neural networks. Background for Lesson 1 Section 5.3 and the activation comparison slide; the course's ReLU derivative follows directly from `max(0, z)`.

**23. He, K., Zhang, X., Ren, S., & Sun, J.** *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* (2015). arXiv:1502.01852. https://arxiv.org/abs/1502.01852. Accessed 2026-12-30.
Annotation: Introduces PReLU and the He initialisation for ReLU networks. Optional deeper reading after the course's Glorot-style initialisation; not required for the NumPy demo.

**24. LeCun, Y., Bengio, Y., & Hinton, G.** *Deep learning* (2015). *Nature*, 521, 436–444. https://www.nature.com/articles/nature14539. Accessed 2026-12-30.
Annotation: A concise review of representation learning and deep networks, including backpropagation and the role of non-linearities. Good big-picture reading at the end of Week 4 before moving to PyTorch and CNNs.

**25. Kingma, D. P., & Ba, J.** *Adam: A Method for Stochastic Optimization* (2014). arXiv:1412.6980. https://arxiv.org/abs/1412.6980. Accessed 2026-12-30.
Annotation: The Adam optimizer, which adapts per-parameter step sizes. Not used in Week 4 (the demo deliberately uses plain gradient descent), but useful context for Week 5's `torch.optim.Adam`.

**26. Ruder, S.** *An overview of gradient descent optimization algorithms* (2016). arXiv:1609.04747. https://arxiv.org/abs/1609.04747. Accessed 2026-12-30.
Annotation: A survey of gradient-descent variants (momentum, AdaGrad, RMSProp, Adam). Optional reading after the learning-rate comparison, explaining why plain SGD can be sensitive to the learning rate.

## (d) Optional further reading

**27. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R.** *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (2014). *JMLR*, 15, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html. Accessed 2026-12-30.
Annotation: Regularisation by randomly dropping units during training. Not covered in Week 4, but relevant to the overfitting discussion in the case study and the Week 6 CNN.

> **Citation note.** Accessed dates are 2026-12-30 for all entries. Where a page follows the latest release rather than the installed version, verify behaviour against the installed NumPy 1.26.4 or Matplotlib 3.10.9 before relying on a detail. The illustrative case study in `examples/real-world-case-study.md` lists its own domain sources (Esposito et al., 2016; Taştan, 2025; Ali et al., 2024; U.S. EPA Air Sensor Toolbox and performance targets) plus Rumelhart et al. (1986), which also appears here.
