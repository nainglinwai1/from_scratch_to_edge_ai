# Week 5 References — Deep Learning with PyTorch

This list supports the Week 5 module: tensors, autograd, `nn.Module`, data
loading, loss and optimizer, the training and evaluation loops, checkpointing,
and single-image inference. The module is verified on Python 3.12, PyTorch 2.13.0,
torchvision 0.28.0, and NumPy 1.26.4. Use the pinned PyTorch 2.13 and torchvision
0.28 API pages when you need exact signatures or defaults; tutorial pages are not
version-pinned, so when a live page and the installed package disagree, the
versioned API page or the installed function signature is authoritative. Every
URL below was opened and checked on 2026-12-30.

## (a) PyTorch tutorials and API documentation

**1. PyTorch.** *Tensors* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html.
Accessed 2026-12-30.
Annotation: Beginner walkthrough of tensor creation, attributes, indexing,
reshaping, and NumPy conversion. The Week 5 Session 1 sequence (creation, dtype,
device, indexing, reshape, bridge) follows the same order and extends it with
broadcasting and autograd.

**2. PyTorch.** *torch.Tensor* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/tensors.html.
Accessed 2026-12-30.
Annotation: Complete API reference for tensor constructors, factories, memory
layout, `view`/`reshape` semantics, and device movement. Use it to confirm the
difference between `view` (requires compatible strides) and `reshape` (copies when
needed), and the dtype defaults used in Demo 1.

**3. PyTorch.** *Autograd tutorial* (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html.
Accessed 2026-12-30.
Annotation: Explains `requires_grad`, computational graphs, `backward()`, and
gradient accumulation with small examples. It is the basis for the Session 1
scalar, chain-rule, and vector gradient examples and the linear-regression
gradient check.

**4. PyTorch.** *torch.autograd* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/autograd.html.
Accessed 2026-12-30.
Annotation: API reference for `backward()`, `torch.no_grad()`, `.detach()`,
`.grad`, and leaf tensors. Use this page when checking why gradients accumulate
and how `no_grad` and `detach` differ.

**5. PyTorch.** *Build the Neural Network* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html.
Accessed 2026-12-30.
Annotation: Introduces `nn.Module`, layer registration, `forward`, and
`nn.Sequential`. The Session 1 `TinyNet` and `MNISTMLP` examples follow the same
pattern: layers as attributes in `__init__`, computation in `forward`, and
`model(x)` rather than `model.forward(x)`.

**6. PyTorch.** *torch.nn.Module* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/generated/torch.nn.Module.html.
Accessed 2026-12-30.
Annotation: Reference for `__init__`, `forward`, `parameters()`,
`named_parameters()`, `state_dict()`, `load_state_dict()`, `train()`, `eval()`,
and forward hooks. Exercise 2 uses forward hooks to trace shapes; Session 2 uses
`state_dict` for checkpoints and `eval()` for inference.

**7. PyTorch.** *Datasets & DataLoaders* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html.
Accessed 2026-12-30.
Annotation: Explains the `Dataset` interface (`__len__`, `__getitem__`),
`DataLoader`, batching, and shuffling. It supports Session 2's MNIST pipeline and
the assignment's data-loader requirements; pair it with the `torch.utils.data`
reference for exact `DataLoader` arguments.

**8. PyTorch.** *torch.utils.data* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/data.html.
Accessed 2026-12-30.
Annotation: Reference for `DataLoader` (`batch_size`, `shuffle`, `drop_last`,
`num_workers`, `generator`) and samplers. Use it to confirm that batch counts are
`ceil(N / batch_size)` when `drop_last=False` and that passing a seeded generator
makes the shuffle order reproducible.

**9. PyTorch.** *torch.nn.CrossEntropyLoss* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/generated/torch.nn.CrossEntropyLoss.html.
Accessed 2026-12-30.
Annotation: Defines the expected inputs: unscaled logits of shape `(N, C)` and
class indices of shape `(N,)` with dtype `torch.int64`; it combines log-softmax
and negative log-likelihood. This is why the model's `forward` returns logits and
why softmax appears only at inference.

**10. PyTorch.** *torch.optim* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/optim.html.
Accessed 2026-12-30.
Annotation: Reference for optimizers, `zero_grad()`, `step()`, `param_groups`, and
state dictionaries. Read it alongside the Adam page
(https://docs.pytorch.org/docs/2.13/generated/torch.optim.Adam.html, accessed
2026-12-30) to confirm default learning-rate behavior and what
`optimizer.state_dict()` stores for resuming training.

**11. PyTorch.** *Optimizing Model Parameters* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html.
Accessed 2026-12-30.
Annotation: Walks through a complete training and evaluation loop (dataset,
dataloader, model, loss, optimizer, train/test loops). It mirrors the five-step
loop and evaluation structure used in Demo 2, including the `model.train()` /
`model.eval()` pattern and the use of `torch.no_grad()` during evaluation.

**12. PyTorch.** *Save and Load the Model* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html.
Accessed 2026-12-30.
Annotation: Shows saving and loading `state_dict` objects and the need to
reconstruct the model class before `load_state_dict`. It is the main source for
Session 2's checkpoint section and the assignment's checkpoint requirements.

**13. PyTorch.** *Serialization semantics* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/notes/serialization.html.
Accessed 2026-12-30.
Annotation: Explains `torch.save`/`torch.load`, `map_location`, and the
`weights_only` security model. Because PyTorch changed the default of
`weights_only` to `True`, our checkpoints store only tensors and simple Python
types and load explicitly with `weights_only=True`.

**14. PyTorch.** *Reproducibility* (PyTorch 2.13 documentation, 2026).
https://docs.pytorch.org/docs/2.13/notes/randomness.html.
Accessed 2026-12-30.
Annotation: Describes seeding and sources of nondeterminism across CPU and GPU.
The module seeds Python, NumPy, PyTorch, and CUDA, gives `DataLoader`s private
seeded generators, and reports the small GPU/CPU accuracy difference on MNIST
(97.07% vs 97.08%) as expected floating-point variation.

**15. PyTorch.** *What is torch.nn really?* tutorial (PyTorch Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/nn_tutorial.html.
Accessed 2026-12-30.
Annotation: Optional deeper reading that builds a classifier step by step from
plain tensors up to `nn.Module` and `optim`. Useful for students who want to see
how `nn.Linear`, `Sequential`, and the optimizer replace manual parameter updates.

## (b) torchvision and datasets

**16. torchvision.** *Datasets* (torchvision 0.28 documentation, 2026).
https://docs.pytorch.org/vision/0.28/datasets.html.
Accessed 2026-12-30.
Annotation: Index of built-in datasets, including MNIST and Fashion-MNIST, with
their `train`/`test` splits and constructor arguments. Confirms the dataset API
used by the demos and the assignment.

**17. torchvision.** *Transforms* (torchvision 0.28 documentation, 2026).
https://docs.pytorch.org/vision/0.28/transforms.html.
Accessed 2026-12-30.
Annotation: Reference for `Compose`, `ToTensor()` (scales to `[0, 1]`, HWC to
CHW), and `Normalize(mean, std)` (per-channel standardization). It explains the
exact order used in `transforms.Compose([ToTensor(), Normalize(...)])`.

**18. torchvision.** *torchvision.datasets.MNIST* (torchvision 0.28
documentation, 2026).
https://docs.pytorch.org/vision/0.28/generated/torchvision.datasets.MNIST.html.
Accessed 2026-12-30.
Annotation: MNIST constructor and dataset details (60,000 training, 10,000 test,
28×28 grayscale, 10 classes, PIL image input before transforms). Used by both
demos and Exercise 3.

**19. LeCun, Y., Cortes, C., & Burges, C. J. C.** *The MNIST Database of
Handwritten Digits* (2026).
http://yann.lecun.com/exdb/mnist/.
Accessed 2026-12-30.
Annotation: Primary dataset page: 60,000 training and 10,000 test images, 28×28
grayscale digits 0–9, with the original NIST-derived split. The page is available
over HTTP; the HTTPS endpoint did not respond when checked on 2026-12-30.

**20. Xiao, H., Rasul, K., & Vollgraf, R.** *Fashion-MNIST: a Novel Image Dataset
for Benchmarking Machine Learning Algorithms* (GitHub repository, 2026).
https://github.com/zalandoresearch/fashion-mnist.
Accessed 2026-12-30.
Annotation: Dataset repository for Fashion-MNIST (60,000 train / 10,000 test,
28×28 grayscale, 10 clothing classes). It is the alternative dataset for the Week 5
assignment; the repository documents the class names and the intended
drop-in replacement for MNIST.

## (c) Metrics, NumPy, and background

**21. scikit-learn.** *sklearn.metrics.confusion_matrix* (2026).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html.
Accessed 2026-12-30.
Annotation: Defines confusion-matrix layout (`y_true` rows, `y_pred` columns) and
options for normalizing by true or predicted totals. Used as the convention check
for the module's 10×10 matrix, per-class accuracy, and accuracy-from-trace
arithmetic.

**22. NumPy.** *Broadcasting* (NumPy documentation, 2026).
https://numpy.org/doc/stable/user/basics.broadcasting.html.
Accessed 2026-12-30.
Annotation: The canonical explanation of right-aligned broadcasting rules
(dimensions equal or one). PyTorch tensors follow the same rules, so the worked
shape examples in Session 1 and Exercise 1 can be checked against this page.

**23. 3Blue1Brown.** *Neural Networks* video series (2026).
https://www.3blue1brown.com/topics/neural-networks.
Accessed 2026-12-30.
Annotation: Visual explanations of neurons, layers, gradient descent, and
backpropagation. Useful optional review for students who want intuition to pair
with the Week 4 NumPy implementation and Week 5 autograd examples; it is not an
API reference.

**24. PyTorch.** *Deep Learning with PyTorch: A 60 Minute Blitz* (PyTorch
Tutorials, 2026).
https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html.
Accessed 2026-12-30.
Annotation: End-to-end overview of tensors, autograd, `nn`, and a small training
loop. Good optional consolidation after Session 2; the module's Demo 1 and Demo 2
split the same ideas into a slower, verified sequence with MNIST.
