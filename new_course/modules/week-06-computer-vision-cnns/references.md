# Week 6 References — Computer Vision & CNNs

This list supports the Week 6 module and the Week 7–8 bridge to the LicheeRV Nano. Use section (a) for exact API names and behavior on the verified stack (PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4, scikit-learn 1.9.0); section (b) for datasets, evaluation metrics, and inspection benchmarks; section (c) for the CNN papers behind the architecture; section (d) for the edge hardware path that begins in Week 7; and section (e) for optional depth. Every URL below was opened and checked on 2026-12-30. Documentation sites follow the latest release, so when a live page and the installed package disagree, the installed function signature is authoritative.

## (a) Official PyTorch and torchvision documentation

**1. PyTorch.** *Training a Classifier* (CIFAR-10 tutorial, 2026). https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html. Accessed 2026-12-30.
Annotation: The official end-to-end CIFAR-10 walkthrough: dataset download, transforms, a small CNN, loss and optimizer, training, and accuracy on 10,000 test images. Week 6 uses a larger from-scratch CNN and a validation split, but this is the canonical API reference for the workflow.

**2. torchvision.** *CIFAR10* (torchvision 0.28 documentation, 2026). https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html. Accessed 2026-12-30.
Annotation: Documents the `CIFAR10` dataset class: 60,000 32×32 images, `train=True/False`, the `download` flag, the `classes` list, and the `targets` attribute used for the class-distribution table and reproducibility checks in Demo 2.

**3. PyTorch.** *torch.nn.Conv2d* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html. Accessed 2026-12-30.
Annotation: Reference for `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding`, `groups`, and bias. Confirms the weight shape `(out_channels, in_channels, kH, kW)`, bias shape `(out_channels,)`, and the formula behind the 896 / 9,248 / 18,496 / 36,928 / 73,856 layer counts.

**4. PyTorch.** *torch.nn.MaxPool2d* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html. Accessed 2026-12-30.
Annotation: Reference for `kernel_size`, `stride`, `padding`, and `ceil_mode`. Confirms that max pooling has no learnable parameters and that a 2×2 window with stride 2 halves height and width.

**5. torchvision.** *Transforms* (torchvision 0.28 documentation, 2026). https://docs.pytorch.org/vision/stable/transforms.html. Accessed 2026-12-30.
Annotation: Documents `ToTensor` (uint8 → float32 in [0, 1], HWC → CHW), `Normalize(mean, std)`, `Resize`, `RandomCrop`, and `RandomHorizontalFlip`. This is the source for the training vs evaluation transform difference in Session 2.

**6. PyTorch.** *Saving and Loading Models* (PyTorch Tutorials, 2026). https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html. Accessed 2026-12-30.
Annotation: Explains `state_dict`, saving and loading checkpoints, and saving metadata alongside weights. Supports the Week 6 checkpoint design (weights plus class names, input shape, normalization, and accuracy) and the reload verification step.

**7. PyTorch.** *Reproducibility* (PyTorch 2.13 notes, 2026). https://docs.pytorch.org/docs/stable/notes/randomness.html. Accessed 2026-12-30.
Annotation: Covers seeding Python/NumPy/PyTorch, `cudnn.deterministic`, `cudnn.benchmark`, and DataLoader worker seeds. The demo seeds the split generator, loader generator, and workers; this page explains why bitwise reproducibility is still not guaranteed across hardware or library versions.

**8. PyTorch.** *torch.nn.CrossEntropyLoss* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html. Accessed 2026-12-30.
Annotation: Confirms that `CrossEntropyLoss` combines log-softmax and negative log-likelihood and expects raw logits of shape `(N, C)` plus class indices. This is why the model returns logits and softmax is applied only for inference.

**9. PyTorch.** *torch.nn.Module — register_forward_hook* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook. Accessed 2026-12-30.
Annotation: Reference for the per-module `register_forward_hook` method used in Demo 2 and Exercise 3 to capture early (`features[3]`) and deep (`features[11]`) feature maps. The returned handle's `remove()` method detaches the hook. The global `torch.nn.modules.module.register_module_forward_hook` is an alternative API; the module uses the per-module method.

**10. PyTorch.** *torch.save* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.save.html. Accessed 2026-12-30.
Annotation: Reference for serialization and the recommended pattern of saving a dictionary containing a `state_dict` and metadata. Pairs with `torch.load(..., weights_only=True)` for loading trusted checkpoints.

**11. PyTorch.** *torch.load* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/stable/generated/torch.load.html. Accessed 2026-12-30.
Annotation: Documents `map_location` and the `weights_only` security control. Week 6 stores only tensors and simple metadata so `weights_only=True` succeeds; the checkpoint deliberately avoids version objects and arbitrary Python classes.

## (b) Datasets, evaluation, and inspection benchmarks

**12. Krizhevsky, A.** *Learning Multiple Layers of Features from Tiny Images* (2009). https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf. Accessed 2026-12-30.
Annotation: The technical report that introduced CIFAR-10 and CIFAR-100. Cite it for the dataset (60,000 32×32 colour images, 10 classes, 50,000 train / 10,000 test) and for the design of the benchmark.

**13. Krizhevsky, A., Nair, V., & Hinton, G.** *The CIFAR-10 and CIFAR-100 Datasets* (dataset page, 2009/2026). https://www.cs.toronto.edu/~kriz/cifar.html. Accessed 2026-12-30.
Annotation: The official dataset page with download links, archive checksums, and the class list. It is the source of the archive size (~170 MB) and the official 50,000/10,000 split used by torchvision.

**14. scikit-learn developers.** *sklearn.metrics.confusion_matrix* (scikit-learn 1.9 documentation, 2026). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html. Accessed 2026-12-30.
Annotation: Defines the matrix layout used throughout the module: rows are true labels, columns are predicted labels, and the diagonal holds correct predictions. The `labels` argument controls class order when a class is absent from predictions.

**15. scikit-learn developers.** *sklearn.metrics.classification_report* (scikit-learn 1.9 documentation, 2026). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html. Accessed 2026-12-30.
Annotation: Documents per-class precision, recall, F1, support, and the macro/weighted averages used in Session 2. The `output_dict=True` form drives the per-class table and `metrics.json`; `zero_division=0` avoids warnings for missing predictions.

**16. scikit-learn developers.** *Metrics and scoring: quantifying the quality of predictions* (scikit-learn 1.9 user guide, 2026). https://scikit-learn.org/stable/modules/model_evaluation.html. Accessed 2026-12-30.
Annotation: Explains accuracy, precision, recall, F1, macro versus weighted averaging, and why accuracy can hide class-specific failures. Useful background for the confusion-matrix discussion and the assignment's error analysis.

**17. MVTec Software GmbH.** *MVTec Anomaly Detection Dataset (MVTec AD)* (2026). https://www.mvtec.com/company/research/datasets/mvtec-ad. Accessed 2026-12-30.
Annotation: A public benchmark for industrial visual inspection and anomaly detection, with defects such as scratches, dents, and missing parts. The Week 6 illustrative case study uses the inspection setting, not the dataset itself; this page shows what a real inspection benchmark contains.

**18. Stanford University.** *CS231n: Convolutional Neural Networks for Visual Recognition — Convolutional Neural Networks* (course notes, 2026). https://cs231n.github.io/convolutional-networks/. Accessed 2026-12-30.
Annotation: The clearest freely available explanation of convolution layers, receptive fields, stride, padding, parameter sharing, pooling, and the output-size formula. Used to cross-check the Session 1 arithmetic and the "stack of feature maps" mental model.

## (c) Foundational CNN papers

**19. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P.** *Gradient-Based Learning Applied to Document Recognition* (1998). https://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf. Accessed 2026-12-30.
Annotation: The LeNet-5 paper, the archetypal convolutional network for handwritten digit recognition. It establishes the alternating convolution/pooling/sub-sampling and dense-classifier structure that Week 6's model follows at a smaller scale and with modern building blocks (ReLU, dropout, Adam).

**20. Krizhevsky, A., Sutskever, I., & Hinton, G. E.** *ImageNet Classification with Deep Convolutional Neural Networks* (NeurIPS 2012). https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html. Accessed 2026-12-30.
Annotation: AlexNet, the result that made deep CNNs the default for image classification. Useful for the historical arc from hand-designed features to learned hierarchies; not a recipe for the Week 6 model (which is intentionally small and from scratch).

**21. Simonyan, K., & Zisserman, A.** *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2014). arXiv:1409.1556. https://arxiv.org/abs/1409.1556. Accessed 2026-12-30.
Annotation: VGG, which popularised the pattern of stacking small 3×3 convolutions in blocks and doubling channels after pooling. The Week 6 `CIFAR10CNN` is a compact VGG-style network: two 3×3 convolutions per block, then one, with max pooling between blocks.

**22. He, K., Zhang, X., Ren, S., & Sun, J.** *Deep Residual Learning for Image Recognition* (2015). arXiv:1512.03385. https://arxiv.org/abs/1512.03385. Accessed 2026-12-30.
Annotation: ResNet, which introduced residual connections to train much deeper networks. It is the natural next step after a small from-scratch CNN and a common pretrained backbone; Week 6 mentions transfer learning as an optional extension, not part of the main project.

**23. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C.** *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (2018). arXiv:1801.04381. https://arxiv.org/abs/1801.04381. Accessed 2026-12-30.
Annotation: A compact, efficient architecture designed for mobile and edge devices. It motivates the edge-AI question that Week 7 makes explicit: a network that is accurate on a benchmark must also fit memory, compute, and latency budgets.

## (d) Edge deployment context (Week 7–8 bridge)

**24. Sipeed.** *LicheeRV Nano* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Vendor documentation for the board used in Weeks 9–12: SG2002 with a 1 TOPS INT8 NPU, 2 Gbit (256 MiB, labelled "256 MB") DDR3 SiP, and a 1 GHz main core selectable between RISC-V C906 and Arm Cortex-A53. It also notes the beta PCB revision's 0.5 TOPS limit. Week 6's 666,538-parameter CNN is the model this board will eventually run.

**25. Sophgo.** *TPU-MLIR* (GitHub repository, 2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: The MLIR-based compiler for Sophgo TPUs, including the CV18xx/SG2002 path that emits `.cvimodel` files. Week 8 exports the CIFAR-10 checkpoint to ONNX; Week 9 compiles that ONNX graph with calibration to INT8 for the board.

## (e) Optional further reading

**26. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J.** *Dive into Deep Learning — Convolutional Neural Networks* (2026). https://d2l.ai/chapter_convolutional-neural-networks/index.html. Accessed 2026-12-30.
Annotation: An interactive textbook chapter covering convolution, padding, stride, channels, pooling, and LeNet with runnable code. A good second explanation if a student wants another worked view of the output-size formula.

**27. torchvision.** *torchvision.utils.make_grid* (torchvision 0.28 documentation, 2026). https://docs.pytorch.org/vision/stable/generated/torchvision.utils.make_grid.html. Accessed 2026-12-30.
Annotation: Reference for the filter-grid visualisation in Demo 2 (`nrow`, `padding`, `normalize`, `scale_each`). Explains why per-filter normalisation is needed to make 3×3 weight patterns visible.
