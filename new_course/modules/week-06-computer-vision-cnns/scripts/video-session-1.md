# Week 6 · Session 1 — Video recording script

## Seeing with numbers

| Field | Value |
|---|---|
| **Module** | Week 6 — Computer Vision & CNNs (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Seeing with numbers |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 25 slides (1–25, deck order) |
| **Slide deck source** | `modules/week-06-computer-vision-cnns/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-06-computer-vision-cnns/slides/export/session-1.html` · `.pptx` |
| **Recording assets** | Slides; seven diagrams in `slides/figures/`; `sample_image.jpg`; Demo 1 (`demos/week06_demo_1_images_and_convolution.ipynb`) for optional live checks |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + optional Demo 1 + pause-and-attempt checkpoint; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and once at the close):** “A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; annotate the five-step pipeline, the output grid, the output-size formula, and the parameter formulas. Never park the pointer over an equation while speaking.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“three thousand and seventy-two”, “one million five hundred seventy-three thousand three hundred seventy-six”); explicit units; pause at full stops and never talk over timed pauses.
- Define each acronym on first spoken use: CNN (convolutional neural network), RGB (red, green, blue), HWC/CHW/NCHW (height/width/channel/batch layouts), MLP (multilayer perceptron), ReLU (rectified linear unit), TOPS (trillion operations per second), NPU (neural processing unit), ONNX (Open Neural Network Exchange), INT8 (8-bit integer).
- Do not read slide text verbatim. Explain the “why”; use the worked arithmetic; paraphrase each table while pointing at its row.
- Canonical numbers: 666,538 parameters; 1,578,506-parameter MLP baseline; 1,573,376 first-layer weights; 896 / 18,496 / 73,856 convolution parameters; 3,072 inputs; 196,608 pixels; `padding=1`, `stride=2`, 3×3 → output size 32 on 64×64; 77 million weights at 224×224. Session 2 reports the executed test accuracy 77.66%; do not quote it as a result in Session 1.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration covers the core explanations, while timed pauses, live annotation, optional Demo 1 checks, the checkpoint, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:06 | 1–3 | Welcome, roadmap, and objectives | presenter camera + slide narration |
| 0:06–0:15 | 4–6 | What computer vision is, tasks, and applications | slide narration + short discussion |
| 0:15–0:30:30 | 7–11 | Images as numbers, layouts, normalization, pipeline | slide narration + live Demo 1 cues |
| 0:30:30–0:45 | 12–15 | Why MLPs fail, convolution, worked example, output-size formula | slide narration + board work + student prediction |
| 0:45–0:55 | — | Break | break |
| 0:55–1:14 | 16–20 | Convolution parameters, feature maps, pooling, architecture, CIFAR-10 CNN | slide narration + worked arithmetic |
| 1:14–1:33 | 21–23 | Checkpoint, answers, and common misconceptions | student activity + slide narration |
| 1:33–1:45 | 24–25 | Key takeaways, homework, and Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes and the session plan: roadmap 0:00–0:06; computer vision 0:06–0:15; images as tensors 0:15–0:30:30; MLPs and convolution 0:30:30–0:45; break 0:45–0:55; parameters to CIFAR-10 CNN 0:55–1:14; checkpoint, answers, and misconceptions 1:14–1:33; wrap-up 1:33–1:45. The checkpoint block gives students about five minutes of independent work (parts 1–3) before the answers. The spoken `[SAY]` lines total about 3,214 words (including the break announcement) — roughly 23 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, board work, student responses, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Seeing with numbers**

[ON SCREEN] Title slide, session line, Week 6 takeaway box.

[SAY] Welcome to Week 6: Computer Vision and Convolutional Neural Networks, or CNNs. For five weeks you have built Python, data analysis, classical machine learning, neural networks from scratch, and PyTorch. Today we answer a new question: how does a computer see? Here is the sentence that ties both sessions together. A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores. Let me say that again. A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores. In Session 1 we turn photographs into tensors and understand convolution. In Session 2 we train a 666,538-parameter CNN on CIFAR-10, evaluate it honestly, and inspect what it learned. No board is needed today.

[DO] Read the takeaway twice; cut to presenter camera for the welcome.

[TRANSITION] Let's place Week 6 in the road to the edge.

**[0:01:30–0:03:30] Slide 2 — Where we are: from pixels to an edge-ready classifier**

[ON SCREEN] Weeks 4-8 table; Week 6 highlighted; note that Session 2's checkpoint feeds Week 8.

[SAY] Place today in the course. Week 4 built a neural network in NumPy; Week 5 moved that into PyTorch and trained on MNIST. Week 6 keeps the PyTorch training loop but changes the input from 28 by 28 digits to 32 by 32 colour photographs, and changes the architecture to a CNN. Session 1 is the concepts and shape arithmetic. Session 2 trains the 666,538-parameter model. Week 7 asks why that model is a problem for a one-TOPS edge NPU — a neural processing unit rated at one trillion operations per second — and Week 8 exports the checkpoint to ONNX, the Open Neural Network Exchange format, and quantizes it to INT8, eight-bit integer weights. So the work this week becomes the raw material for the edge weeks.

[DO] Point to Week 4, Week 5, Week 6, then Week 7 and Week 8 in turn.

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:03:30–0:06] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1-LO4 bullets; agenda with break at 0:45 and checkpoint at 1:14.

[SAY] Our goals: represent images as tensors, explain why multilayer perceptrons, or MLPs, are inefficient, compute convolution shapes and parameter counts, and trace the full architecture. The agenda: six minutes roadmap, nine on computer vision, fifteen and a half on images as tensors, fourteen and a half on why MLPs fail and how convolution works. We break at 0:45 for ten minutes. After the break, nineteen minutes on convolution parameters, feature maps, pooling, and the CIFAR-10 CNN; nineteen minutes on a checkpoint and misconceptions; and twelve minutes to wrap up. Ask questions in the chat or in the room; stop me when a shape surprises you.

[DO] Walk the objectives, then the agenda; hold on the break time and the checkpoint time.

[TRANSITION] First, what does computer vision actually do?

**[0:06–0:08:30] Slide 4 — What is computer vision?**

[ON SCREEN] Definition; image processing vs computer vision; overview diagram.

[SAY] Computer vision is the field that turns pixels into meaning: a label, a box, a mask, or a decision. Image processing is different: it transforms an image and returns another image. Blurring a photo is image processing; deciding the photo contains an airplane is computer vision. Deep learning changes how we build the interpretation: instead of hand-coding edges and textures, we give a network labelled examples and it learns the mapping. The diagram shows the four-step pipeline every vision system shares: capture an image, read the numbers, learn or extract features, and output a prediction. The middle row previews classification, detection, and segmentation. Today and in Session 2 we implement the pipeline for image classification.

[DO] Point along the four pipeline boxes, then the three task cards in the middle row.

[TRANSITION] The four-step pipeline produces different outputs depending on the task.

**[0:08:30–0:11:30] Slide 5 — The main vision tasks**

[ON SCREEN] Six-row task table; CIFAR-10 highlighted as classification.

[SAY] Six task families cover most vision work. Classification returns one label for the whole image; CIFAR-10 is classification with ten classes. Object detection returns bounding boxes plus labels. Semantic segmentation returns one class per pixel; instance segmentation also separates individual objects. OCR returns characters or structured text, and face recognition maps a face to an identity or embedding. The task decides the output shape, the loss, and the evaluation metric. When someone says computer vision, ask first: what exactly is the output? For the rest of this week the answer is simple: one of ten class labels per image.

[DO] Point to classification, detection, and segmentation rows; ask for the output format of each.

[TRANSITION] Where do these tasks show up in real systems, and why did deep learning change them?

**[0:11:30–0:15] Slide 6 — Applications, and why deep learning changed vision**

[ON SCREEN] Six application rows; learned-hierarchy bullet; note on asymmetric error costs.

[SAY] In every application the model is part of a larger system. A medical screening model may prioritize images for a radiologist, but the cost of a false positive and a false negative are asymmetric; a missed tumour is usually worse than a false alarm. In industrial inspection, a false reject wastes material while a missed defect reaches a customer. Earlier vision systems depended on features that engineers crafted problem by problem. A CNN learns features from data in a hierarchy: early layers pick up edges and colour boundaries, middle layers combine them into textures and parts, deeper layers represent objects. That is why one architecture can be reused across crops, circuits, and road scenes, provided it is trained or adapted with suitable data.

[DO] Ask students to weigh a false alarm against a missed case in medical screening; take one or two answers.

[TRANSITION] Now let's look at what the model actually receives: numbers.

**[0:15–0:18] Slide 7 — An image is a grid of numbers**

[ON SCREEN] Sample image on the right; shape, dtype, and pixel-value bullets.

[SAY] This is the image we use throughout the module: a 256 by 256 airplane photograph, upscaled from a CIFAR-10 test image. To a person it is an airplane; to a computer it is an array. Pillow says the size is 256 by 256, width first. NumPy says the shape is 256, 256, 3: height, width, channels. That is 196,608 numbers. If you index row 105, column 170 you get three values, 75, 145, 231: red, green, and blue intensities, or RGB, for a light blue. Print shape, dtype, minimum and maximum before you blame the model. Most vision bugs are plumbing bugs. The same values can be laid out height-width-channel or channel-height-width; we will see why PyTorch prefers the second.

[DO] Point to the pixel values; optionally run Demo 1 cell 4 to show the array shape and the 16x16 patch.

[TRANSITION] Colour is only one of the choices we make before the tensor reaches the network.

**[0:18–0:21] Slide 8 — Colour, grayscale, resize, and crop**

[ON SCREEN] Three operation bullets; code example for grayscale, resize, crop; output shapes in comments.

[SAY] Three transformations you will use constantly. Grayscale drops the channel axis: 256 by 256 by 3 becomes 256 by 256. It is smaller, but it throws away colour; a red and a green traffic light can have similar brightness. Resize changes the grid; a classifier needs consistent input dimensions, so CIFAR-10 uses 32 by 32. Here a 256 by 256 image resized to width 128 and height 96 has array shape 96, 128, 3. Notice Pillow's size order is width then height, while the array is height then width. Crop takes two corners: left, upper, right, lower. Our crop from 40, 32 to 216, 208 gives 176 by 176. Augmentation uses random crops so the model does not depend on exact object position.

[DO] Point to the resize tuple versus the array shape; trace the crop coordinates on the sample image.

[TRANSITION] Now we have a resized image; PyTorch wants a different axis order and a batch.

**[0:21–0:24] Slide 9 — HWC, CHW, and NCHW**

[ON SCREEN] Three layout bullets; transpose/unsqueeze code; image tensor representation diagram.

[SAY] NumPy, Pillow, and Matplotlib store an image as height, width, channels. PyTorch convolution layers want channels, height, width, with each channel as a complete grid. HWC to CHW is an axis permutation, not a flattening: the values do not change, only their order. NumPy uses transpose; PyTorch uses permute. transforms.ToTensor does this for you. Then add the batch axis with unsqueeze zero. Conv2d expects four dimensions — batch, channels, height, and width, or NCHW — even when you classify one image. Forgetting the batch dimension produces an expected four-dimensional input error, and it is the most common mistake in this module. Look at the diagram: a 4 by 4 RGB image is three 4 by 4 grids, HWC is 4, 4, 3, CHW is 3, 4, 4, and a batch is N, 3, 4, 4.

[DO] Point to the three channel grids, then to the HWC, CHW, NCHW boxes. Ask: "What shape does one image need for Conv2d?" 

[TRANSITION] The next choices are scale and offset: normalization.

**[0:24–0:27:30] Slide 10 — Normalization: fixed statistics, used everywhere**

[ON SCREEN] Two-step normalization code block; CIFAR-10 mean/std; range and leakage bullets.

[SAY] Normalization happens in two steps. ToTensor converts eight-bit pixels to float in zero to one and moves channels first. Normalize subtracts a channel mean and divides by a channel standard deviation. For CIFAR-10 the standard training statistics are mean 0.4914, 0.4822, 0.4465 and standard deviation 0.2470, 0.2435, 0.2616. They are constants of the dataset, not statistics of each image. That is why the normalized sample image ranges from about minus 1.99 to plus 2.12; it is not a zero-to-one rescale. The same constants must be used at inference, and they must never be estimated from the test set, because that leaks the evaluation data. When you plot a normalized image you must undo the transform first, otherwise it looks wrong.

[DO] Ask: "What happens if training uses one mean and inference uses another?" Let students answer before revealing "silent accuracy drop".

[TRANSITION] Put the whole preprocessing pipeline together.

**[0:27:30–0:30:30] Slide 11 — The image pipeline: five steps and common slips**

[ON SCREEN] Five-step pipeline code; five-row common-slips table.

[SAY] Memorise this five-step pipeline. Open and convert to RGB. Resize to the model's input size. ToTensor converts to float and channels first. Normalize with training statistics. Add a batch axis and move to the device. The table lists the slips we see every term. Forgetting unsqueeze is the most common: Conv2d always wants four dimensions, NCHW, even when N is one. Using different normalization at inference is the most dangerous because nothing crashes; accuracy just drops. The habit that saves you: print shape, dtype, minimum, maximum, and device for every input before you blame the model. In practice, most vision failures start in the data pipeline long before they reach the model.

[DO] Ask students to recall the five steps with the code covered; then reveal each line.

[TRANSITION] We have a normalized NCHW batch. Why not feed it straight into a fully connected network?

**[0:30:30–0:35] Slide 12 — Why plain MLPs are inefficient for images**

[ON SCREEN] Parameter arithmetic bullets; MLP vs CNN diagram.

[SAY] A fully connected network can classify images, but look at the cost. Flatten 3 by 32 by 32 and you have 3,072 inputs. One hidden layer of 512 neurons needs 3,072 times 512 plus 512 weights, which is 1,573,376 parameters in the first layer alone. Adding the output layer gives 1,578,506. At 224 by 224 the first layer alone would have about 77 million weights. The deeper problem is conceptual: flattening destroys the two-dimensional neighbourhood. Pixels that were next to each other become unrelated vector positions. CNNs build in three assumptions: locality, each neuron sees a small patch; weight sharing, one filter is reused everywhere; and hierarchy, simple patterns combine into objects. These inductive biases make learning from images efficient.

[DO] Write `3,072 × 512 + 512 = 1,573,376` on the board; ask students to predict the 224×224 number.

[TRANSITION] The core operation that implements locality and weight sharing is convolution.

**[0:35–0:38] Slide 13 — Convolution: a small filter slides across the image**

[ON SCREEN] Three bullets; convolution operation diagram with the 5x5 input, 3x3 filter, 3x3 output.

[SAY] A convolution filter is a small grid of weights, typically 3 by 3. Place it over a patch of the image, multiply each weight by the corresponding value, add all the products, and write the sum into the feature map. Move the filter one step at a time across the image. With a 5 by 5 input and a 3 by 3 filter at stride one and no padding, you get a 3 by 3 feature map. The shown filter puts positive weight on the left column and negative weight on the right, so it responds to vertical edges. In a real CNN those nine numbers are learned by backpropagation, not chosen by a human. One filter produces one feature map; a layer with thirty-two filters produces thirty-two feature maps. And a technical note: PyTorch computes cross-correlation without flipping the kernel, but everyone calls it convolution; our arithmetic matches PyTorch.

[DO] Point to the orange patch and its output cell; trace the slide direction from left to right.

[TRANSITION] Let's compute one feature map by hand so the numbers are not a mystery.

**[0:38–0:41] Slide 14 — Worked example: one convolution by hand**

[ON SCREEN] Output grid with centre cell highlighted; centre-patch arithmetic; heatmap figure.

[SAY] Let's work the centre output cell together. The patch is rows two to four and columns two to four: 1, 3, 1; 1, 0, 2; 2, 1, 3. Multiply by the filter 1, 0, minus 1 in each row. First row: 1 minus 1 is 0. Second row: 1 minus 2 is minus 1. Third row: 2 minus 3 is minus 1. Sum: minus 2. That matches the highlighted cell. If you slide the filter over all nine positions you get the 3 by 3 grid shown: row one all zeros; row two minus 2, minus 2, 3; row three 0, minus 3, 0. Try the top-left cell yourself: 1 times 1 plus 2 times 0 plus 0 times minus 1, and so on. It should be 0. This entire grid is exactly what F.conv2d returns for the same inputs.

[DO] Annotate the centre cell on the heatmap; give students 30 seconds to compute the top-left cell.

[TRANSITION] What changes when the filter jumps by two, or when the image border is padded?

**[0:41–0:45] Slide 15 — Stride, padding, and the output-size formula**

[ON SCREEN] Formula card; five-row worked table; padding and stride bullets.

[SAY] The output-size formula is the one formula you must know cold. Output equals floor of input plus two times padding minus kernel, divided by stride, plus one. Let's test it. A 32 by 32 input, 3 by 3 kernel, padding one, stride one: 32 plus 2 minus 3 is 31; divided by 1 is 31; plus 1 is 32. The size is preserved. Remove padding: 32 minus 3 is 29; plus 1 is 30. Keep padding and double stride: 31 divided by 2 floor is 15; plus 1 is 16. A 5 by 5 kernel with padding 2 and stride 1 also keeps 32. And a 64 by 64 input with padding 1 and stride 2 gives 32. Padding adds zeros so border pixels are seen as often as centre pixels; stride trades spatial resolution for fewer computations. The same formula applies to height and width.

[DO] Work each row on the board; ask students to predict the 64×64 result before revealing it.

[TRANSITION] We take a ten-minute break. When we return, we count parameters and assemble the full CNN.

---

[BREAK — 10 minutes]

*Timestamps: 0:45–0:55. Resume recording at 0:55.*

[ON SCREEN] Break title card with the resume time 0:55 and the Session 2 preview.

[SAY] We take a ten-minute break. When we return, we count convolution parameters, look at pooling, and assemble the full CIFAR-10 CNN.

[DO] Stop recording or hold on the break card; do not narrate over the break. Resume recording at 0:55.

---

**[0:55–0:58:30] Slide 16 — Counting convolution parameters**

[ON SCREEN] Parameter formula and weight/bias shapes; three-row table; weight-sharing comparison.

[SAY] For a convolution, each output channel owns one Cin by k by k weight tensor and one bias. So the parameter count is Cout times Cin times k times k, plus Cout. Check the first layer: 32 output channels, 3 input channels, 3 by 3 kernel. 32 times 3 times 9 is 864, plus 32 biases is 896. That is the whole first layer, compared with 1,573,376 parameters for the MLP's first layer. Why so small? The same 3 by 3 filter is reused at every position, so the parameter count does not depend on image width or height. Now predict the second example, 32 inputs to 64 outputs with a 3 by 3 kernel: 64 times 32 times 9 plus 64 is 18,496. More output channels means more filters and more feature maps.

[DO] Write the formula; ask students to compute 32→64 and 64→128 before revealing the table.

[TRANSITION] With many filters we have many feature maps. What do they represent?

**[0:58:30–1:02:00] Slide 17 — Feature maps, receptive fields, and hierarchy**

[ON SCREEN] Feature-map and receptive-field bullets; early vs deep feature-map diagram.

[SAY] A feature map is a two-dimensional activation grid for one filter. A high value means that filter's pattern matched strongly at that location; it does not mean the model is ninety percent confident in a class. The receptive field is the region of the input that can affect one activation. Two 3 by 3 convolutions cover a 5 by 5 region; three cover 7 by 7; pooling enlarges it further. That is why depth matters: a deep layer gathers evidence across a wide region even though no single unit views the whole image. Look at the figure. Early maps are 32 by 32 and respond to local edges and colour boundaries. Deep maps are 8 by 8: lower resolution, more channels, larger receptive fields, and more abstract combinations. Treat these visualisations as diagnostic evidence, not proof of why the model predicted something.

[DO] Point to one early map and one deep map; ask which preserves location and which has more channels.

[TRANSITION] Pooling is the other way we shrink spatial size and widen the receptive field.

**[1:02:00–1:05:30] Slide 18 — Pooling: smaller maps, no parameters**

[ON SCREEN] Pooling bullets; max-pooling diagram with 4x4 input, 2x2 max and average outputs.

[SAY] Pooling reduces the spatial size of a feature map. In a 2 by 2 window with stride 2, max pooling keeps the largest value; average pooling keeps the mean. For this 4 by 4 input, the top-left quadrant 1, 3, 5, 6 has maximum 6 and average 3.75. The other quadrants give 4, 4, 8 for max and 1.75, 1.75, 5.75 for average. How many parameters does pooling learn? Zero. It is a fixed reduction, not a layer with weights. Pooling cuts computation and memory, gives later layers a larger effective receptive field, and adds a little tolerance to shifts. The cost is precise location. Heavy pooling can hurt detection and segmentation, where you need to know exactly where something is.

[DO] Cover the outputs and ask students to compute the top-left quadrant for both max and average; reveal after.

[TRANSITION] Now we have the ingredients: convolution, activation, pooling, and a classifier.

**[1:05:30–1:09:30] Slide 19 — From feature maps to class scores**

[ON SCREEN] Six-row stage table; architecture diagram.

[SAY] A CNN classifier has two parts. The feature extractor alternates convolution, ReLU — a rectified linear unit, max of zero and x — and pooling. That non-linearity lets stacked layers learn complex boundaries. Pooling shrinks the spatial size. Then Flatten unrolls the remaining channels, height, and width into one vector: 128 times 4 times 4 is 2,048 values. The classification head maps that vector to class scores through a dense layer of 256 units, ReLU, dropout during training, and a final linear layer of 10 outputs. Those 10 outputs are logits, raw scores. Softmax turns them into probabilities for a human. Pass raw logits to CrossEntropyLoss, which performs log-softmax itself; adding softmax beforehand is a bug. The diagram shows the whole network with 666,538 trainable parameters.

[DO] Point to feature extraction vs classification head; ask why softmax is not before CrossEntropyLoss.

[TRANSITION] Let's trace the exact shapes and parameter counts of this model.

**[1:09:30–1:14:00] Slide 20 — The CIFAR-10 CNN: shapes and 666,538 parameters**

[ON SCREEN] Full layer table with output shapes and parameter counts; total 666,538.

[SAY] Let's trace the model layer by layer. Input is 3 by 32 by 32. Each convolution with padding one keeps the spatial size. The first two produce 32 channels; max pool halves to 16 by 16. The next two produce 64 channels; max pool halves to 8 by 8. The last convolution produces 128 channels; max pool halves to 4 by 4. Flatten gives 128 times 4 times 4, which is 2,048. The first linear layer maps 2,048 to 256, and the last maps 256 to 10 logits. Add the parameters: 896, 9,248, 18,496, 36,928, 73,856, 524,544, and 2,570. The total is 666,538. Notice where most of them live: the classifier holds 527,114, about seventy-nine percent. The convolutions are parameter-efficient because filters are shared. In Session 2 we will train exactly this network from scratch.

[DO] Point along the table; ask: "Where do most of the parameters live?" Reveal 527,114 (79.1%) in the classifier.

[TRANSITION] It is your turn. Try a short checkpoint on paper.

**[1:14:00–1:19:00] Slide 21 — Checkpoint: shapes, parameters, and pooling**

[ON SCREEN] Four checkpoint questions; no answers yet.

[SAY] Time to check your understanding. Part one: a 64 by 64 grayscale image goes through two different convolutions. Give the output size for each. Part two: count the parameters in a 3 by 3 convolution with 32 input and 64 output channels, including bias. Part three: max-pool and average-pool the 4 by 4 matrix shown with 2 by 2 windows and stride 2; also say how many parameters pooling learns. Part four: explain in one sentence why padding one with a 3 by 3 kernel keeps a 32 by 32 image at 32 by 32. Work on paper, show the substitution, and don't just write the answer. You have about five minutes.

[DO] Start a five-minute timer; pause the recording. Circulate and note common errors.

[PAUSE 3 minutes — students work individually on parts 1-3.]

[TRANSITION] Let's check the answers together.

**[1:19:00–1:23:30] Slide 22 — Checkpoint: answers**

[ON SCREEN] Answers for parts 1-4 with full substitutions.

[SAY] Let's check. Part one a: 64 plus 2 minus 3 is 63; divided by 2 is 31.5, floor is 31; plus 1 is 32. So 32 by 32. Part one b: 64 minus 5 is 59; divided by 1 is 59; plus 1 is 60. So 60 by 60. Part two: 64 times 32 times 3 times 3 is 18,432; plus 64 biases is 18,496. Part three: max pooling gives 6, 4, 4, 8; average pooling gives 3.75, 1.75, 1.75, 5.75; and pooling learns zero parameters. Part four: padding one adds two to the input size, 34, so 34 minus 3, divided by 1, plus 1 equals 32. It preserves the spatial size and keeps border pixels visible to the filters. If you missed one, note which formula step slipped; that is the one to practise in Exercise 1.

[DO] Reveal answers one part at a time; ask a student to explain part 4 in their own words.

[REVEAL] answers for parts 1-4 one by one.

[TRANSITION] Before we summarise, let's clear up the misconceptions that cause the most trouble.

**[1:23:30–1:33:00] Slide 23 — Common misconceptions**

[ON SCREEN] Six-row myths vs reality table.

[SAY] Let's address six myths. One: a CNN is not just an MLP with extra layers; it constrains connectivity through local patches, shared weights, and hierarchy, which is why our model needs 666,538 parameters instead of a million and a half in the first layer alone. Two: the architecture is designed, but the filter values are learned. Early filters often resemble edges, yet that is an emergent result, not something we wrote. Three: pooling has no learnable parameters; it is a fixed reduction. Four: a feature map is one filter's activation, not a class localisation map and not a probability. Five: CrossEntropyLoss expects raw logits, not softmax probabilities. Six: more pooling is not always better; it discards location and hurts detection and segmentation. If you can explain why each myth is wrong, you understand the architecture.

[DO] Call on students; pause after each myth; reveal the reality after their attempt.

[REVEAL] each row after students respond.

[TRANSITION] Let's collect the key ideas for the session.

**[1:33:00–1:38:30] Slide 24 — Key takeaways**

[ON SCREEN] Six takeaway bullets; Week 6 takeaway box.

[SAY] Let's collect the session. Images are tensors: HWC in NumPy, NCHW in PyTorch, normalized with fixed training statistics. CNNs fit images because locality, weight sharing, and hierarchy match the structure of images, while flattening destroys it. The output-size formula and the parameter formula are the two calculations to carry forward. Pooling shrinks maps with zero parameters and loses exact location. The architecture is a feature extractor followed by a dense head, 666,538 parameters in our model. And the habit: predict shapes before you run code, and inspect shape, dtype, range, and device. Here is our takeaway again. A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores. In Session 2 we train this model and see how well it really does.

[DO] Read the takeaway slowly; ask students to say it with you.

[TRANSITION] Here is your homework and what Session 2 will do.

**[1:38:30–1:45:00] Slide 25 — Homework and next session**

[ON SCREEN] Two exercises, setup check, readings; Session 2 preview pipeline.

[SAY] Before Session 2, complete two short exercises. Exercise 1, about twenty minutes, practises the output-size formula, a convolution by hand, pooling, and the layer parameter table. Exercise 2, about twenty-five minutes, asks you to build a small CNN, trace every shape, and compare its parameter count with an MLP baseline. Also install the requirements and verify that PyTorch and torchvision import in the coursevenv kernel; a broken kernel costs lab time. Read the CS231n CNN notes and the PyTorch CIFAR-10 tutorial; links are in references. In Session 2 we load CIFAR-10, split 45,000 train, 5,000 validation, and 10,000 test, train the 666,538-parameter network for eight epochs, and evaluate it with a confusion matrix and error analysis. We will visualise filters and feature maps, save and reload the model, run inference on the held-out airplane image, and confirm the checkpoint is ready for Week 8. See you then.

[DO] Point to the exercises and readings; end on the Session 2 preview; cut to end card.

[TRANSITION] End of Session 1.

