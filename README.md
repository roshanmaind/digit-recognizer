# Digit Recognizer

Handwritten digit recognition on the MNIST dataset using a feed-forward neural network written from scratch in C++ and CUDA. The network is fully connected, supports a configurable number of hidden layers, and is trained with mini-batch gradient descent. An OpenGL front end provides interactive single-image and drawing modes.

No machine-learning framework is used: the network, training loop, and CUDA kernels are implemented directly. cuBLAS is used only for matrix multiplication.

## Features

- Fully connected network with a configurable number of hidden layers and units
- Configurable epochs, batch size, learning rate, step-decay factor, and decay interval
- Custom CUDA kernels for ReLU, softmax, backpropagation, and parameter updates
- Pretrained model included: 2 hidden layers (200 and 60 units), 95.84% accuracy on the MNIST test set
- Four modes: training, full test-set evaluation, single-image inspection, and freehand drawing

## Modes

| Mode | Description |
| --- | --- |
| `train` | Trains on the 60,000 MNIST training images. The model is saved after every epoch. |
| `test_all` | Evaluates all 10,000 test images and prints the resulting accuracy. |
| `test_single` | Shows one test image at a time. The green arrow loads the next image; the red X exits. The prediction and the database label are printed to the terminal. |
| `test_draw` | Opens a canvas for drawing a digit. The green arrow classifies the drawing; the red X clears the canvas. |

## Screenshots

Training:

![Training output](images/screenshot_training.png)

Full test-set evaluation:

![Full test-set evaluation](images/screenshot_test_all.png)

Single-image test:

![Single-image test](images/screenshot_test_single.png)

Drawing test:

![Drawing test](images/screenshot_test_draw_a.png)

## Requirements

- Linux (x86-64)
- An NVIDIA GPU supported by the installed CUDA toolkit

To build:

- `g++`
- CUDA toolkit, including `nvcc` and cuBLAS
- OpenGL and GLUT development libraries

On Debian/Ubuntu, the OpenGL/GLUT headers are provided by `freeglut3-dev` and `mesa-common-dev`. Install the CUDA toolkit separately from NVIDIA.

The prebuilt binary in `bin/` still requires the CUDA runtime (cuBLAS) and the OpenGL/GLUT shared libraries, but not the compiler. It was linked against `libcublas.so.9.1`, so systems with a newer CUDA toolkit should rebuild from source.

## Build

From the repository root:

```sh
./build.sh
```

The script compiles the C++ and CUDA sources into `objects/` and links the executable at `bin/recog`. To remove all build output:

```sh
./empty_build.sh
```

Both scripts are executable in the repository. If the executable bit is lost, restore it with `chmod +x build.sh empty_build.sh`.

## Usage

Run the binary from the `bin` directory: all data, model, and help-file paths are relative to it.

```sh
cd bin

# Evaluate the included pretrained model on the full test set
./recog -mode test_all

# Train a new model with custom hyperparameters
./recog -mode train -e 30 -b 50 -l 0.1 -decay 0.75 -dropout 5 -layers 2 200 60 -name my_fnn
```

Running `./recog` with no arguments prints the option reference. A `-mode` must be provided for the program to do any work.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-mode` | none | One of `train`, `test_all`, `test_single`, `test_draw`. |
| `-e` | `100` | Number of training epochs. |
| `-b` | `100` | Mini-batch size. |
| `-l` | `0.3` | Initial learning rate. |
| `-decay` | `0.5` | Step-decay factor applied to the learning rate. |
| `-dropout` | `3` | Number of epochs between decay steps. This is a learning-rate schedule interval, not neuron dropout. |
| `-layers` | `2 200 60` | Number of hidden layers followed by their sizes. The input (784) and output (10) layers are fixed. Up to 20 hidden layers are supported. |
| `-name` | `mnist` | Model name. The program reads and writes `saved_FNN/<name>.fnn`. |

If a model file with the given name already exists, it is loaded and its saved architecture and hyperparameters take precedence over the corresponding command-line options. A new model is initialized with Xavier initialization and saved immediately.

Training with the default `-name` overwrites the included `saved_FNN/mnist.fnn`; pass a different `-name` to preserve it.

The same reference is available in [`docs/options_help.txt`](docs/options_help.txt).

## Pretrained Model

`saved_FNN/mnist.fnn` contains a network with two hidden layers (200 and 60 units) trained on the MNIST training set. It reaches 95.84% accuracy on the 10,000-image test set:

```sh
cd bin && ./recog -mode test_all
```

The MNIST data files are included in `data/`.

## Implementation Notes

- Input: 28x28 grayscale image, flattened to 784 values normalized to [0, 1]
- Hidden layers: fully connected, ReLU activation
- Output: 10-way softmax
- Loss: cross-entropy
- Optimizer: mini-batch gradient descent with step decay
- Weight initialization: Xavier
- Matrix multiplication uses cuBLAS; activation, softmax, backpropagation, and update steps are custom CUDA kernels
- Parameters and activations are allocated in CUDA unified memory
- Maximum of 22 layers, including the input and output layers

## License

MIT. See [LICENSE.md](LICENSE.md).
