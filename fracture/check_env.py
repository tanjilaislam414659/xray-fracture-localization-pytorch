import sys

import cv2
import numpy
import PIL
import torch
import torchvision
from torchvision.ops import nms


if __name__ == "__main__":
    assert sys.version_info[:2] == (3, 11)
    assert torch.version.cuda is None
    assert nms(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([1.0]), 0.5).tolist() == [0]
    print(f"CPU Torch {torch.__version__}, TorchVision {torchvision.__version__}, "
          f"OpenCV {cv2.__version__}, NumPy {numpy.__version__}, Pillow {PIL.__version__}")
