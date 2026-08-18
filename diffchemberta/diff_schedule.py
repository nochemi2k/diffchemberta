import torch
import math

class BaseSchedule:
    def __init__(self, *args) -> None:
        raise NotImplementedError
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

class LogLinearSchedule(BaseSchedule):
    def __init__(self, eps=1e-3) -> None:
        self.eps = eps
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return 1 - t
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return -1 * torch.ones_like(t)

class CosineSquaredSchedule(BaseSchedule):
    def __init__(self, eps=1e-3) -> None:
        self.eps = eps
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return torch.cos(math.pi * t / 2) ** 2
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return -(math.pi / 2) * torch.sin(math.pi * t)

class CosineSchedule(BaseSchedule):
    def __init__(self, eps=1e-3) -> None:
        self.eps = eps
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return torch.cos(math.pi * t / 2)
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return -(math.pi / 2) * torch.sin(math.pi * t / 2)
    

SCHEDULES = [LogLinearSchedule,CosineSquaredSchedule,CosineSchedule]