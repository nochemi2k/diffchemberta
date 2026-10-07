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
        return 1 - t * (1. - self.eps)
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return torch.full_like(t, fill_value=-(1.0 - self.eps)) 

class CosineSquaredSchedule(BaseSchedule):
    def __init__(self, eps=1e-3) -> None:
        self.eps = eps
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        t *= (1 - self.eps)
        return torch.cos(math.pi * t * (1 - self.eps) / 2) ** 2
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        return -(math.pi / 2) * torch.sin(math.pi * t * (1 - self.eps))

class CosineSchedule(BaseSchedule):
    def __init__(self, eps=1e-3) -> None:
        self.eps = eps
    def __call__(self, t : torch.Tensor) -> torch.Tensor:
        return torch.cos(math.pi * t * (1 - self.eps)/ 2)
    def grad(self, t : torch.Tensor) -> torch.Tensor:
        return -(math.pi / 2) * torch.sin(math.pi * t * (1 - self.eps) / 2)
    

SCHEDULES = [LogLinearSchedule,CosineSquaredSchedule,CosineSchedule]
