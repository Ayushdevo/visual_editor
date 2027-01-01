"""Tensor-only SGD momentum, Adam, and fixed-beta NAdam (Dozat form)."""
import math
from numbers import Real
import torch

class Optimizer:
    def __init__(self, params, kind='adam', lr=1e-3, beta1=0.9,
                 beta2=0.999, eps=1e-8, momentum=0.9, weight_decay=0):
        if not all(
            not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)
            for value in (lr, beta1, beta2, eps, momentum, weight_decay)
        ):
            raise ValueError('Optimizer parameters must be finite real numbers')
        if kind not in {'adam', 'nadam', 'sgd'}:
            raise ValueError(kind)
        if lr <= 0 or eps <= 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or not 0 <= momentum < 1 or weight_decay < 0:
            raise ValueError('Invalid optimizer parameters')
        self.params = list(params)
        if not self.params:
            raise ValueError('Optimizer requires at least one parameter')
        if any(not isinstance(p, torch.Tensor) or not p.is_floating_point() or not p.is_leaf
               for p in self.params):
            raise ValueError('Optimizer parameters must be floating-point leaf tensors')
        if len({id(parameter) for parameter in self.params}) != len(self.params):
            raise ValueError('Duplicate optimizer parameters would be updated more than once')
        self.kind, self.lr = kind, lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.mu, self.wd = momentum, weight_decay
        self.state = {}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        # Preflight all gradients before mutating any parameters or state.
        if any(p.grad is not None and p.grad.is_sparse for p in self.params):
            raise ValueError('Sparse gradients are not supported')
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.params):
            raise ValueError('Gradients must be finite')
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.wd:
                g = g + self.wd * p
            if i not in self.state:
                self.state[i] = [0, torch.zeros_like(p), torch.zeros_like(p)]
            s = self.state[i]
            s[0] += 1
            t, m, v = s
            if self.kind == 'sgd':
                m.mul_(self.mu).add_(g)
                p.add_(m, alpha=-self.lr)
            else:
                m.mul_(self.b1).add_(g, alpha=1-self.b1)
                v.mul_(self.b2).add_(g.square(), alpha=1-self.b2)
                mh = m / (1-self.b1**t)
                vh = v / (1-self.b2**t)
                if self.kind == 'nadam':
                    mh = self.b1 * mh + (1-self.b1)*g/(1-self.b1**t)
                p.add_(mh / (vh.sqrt()+self.eps), alpha=-self.lr)

