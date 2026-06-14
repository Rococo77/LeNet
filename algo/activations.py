"""
Fonctions d'activation écrites à la main.

Chaque activation est implémentée comme une `torch.autograd.Function` dont le
forward ET le backward (la dérivée) sont codés explicitement — on n'appelle
jamais l'activation du framework (`nn.ReLU`, `torch.tanh`, ...). Le forward est
construit à partir de primitives (`exp`, `clamp`, `where`) et le backward
applique la dérivée analytique à la main.

But pédagogique : rendre les gradients visibles et contrôlables, ce qui colle
au thème du vanishing gradient (voir gradient_analysis.py).

Chaque activation est aussi exposée sous forme de `nn.Module` (préfixe `Hand`)
pour s'insérer dans un `nn.Sequential`, et le dict `ACTIVATIONS` mappe les noms
utilisés en ligne de commande vers ces modules.

Vérification : `python activations.py` lance un gradcheck qui compare le backward
manuel au gradient numérique.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# autograd.Function : forward + backward manuels
# ---------------------------------------------------------------------------

class TanhFunction(torch.autograd.Function):
    """tanh(x) = (e^x - e^-x) / (e^x + e^-x),  dérivée : 1 - tanh(x)^2."""

    @staticmethod
    def forward(ctx, x):
        # Forme numériquement stable : on n'évalue que des exponentielles
        # d'arguments <= 0, donc pas d'overflow.
        #   tanh(x) = sign(x) * (1 - e^{-2|x|}) / (1 + e^{-2|x|})
        e = torch.exp(-2.0 * x.abs())
        y = torch.sign(x) * (1.0 - e) / (1.0 + e)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        return grad_output * (1.0 - y * y)


class SigmoidFunction(torch.autograd.Function):
    """sigmoid(x) = 1 / (1 + e^-x),  dérivée : sigmoid(x) * (1 - sigmoid(x))."""

    @staticmethod
    def forward(ctx, x):
        # Forme stable par branches : pour x >= 0 on utilise e^-x, sinon e^x,
        # afin que l'exposant reste <= 0 et éviter l'overflow.
        y = torch.where(
            x >= 0,
            1.0 / (1.0 + torch.exp(-x)),
            torch.exp(x) / (1.0 + torch.exp(x)),
        )
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        return grad_output * y * (1.0 - y)


class ReLUFunction(torch.autograd.Function):
    """relu(x) = max(0, x),  dérivée : 1 si x > 0 sinon 0."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0.0)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * (x > 0).to(grad_output.dtype)


class LeakyReLUFunction(torch.autograd.Function):
    """leaky_relu(x) = x si x > 0 sinon alpha*x.

    Dérivée : 1 si x > 0 sinon alpha. La petite pente alpha pour x <= 0 évite
    le "dying ReLU" (neurones bloqués à gradient nul).
    """

    @staticmethod
    def forward(ctx, x, negative_slope: float = 0.01):
        ctx.save_for_backward(x)
        ctx.negative_slope = negative_slope
        return torch.where(x > 0, x, negative_slope * x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        slope = ctx.negative_slope
        grad = torch.where(x > 0, torch.ones_like(x), torch.full_like(x, slope))
        # Un gradient par entrée du forward : (x, negative_slope) -> (grad, None)
        return grad_output * grad, None


# ---------------------------------------------------------------------------
# Wrappers nn.Module (pour nn.Sequential)
# ---------------------------------------------------------------------------

class HandTanh(nn.Module):
    def forward(self, x):
        return TanhFunction.apply(x)


class HandSigmoid(nn.Module):
    def forward(self, x):
        return SigmoidFunction.apply(x)


class HandReLU(nn.Module):
    def forward(self, x):
        return ReLUFunction.apply(x)


class HandLeakyReLU(nn.Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        return LeakyReLUFunction.apply(x, self.negative_slope)

    def extra_repr(self) -> str:
        return f"negative_slope={self.negative_slope}"


# Nom CLI -> classe Module (s'utilise comme `ACTIVATIONS[name]()`).
ACTIVATIONS = {
    "tanh": HandTanh,
    "sigmoid": HandSigmoid,
    "relu": HandReLU,
    "leaky_relu": HandLeakyReLU,
}


# ---------------------------------------------------------------------------
# Vérification : le backward manuel == gradient numérique ?
# ---------------------------------------------------------------------------

def _gradcheck_all() -> None:
    """Compare chaque backward manuel au gradient numérique (double précision)."""
    torch.manual_seed(0)
    x = torch.randn(20, dtype=torch.double, requires_grad=True)

    checks = {
        "tanh": lambda t: TanhFunction.apply(t),
        "sigmoid": lambda t: SigmoidFunction.apply(t),
        "relu": lambda t: ReLUFunction.apply(t),
        "leaky_relu": lambda t: LeakyReLUFunction.apply(t, 0.01),
    }

    for name, fn in checks.items():
        # ReLU/LeakyReLU ne sont pas dérivables en 0 ; on évite ce point exact.
        xi = x.detach().clone().requires_grad_(True)
        ok = torch.autograd.gradcheck(fn, (xi,), eps=1e-6, atol=1e-4)
        print(f"  gradcheck {name:<11}: {'OK' if ok else 'ECHEC'}")


if __name__ == "__main__":
    print("Vérification des backward manuels (gradcheck) :")
    _gradcheck_all()
    print("Terminé.")
