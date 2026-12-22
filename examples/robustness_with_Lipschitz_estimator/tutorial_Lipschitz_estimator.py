"""
Package eclipse-nn tutorial

Package eclipse-nn is for strict, accurate, efficient, and scalable l2-norm Lipschitz
estimates on feedforward and residual neural networks, both globally and locally.

LipConstEstimator is a wrapper around your network:
    1. build the estimator:  LipConstEstimator(...)
    2. choose a method
    3. estimate:             estimate(...), estimate_gen_local(...),
                             estimate_resnn_global(...), estimate_resnn_local(...)

All methods return a certified upper bound on the Lipschitz constant (smaller = tighter):
    - global bounds for feedforward neural networks (trivial, ECLipsE_Fast, ECLipsE)
    - local bounds for feedforward neural networks (ECLipsE-Gen-Local: CF, Fast, Acc)
    - global and local bounds for residual neural networks (ECLipsE-ResNN: CF, Fast, Acc)

Install: pip install "eclipse-nn>=0.1.9"
Method details: https://github.com/YuezhuXu/ECLipsE
"""

import time
import torch
import torch.nn as nn

from eclipse_nn import LipConstEstimator



if __name__ == "__main__":

    torch.manual_seed(0)

    """Creating a Lipschitz estimator"""


    """From a PyTorch model"""

    model = nn.Sequential(
        nn.Linear(4, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    ).double()

    est = LipConstEstimator(model=model)
    est.model_review()


    """From weights and biases"""

    linear_layers = [layer for layer in model if isinstance(layer, nn.Linear)]
    weights = [layer.weight.detach().clone() for layer in linear_layers]
    biases = [layer.bias.detach().clone().reshape(-1, 1) for layer in linear_layers]

    est_w = LipConstEstimator(weights=weights, biases=biases)
    est_w_sigmoid = LipConstEstimator(weights=weights, alphas=[0.0, 0.0], betas=[0.25, 0.25])


    """Randomly generated network"""

    est_random = LipConstEstimator()
    est_random.generate_random_weights([10, 40, 40, 3], seed=0)


    """Global Lipschitz bounds for feedforward neural networks"""

    for method in ["trivial", "ECLipsE_Fast", "ECLipsE"]:
        start = time.perf_counter()
        lip = est.estimate(method=method)    # certified global bound
        time_used = time.perf_counter() - start
        print(f"{method}: {float(lip):.4f} ({time_used:.3f} s)")


    """Local Lipschitz bounds for feedforward neural networks"""

    center = torch.zeros(4, dtype=torch.float64)    # x_0: the network has 4 inputs
    epsilon = 0.5                                   # the bound holds for ||x - x_0||_2 <= 0.5

    # exit_code: 0 = valid bound, -1 = no certificate found (lip is nan)
    for algo in ["CF", "Fast", "Acc"]:
        lip, time_used, exit_code = est.estimate_gen_local(center=center, epsilon=epsilon, actv="relu", algo=algo)
        print(f"ECLipsE-Gen-Local-{algo}: {float(lip):.4f} ({time_used:.3f} s, exit code {exit_code})")


    """Lipschitz bounds for residual neural networks"""

    class ResNN(nn.Module):
        def __init__(self, n, hidden):
            super().__init__()
            self.branch = nn.Sequential(
                nn.Linear(n, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n),
            )
            self.A = nn.Linear(n, n, bias=False)
            self.B = nn.Linear(n, n, bias=False)

        def forward(self, z):
            return self.A(z) + self.B(self.branch(z))

    resnn = ResNN(n=4, hidden=32).double()
    est_res = LipConstEstimator(model=resnn)
    est_res.model_review()


    """From weights and residual matrices"""

    branch_layers = [layer for layer in resnn.branch if isinstance(layer, nn.Linear)]
    est_res_w = LipConstEstimator(
        weights=[layer.weight.detach() for layer in branch_layers],
        biases=[layer.bias.detach() for layer in branch_layers],
        A=resnn.A.weight.detach(),
        B=resnn.B.weight.detach(),
        activation="relu",
    )


    """Global bounds for residual neural networks"""

    # info: dictionary with details, info['status'] is 'success' when the bound is certified
    for algo in ["CF", "Fast", "Acc"]:
        lip, time_used, info = est_res.estimate_resnn_global(algo=algo)
        print(f"ECLipsE-ResNN-Global-{algo}: {lip:.4f} ({time_used:.3f} s, {info['status']})")


    """Local bounds for residual neural networks"""

    center = torch.zeros(4, dtype=torch.float64)    # z_0: the residual network has 4 inputs
    epsilon = 0.5                                   # the bound holds for ||z - z_0||_2 <= 0.5

    for algo in ["CF", "Fast", "Acc"]:
        lip, time_used, info = est_res.estimate_resnn_local(center=center, epsilon=epsilon, algo=algo)
        print(f"ECLipsE-ResNN-Local-{algo}: {lip:.4f} ({time_used:.3f} s, {info['status']})")
