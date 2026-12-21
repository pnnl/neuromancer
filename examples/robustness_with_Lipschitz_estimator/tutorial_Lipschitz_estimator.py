"""
Lipschitz constant estimation with eclipse-nn

How to use eclipse-nn to compute certified upper bounds on the Lipschitz constant of
feedforward and residual neural networks:
    - global bounds for feedforward neural networks (ECLipsE, ECLipsE-Fast)
    - local bounds for feedforward neural networks (ECLipsE-Gen-Local)
    - global and local bounds for residual neural networks (ECLipsE-ResNN)

Method details: https://github.com/YuezhuXu/ECLipsE
Install: pip install "eclipse-nn>=0.1.8"
"""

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
        print(f"{method}: {float(est.estimate(method=method)):.4f}")


    """Local Lipschitz bounds for feedforward neural networks"""

    center = torch.zeros(4, dtype=torch.float64)
    epsilon = 0.5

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


    """Global and local bounds"""

    for algo in ["CF", "Fast", "Acc"]:
        lip, time_used, info = est_res.estimate_resnn_global(algo=algo)
        print(f"ECLipsE-ResNN-Global-{algo}: {lip:.4f} ({time_used:.3f} s)")

    for algo in ["CF", "Fast", "Acc"]:
        lip, time_used, info = est_res.estimate_resnn_local(center=torch.zeros(4, dtype=torch.float64), epsilon=0.5, algo=algo)
        print(f"ECLipsE-ResNN-Local-{algo}: {lip:.4f} ({time_used:.3f} s)")
