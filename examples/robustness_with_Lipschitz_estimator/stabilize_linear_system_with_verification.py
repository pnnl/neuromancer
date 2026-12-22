"""
Learning to stabilize a linear system with certified robustness and stability

We learn a neural controller for a double integrator system with differentiable predictive
control (DPC), and use eclipse-nn in two ways.
    1. certification. A Lipschitz bound of the controller certifies its robustness. A Lipschitz
       bound of the closed loop below 1 in a ball around the equilibrium certifies stability,
       i.e., every trajectory starting in the ball stays in it and converges to the equilibrium
    2. learning. The Lipschitz bound of the controller is added to the training loss to learn a
       controller with a smaller certified deviation range

Install: pip install neuromancer "eclipse-nn>=0.1.9"
"""

import torch
import copy
import numpy as np
import matplotlib.pyplot as plt
from neuromancer.system import Node, System
from neuromancer.modules import blocks
from neuromancer.dataset import DictDataset
from neuromancer.constraint import variable
from neuromancer.loss import PenaltyLoss
from neuromancer.problem import Problem
from neuromancer.trainer import Trainer
from neuromancer.plot import pltCL, pltPhase

from eclipse_nn import LipConstEstimator, ECLipsE_Fast

import warnings
warnings.filterwarnings("ignore")


if __name__ == "__main__":

    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)


    """Node and System classes"""

    # Double integrator parameters
    nx = 2
    nu = 1
    A = torch.tensor([[1.2, 1.0],
                      [0.0, 1.0]])
    B = torch.tensor([[1.0],
                      [0.5]])

    # linear state space model
    xnext = lambda x, u: x @ A.T + u @ B.T    
    double_integrator = Node(xnext, ['X', 'U'], ['X'], name='integrator')


    """Training dataset generation"""

    # Training dataset generation
    train_data = DictDataset({'X': 3.*torch.randn(3333, 1, nx)}, name='train')  # Split conditions into train and dev
    dev_data = DictDataset({'X': 3.*torch.randn(3333, 1, nx)}, name='dev')
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=3333,
                                               collate_fn=train_data.collate_fn, shuffle=False)
    dev_loader = torch.utils.data.DataLoader(dev_data, batch_size=3333,
                                             collate_fn=dev_data.collate_fn, shuffle=False)


    """Standard DPC"""

    # neural control policy
    mlp = blocks.MLP(nx, nu, bias=True,
                     linear_map=torch.nn.Linear,
                     nonlin=torch.nn.ReLU,
                     hsizes=[20, 20, 20, 20])
    policy = Node(mlp, ['X'], ['U'], name='policy')

    # closed loop system definition
    cl_system = System([policy, double_integrator])
    # cl_system.show()

    # Define optimization problem
    u = variable('U')
    x = variable('X')
    action_loss = 0.0001 * (u == 0.)^2  # control penalty
    regulation_loss = 10. * (x == 0.)^2  # target position
    loss = PenaltyLoss([action_loss, regulation_loss], [])
    problem = Problem([cl_system], loss)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)

    trainer = Trainer(
        problem,
        train_loader,
        dev_loader,
        dev_loader,
        optimizer=optimizer,
        epochs=1000,
        train_metric="train_loss",
        dev_metric="dev_loss",
        eval_metric='dev_loss',
        warmup=50,
    )

    # Train model with prediction horizon of 2
    cl_system.nsteps = 2
    best_model = trainer.train()


    """DPC with Lipschitz regularization"""

    # reuse the trained NN
    policy_reg = copy.deepcopy(policy)
    model_reg = policy_reg.callable

    def lipschitz_bound(X):
        # certified Lipschitz bound of the policy, differentiable with respect to its weights
        weights = [layer.weight.double() for layer in model_reg.linear]
        n_hidden = len(weights) - 1
        lip = ECLipsE_Fast(weights, alphas=[0.] * n_hidden, betas=[1.] * n_hidden)  # slope of ReLU is in [0, 1]
        return lip.to(X.dtype).expand(X.shape[0], 1)  # [Batch, 1]

    lip_node = Node(lipschitz_bound, ['X'], ['L_pi'], name='lipschitz')

    # closed loop system definition (add the lip_node)
    cl_system_reg = System([policy_reg, double_integrator, lip_node])

    # variables
    u = variable('U')
    x = variable('X')
    lip = variable('L_pi')   # from the Lipschitz node

    action_loss     =  0.0001 * (u == 0.)^2       
    regulation_loss = 10. * (x == 0.)^2     
    lipschitz_loss = 3. * (lip == 0.)^2  # robustness penalty

    loss_reg = PenaltyLoss([action_loss, regulation_loss, lipschitz_loss], [])
    problem_reg = Problem([cl_system_reg], loss_reg)


    optimizer = torch.optim.AdamW(policy_reg.parameters(), lr=0.0003)

    trainer_reg = Trainer(
        problem_reg,
        train_loader,
        dev_loader,
        dev_loader,
        optimizer=optimizer,
        epochs=500,
        train_metric="train_loss",
        dev_metric="dev_loss",
        eval_metric='dev_loss',
        warmup=50,
    )


    # Train model with prediction horizon of 2
    cl_system_reg.nsteps = 2
    best_model_reg = trainer_reg.train()


    """Evaluation of standard DPC"""

    # Test best model with a rollout of 30 steps
    problem.load_state_dict(best_model)
    data = {'X': torch.ones(1, 1, nx, dtype=torch.float32)}
    nsteps = 30
    cl_system.nsteps = nsteps
    trajectories = cl_system(data)
    pltCL(Y=trajectories['X'].detach().reshape(nsteps+1, 2), U=trajectories['U'].detach().reshape(nsteps, 1), figname='cl.png')
    pltPhase(X=trajectories['X'].detach().reshape(nsteps+1, 2), figname='phase.png')


    """Evaluation of DPC with Lipschitz regularization"""

    # Test best model with a rollout of 30 steps
    problem_reg.load_state_dict(best_model_reg)
    data = {'X': torch.ones(1, 1, nx, dtype=torch.float32)}
    nsteps = 30
    cl_system_reg.nsteps = nsteps
    trajectories = cl_system_reg(data)
    pltCL(Y=trajectories['X'].detach().reshape(nsteps+1, 2), U=trajectories['U'].detach().reshape(nsteps, 1), figname='cl.png')
    pltPhase(X=trajectories['X'].detach().reshape(nsteps+1, 2), figname='phase.png')


    """Robustness of the controller"""

    controllers = {'standard DPC': policy, 'Lipschitz regularization': policy_reg}

    def get_weights_and_biases(policy):
        # linear layers of the policy network in double precision
        layers = policy.callable.linear
        weights = [layer.weight.detach().double() for layer in layers]
        biases = [layer.bias.detach().double() for layer in layers]
        return weights, biases

    policy_bounds = {}
    for name, pi in controllers.items():
        weights, biases = get_weights_and_biases(pi)
        est = LipConstEstimator(weights=weights, biases=biases)
        policy_bounds[name] = float(est.estimate(method='ECLipsE'))    # certified global bound of the policy
        print(f"{name}: L_pi = {policy_bounds[name]:.4f}")


    """Robustness of the controller on a rollout"""

    nsteps = 15
    delta = 0.1    # size of the measurement error
    angles = torch.arange(16) * 2 * np.pi / 16
    directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    systems = {'standard DPC': cl_system, 'Lipschitz regularization': cl_system_reg}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (name, system), color in zip(axes, systems.items(), ['tab:blue', 'tab:orange']):
        system.nsteps = nsteps
        trajectories = system({'X': torch.ones(1, 1, nx)})
        X = trajectories['X'][0, :nsteps].detach()
        U = trajectories['U'][0, :, 0].detach()
        # control inputs computed from the perturbed states
        with torch.no_grad():
            U_perturbed = controllers[name].callable(X.unsqueeze(1) + delta * directions).squeeze(-1)

        band = policy_bounds[name] * delta
        ax.fill_between(np.arange(nsteps), U - band, U + band, color=color, alpha=0.2, label='certified deviation')
        ax.plot(U_perturbed, '.', color='gray', markersize=4)
        ax.plot([], [], '.', color='gray', label='with measurement error')
        ax.plot(U, 'o-', color=color, label='nominal control input')
        ax.set_title(name)
        ax.set_xlabel('time step $k$')
        ax.legend()
    axes[0].set_ylabel('control input $u_k$')
    plt.show()


    """Step 1. Find the equilibrium"""

    A_d, B_d = A.double(), B.double()

    def find_equilibrium(policy, nsteps=500):
        pi = copy.deepcopy(policy.callable).double()
        x = torch.zeros(1, nx, dtype=torch.float64)
        with torch.no_grad():
            for _ in range(nsteps):
                x = x @ A_d.T + pi(x) @ B_d.T
        return x.reshape(-1)

    equilibria = {name: find_equilibrium(pi) for name, pi in controllers.items()}
    for name, x_eq in equilibria.items():
        print(f"{name}: x* = ({x_eq[0]:.4f}, {x_eq[1]:.4f})")


    """Step 2. Build the estimator for the closed loop"""

    def closed_loop_estimator(policy):
        weights, biases = get_weights_and_biases(policy)
        # multiply B into the last layer of the policy
        weights[-1] = B_d @ weights[-1]
        biases[-1] = B_d @ biases[-1]
        return LipConstEstimator(weights=weights, biases=biases, A=A_d, B=torch.eye(nx, dtype=torch.float64), activation='relu')

    estimators = {name: closed_loop_estimator(pi) for name, pi in controllers.items()}


    """Step 3. Compute the bound for increasing radii"""

    radii = np.arange(1, 31) * 0.01    # radii of the balls around the equilibrium: 0.01, 0.02, ..., 0.30

    bounds = {}
    for name, est in estimators.items():
        bounds[name] = []
        for r in radii:
            lip, time_used, info = est.estimate_resnn_local(center=equilibria[name], epsilon=r, algo='Acc')
            bounds[name].append(lip)

    # certified region: the largest radius with a bound below 1, and the bound rho at this radius
    certified = {}
    for name in controllers:
        certified[name] = max(((r, rho) for r, rho in zip(radii, bounds[name]) if rho < 1), default=(0., np.nan))
        print(f"{name}: certified radius = {certified[name][0]:.2f}, rho = {certified[name][1]:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in controllers:
        ax.plot(radii, bounds[name], 'o-', label=name)
    ax.axhline(1., color='k', linestyle='--', label='certified below this line')
    ax.set_xlabel('radius of the region around the equilibrium')
    ax.set_ylabel('closed-loop Lipschitz bound')
    ax.legend()
    plt.show()


    """Step 4. Check the certificate in simulation"""

    nsteps = 15

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for (name, system), color in zip(systems.items(), ['tab:blue', 'tab:orange']):
        r, rho = certified[name]
        x_eq = equilibria[name]
        # simulate from the boundary of the certified region
        system.nsteps = nsteps
        X = system({'X': (x_eq + directions.double() * r).float().unsqueeze(1)})['X'].detach().double()
        X = X - x_eq    # relative to the equilibrium
        distance = torch.linalg.norm(X, dim=-1).max(dim=0).values

        ax1.add_patch(plt.Circle((0, 0), r, color=color, alpha=0.15, label=name))
        ax1.plot(X[:, :, 0].T, X[:, :, 1].T, '.-', color=color, linewidth=0.8)
        ax2.semilogy(distance, 'o-', color=color, label=name)
        ax2.semilogy(r * rho ** np.arange(nsteps + 1), '--', color=color, label=name + ', certified rate')
    ax1.set_xlabel('$x_1 - x_1^*$')
    ax1.set_ylabel('$x_2 - x_2^*$')
    ax1.set_title('certified regions and trajectories')
    ax1.axis('equal')
    ax1.legend()
    ax2.set_xlabel('time step $k$')
    ax2.set_title('largest distance to the equilibrium')
    ax2.legend()
    plt.show()
