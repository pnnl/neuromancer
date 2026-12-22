"""
Reference tracking of a two-tank system with noisy level sensors

We learn a neural controller that regulates the levels of two connected tanks to a reference with
differentiable predictive control (DPC). We use eclipse-nn to certify how far a sensor error can
move the pump and the valve, and compare two controllers.
    1. tracking only
    2. limited sensitivity, where the Lipschitz bound of the controller is added to the objective
       to reduce the certified deviation

Install: pip install neuromancer "eclipse-nn>=0.1.9"
"""

import torch
import torch.nn as nn
import copy
import numpy as np
import matplotlib.pyplot as plt

from neuromancer import Node
import neuromancer.psl as psl
from neuromancer.system import System
from neuromancer.modules import blocks
from neuromancer.modules.activations import activations
from neuromancer.dataset import DictDataset
from neuromancer.constraint import variable
from neuromancer.loss import PenaltyLoss
from neuromancer.problem import Problem
from neuromancer.trainer import Trainer
from neuromancer.dynamics import ode, integrators
from neuromancer.plot import pltCL

from eclipse_nn import LipConstEstimator, ECLipsE_Fast

import warnings
warnings.filterwarnings("ignore")


if __name__ == "__main__":

    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)


    """Two-tank system"""

    # ground truth system model
    gt_model = psl.nonautonomous.TwoTank()
    # sampling rate
    ts = gt_model.params[1]['ts']
    # problem dimensions
    nx = gt_model.nx    # number of states
    nu = gt_model.nu    # number of control inputs
    nref = nx           # number of references
    # constraints bounds
    umin = 0
    umax = 1.
    xmin = 0
    xmax = 1.


    """ODE system model"""

    # white-box ODE model with no-plant model mismatch
    two_tank_ode = ode.TwoTankParam()                   # ODE system equations implemented in PyTorch
    two_tank_ode.c1 = nn.Parameter(torch.tensor(gt_model.c1), requires_grad=False)
    two_tank_ode.c2 = nn.Parameter(torch.tensor(gt_model.c2), requires_grad=False)

    # integrate continuous time ODE
    integrator = integrators.RK4(two_tank_ode, h=torch.tensor(ts))   # using 4th order runge kutta integrator

    # symbolic system model
    model = Node(integrator, ['x', 'u'], ['x'], name='model')


    """Training dataset generation"""

    nsteps = 30  # prediction horizon
    n_samples = 2000    # number of sampled scenarios

    #  sampled references for training the policy
    list_refs = [torch.rand(1, 1)*torch.ones(nsteps+1, nref) for k in range(n_samples)]
    ref = torch.cat(list_refs)
    batched_ref = ref.reshape([n_samples, nsteps+1, nref])
    # Training dataset
    train_data = DictDataset({'x': torch.rand(n_samples, 1, nx),   # sampled initial conditions of states
                              'r': batched_ref}, name='train')

    # sampled references for development set
    list_refs = [torch.rand(1, 1)*torch.ones(nsteps+1, nref) for k in range(n_samples)]
    ref = torch.cat(list_refs)
    batched_ref = ref.reshape([n_samples, nsteps+1, nref])
    # Development dataset
    dev_data = DictDataset({'x': torch.rand(n_samples, 1, nx),    # sampled initial conditions of states
                            'r': batched_ref}, name='dev')

    # torch dataloaders
    batch_size = 200
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size,
                                               collate_fn=train_data.collate_fn,
                                               shuffle=False)
    dev_loader = torch.utils.data.DataLoader(dev_data, batch_size=batch_size,
                                             collate_fn=dev_data.collate_fn,
                                             shuffle=False)


    """Tracking only"""

    # neural net control policy with hard control action bounds
    net = blocks.MLP_bounds(insize=nx + nref, outsize=nu, hsizes=[32, 32],
                        nonlin=activations['elu'], min=umin, max=umax)
    policy = Node(net, ['x', 'r'], ['u'], name='policy')

    # closed-loop system model
    cl_system = System([policy, model], nsteps=nsteps)
    # cl_system.show()

    # variables
    x = variable('x')
    ref = variable('r')

    # objective
    regulation_loss = 5. * ((x == ref) ^ 2)  # target position

    # constraints
    state_lower_bound_penalty = 10.*(x > xmin)
    state_upper_bound_penalty = 10.*(x < xmax)
    terminal_lower_bound_penalty = 10.*(x[:, [-1], :] > ref-0.01)
    terminal_upper_bound_penalty = 10.*(x[:, [-1], :] < ref+0.01)
    # objectives and constraints names
    regulation_loss.name = 'state_loss'
    state_lower_bound_penalty.name = 'x_min'
    state_upper_bound_penalty.name = 'x_max'
    terminal_lower_bound_penalty.name = 'y_N_min'
    terminal_upper_bound_penalty.name = 'y_N_max'

    constraints = [
        state_lower_bound_penalty,
        state_upper_bound_penalty,
        terminal_lower_bound_penalty,
        terminal_upper_bound_penalty,
    ]

    loss = PenaltyLoss([regulation_loss], constraints)
    problem = Problem([cl_system], loss)

    optimizer = torch.optim.AdamW(problem.parameters(), lr=0.01)
    trainer = Trainer(
        problem,
        train_loader, dev_loader,
        optimizer=optimizer,
        epochs=200,
        train_metric='train_loss',
        eval_metric='dev_loss',
        warmup=50,
    )
    # Train control policy
    best_model = trainer.train()
    # load best trained model
    problem.load_state_dict(best_model)


    """Tracking with limited sensitivity"""

    def policy_layers(policy):
        # weights of the map from the sensor readings x to the control input u
        weights = [layer.weight.double() for layer in policy.callable.linear]
        weights[0] = weights[0][:, :nx]                                         # columns of x
        weights.append((umax - umin) * torch.eye(nu, dtype=torch.float64))      # scaling after the sigmoid
        return weights

    # slope bounds of the activation layers, ELU, ELU and sigmoid
    alphas = [0., 0., 0.]
    betas = [1., 1., 0.25]

    # reuse the trained policy
    policy_reg = copy.deepcopy(policy)

    def lipschitz_bound(x):
        # certified Lipschitz bound of the policy, differentiable with respect to its weights
        lip = ECLipsE_Fast(policy_layers(policy_reg), alphas, betas)
        return lip.to(x.dtype).expand(x.shape[0], 1, 1)  # [Batch, 1, 1]

    lip_node = Node(lipschitz_bound, ['x'], ['L_pi'], name='lipschitz')

    # closed-loop system model
    cl_system_reg = System([policy_reg, model], nsteps=nsteps)

    # penalty on the sensitivity to the sensors
    lip = variable('L_pi')
    lipschitz_loss = 0.001 * (lip == 0.)^2

    loss_reg = PenaltyLoss([regulation_loss, lipschitz_loss], constraints)
    problem_reg = Problem([cl_system_reg, lip_node], loss_reg)

    optimizer_reg = torch.optim.AdamW(problem_reg.parameters(), lr=0.003)
    trainer_reg = Trainer(
        problem_reg,
        train_loader, dev_loader,
        optimizer=optimizer_reg,
        epochs=100,
        train_metric='train_loss',
        eval_metric='dev_loss',
        warmup=50,
        patience=20,
    )
    # Train control policy
    best_model_reg = trainer_reg.train()
    # load best trained model
    problem_reg.load_state_dict(best_model_reg)


    """Tracking performance"""

    nsteps = 1000
    # generate reference
    np_refs = psl.signals.step(nsteps + 1, 1, min=xmin, max=xmax, randsteps=4, rng=np.random.default_rng(20))
    R = torch.tensor(np_refs, dtype=torch.float32).reshape(1, nsteps+1, 1)
    torch_ref = torch.cat([R, R], dim=-1)
    # generate initial data for closed loop simulation
    data = {'x': torch.rand(1, 1, nx, dtype=torch.float32),
            'r': torch_ref}

    # constraints bounds
    Umin = umin * np.ones([nsteps, nu])
    Umax = umax * np.ones([nsteps, nu])
    Xmin = xmin * np.ones([nsteps+1, nx])
    Xmax = xmax * np.ones([nsteps+1, nx])

    cl_system.nsteps = nsteps
    trajectories = cl_system(data)
    pltCL(Y=trajectories['x'].detach().reshape(nsteps + 1, nx),
          R=trajectories['r'].detach().reshape(nsteps + 1, nref),
          U=trajectories['u'].detach().reshape(nsteps, nu),
          Umin=Umin, Umax=Umax, Ymin=Xmin, Ymax=Xmax)

    cl_system_reg.nsteps = nsteps
    trajectories_reg = cl_system_reg(data)
    pltCL(Y=trajectories_reg['x'].detach().reshape(nsteps + 1, nx),
          R=trajectories_reg['r'].detach().reshape(nsteps + 1, nref),
          U=trajectories_reg['u'].detach().reshape(nsteps, nu),
          Umin=Umin, Umax=Umax, Ymin=Xmin, Ymax=Xmax)


    """Certified Lipschitz bound"""

    controllers = {'tracking only': policy, 'limited sensitivity': policy_reg}

    policy_bounds = {}
    for name, pi in controllers.items():
        weights = [W.detach() for W in policy_layers(pi)]
        est = LipConstEstimator(weights=weights, alphas=alphas, betas=betas)
        policy_bounds[name] = float(est.estimate(method='ECLipsE'))    # certified global bound of the policy
        print(f"{name}: L_pi = {policy_bounds[name]:.4f}")


    """Certified deviation of the pump and the valve"""

    delta = 0.02    # size of the sensor error
    angles = torch.arange(16) * 2 * np.pi / 16
    errors = delta * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    rollouts = {'tracking only': trajectories, 'limited sensitivity': trajectories_reg}

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True, sharey=True)
    for j, (name, color) in enumerate(zip(controllers, ['tab:blue', 'tab:orange'])):
        X = rollouts[name]['x'][0, :nsteps].detach()
        R = rollouts[name]['r'][0, :nsteps].detach()
        U = rollouts[name]['u'][0].detach()
        # control inputs computed from the wrong readings
        with torch.no_grad():
            U_perturbed = controllers[name].callable(X.unsqueeze(1) + errors, R.unsqueeze(1).expand(-1, 16, -1))

        band = policy_bounds[name] * delta
        deviation = torch.linalg.norm(U_perturbed - U.unsqueeze(1), dim=-1).max()
        print(f"{name}: certified deviation = +-{band:.4f}, largest deviation with sensor error = {deviation:.4f}")

        k = np.arange(nsteps)
        for i, label in enumerate(['pump $p$', 'valve $v$']):
            ax = axes[i, j]
            ax.fill_between(k, (U[:, i] - band).clamp(min=umin), (U[:, i] + band).clamp(max=umax),
                            color=color, alpha=0.2, label='certified deviation')
            ax.fill_between(k, U_perturbed[:, :, i].min(dim=1).values, U_perturbed[:, :, i].max(dim=1).values,
                            color='gray', alpha=0.6, label='with sensor error')
            ax.plot(k, U[:, i], color=color, label='exact measurements')
            ax.set_ylabel(label)
        axes[0, j].set_title(name)
        axes[0, j].legend(loc='upper center')
        axes[1, j].set_xlabel('time step $k$')
    plt.show()
