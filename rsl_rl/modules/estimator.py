import torch.nn as nn
from rsl_rl.modules.actor_critic import get_activation


class Estimator(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=[256, 128, 64], activation="elu", **kwargs):
        super(Estimator, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        activation = get_activation(activation)
        estimator_layers = []
        estimator_layers.append(nn.Linear(self.input_dim, hidden_dims[0]))
        estimator_layers.append(activation)
        for layer_idx in range(len(hidden_dims)):
            if layer_idx == len(hidden_dims) - 1:
                estimator_layers.append(nn.Linear(hidden_dims[layer_idx], output_dim))
            else:
                estimator_layers.append(nn.Linear(hidden_dims[layer_idx], hidden_dims[layer_idx + 1]))
                estimator_layers.append(activation)
        # estimator_layers.append(nn.Tanh())
        self.estimator = nn.Sequential(*estimator_layers)

    def forward(self, input):
        return self.estimator(input)

    def inference(self, input):
        return self.forward(input)
