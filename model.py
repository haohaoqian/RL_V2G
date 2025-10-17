import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class Critic(nn.Module):
    def __init__(self, episode_length, num_grid):
        super(Critic, self).__init__()
        self.step_index_proj = layer_init(nn.Linear(episode_length, 4))
        self.power_need_proj = layer_init(nn.Linear(1, 4))
        self.grid_power_proj = layer_init(nn.Linear(num_grid, 256))
        self.grid_num_move_proj = layer_init(nn.Linear(num_grid, 256))
        self.grid_maxmin_proj = layer_init(nn.Linear(2*num_grid, 512))
        self.grid_OD_proj = layer_init(nn.Linear(num_grid, 256))
        # ODmat: batch_size * num_grid * num_grid

        self.grid_charge_order_proj = layer_init(nn.Linear(num_grid, 256))
        self.grid_move_value_proj = layer_init(nn.Linear(num_grid, 256))

        self.FC1 = layer_init(nn.Linear(1288, 2048))
        self.FC2 = layer_init(nn.Linear(2048+512, 1024))
        self.FC3 = layer_init(nn.Linear(1024, 512))
        self.FC4 = layer_init(nn.Linear(512, 1),std=1.0)

    # obs: batch_size * obs_dim
    def forward(self, step_onehot, power_need, grid_power, grid_num_move, grid_maxmin, ODmat, grid_charge_order, grid_move_value):
        step_vec = self.step_index_proj(step_onehot)
        power_vec = self.power_need_proj(power_need)
        grid_power_vec = self.grid_power_proj(grid_power)
        grid_num_move_vec = self.grid_num_move_proj(grid_num_move)
        grid_maxmin_vec = self.grid_maxmin_proj(grid_maxmin)
        grid_OD_vec = torch.mean(self.grid_OD_proj(ODmat), dim=-2)

        grid_charge_order_vec = self.grid_charge_order_proj(grid_charge_order)
        grid_move_value_vec = self.grid_move_value_proj(grid_move_value)

        x = torch.cat([step_vec, power_vec, grid_power_vec, grid_num_move_vec, grid_maxmin_vec, grid_OD_vec], dim=-1)
        x = F.relu(self.FC1(x))
        x = torch.cat([x, grid_charge_order_vec, grid_move_value_vec], dim=-1)
        x = F.relu(self.FC2(x))
        x = F.relu(self.FC3(x))
        result = self.FC4(x)

        return result


class Actor(nn.Module):
    def __init__(self, episode_length, num_grid, dim_obs):
        super(Actor, self).__init__()
        self.step_index_proj = layer_init(nn.Linear(episode_length, 4))
        self.grid_index_proj = layer_init(nn.Linear(num_grid, 8))
        self.power_need_proj = layer_init(nn.Linear(1, 4))
        self.num_move_proj = layer_init(nn.Linear(1, 4))
        self.maxmin_power_proj = layer_init(nn.Linear(2, 4))
        self.obs_proj = layer_init(nn.Linear(dim_obs, dim_obs))

        self.FC1 = layer_init(nn.Linear(24+dim_obs, 128))
        self.FC2 = layer_init(nn.Linear(128, 64))
        self.FC3 = layer_init(nn.Linear(64, 32))

        self.charge_order_head = layer_init(nn.Linear(32, 1),std=0.01)
        self.move_value_head = layer_init(nn.Linear(32, 1),std=0.01)

    def forward(self, step_onehot, grid_onehot, power_need, num_move, maxmin_power, obs):
        step_vec = self.step_index_proj(step_onehot)
        grid_vec = self.grid_index_proj(grid_onehot)
        power_vec = self.power_need_proj(power_need)
        num_move_vec = self.num_move_proj(num_move)
        maxmin_vec = self.maxmin_power_proj(maxmin_power)
        obs_vec = self.obs_proj(obs)

        x = torch.cat([step_vec, grid_vec, power_vec, num_move_vec, maxmin_vec, obs_vec], dim=-1)
        x = F.relu(self.FC1(x))
        x = F.relu(self.FC2(x))
        x = F.relu(self.FC3(x))

        # x = F.tanh(self.FC1(x))
        # x = F.tanh(self.FC2(x))
        # x = F.tanh(self.FC3(x))

        charge_order = torch.tanh(self.charge_order_head(x))
        move_value = torch.tanh(self.move_value_head(x))

        return charge_order, move_value