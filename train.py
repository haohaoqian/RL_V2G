# environment setting
import setproctitle
setproctitle.setproctitle("v2g-RL@haoqianyue")
import os
os.chdir(os.path.split(os.path.realpath(__file__))[0])

# external packages
import numpy as np
import time
import torch
import json
import copy
import sys
import random
import torch.nn.functional as F
from collections import namedtuple
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

# self writing files
sys.path.append('..')
from config import represent_model_dict,GPU_holder_size
sys.path.remove('..')
from model import Actor,Critic
from env import env

Transition = namedtuple('Transition',['state', 'action', 'reward', 'next_state', 'next_p'])

class RL(object):
    def __init__(self,
                manual_seed=0,
                city='jinan',
                year=2022,
                max_region_distort=0.4,
                episode_length=96,
                max_episode=1500,
                episodes_before_train=100,
                # episodes_before_train=1,
                batch_size=40,
                # batch_size=4,
                buffer_capacity=10000,
                save_interval=100,
                actor_lr=0.0001,
                actor_lr_scheduler_step_size=100,
                actor_lr_scheduler_gamma=0.9,
                critic_lr=0.001,
                represent_lr=0.0001,
                update_batch=10,
                gamma=0.95,
                tau=0.01,
                var=1.0,
                var_min=0.05,
                var_decay=0.99995,
                penalty_error_kwh=2e-7,
                penalty_over_distort_smooth=False,
                penalty_over_distort=0.005,
                penalty_low_distort=2.0,
                penalty_NevVSp=0.1,
                penalty_DiffEarlyLate=0.0001):
        super().__init__()

        print('Initializing...')

        # generate config
        config_data=locals()
        del config_data['self']
        del config_data['__class__']
        time_data=time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
        config_data['code_dir']=os.path.split(os.path.realpath(__file__))[0]
        config_data['time']=time_data

        # random seed
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.manual_seed=manual_seed
        torch.manual_seed(self.manual_seed)
        if self.device=='cuda':
            torch.cuda.manual_seed(self.manual_seed)
        np.random.seed(self.manual_seed)
        random.seed(self.manual_seed)

        self.GPU_holder=torch.ones(10000,10000,GPU_holder_size[city],device=self.device,dtype=torch.float32)
        
        # simulator
        self.city=city
        self.year=year
        self.max_region_distort=max_region_distort
        self.simulator=env(city=self.city,year=self.year,max_region_distort=self.max_region_distort)
        self.Nev=self.simulator.Nev
        self.num_region=self.simulator.N_reg
        self.episode_length=episode_length

        # making output directory
        self.output_dir=os.path.join('..','..',f'model_{self.city}_{self.year}',f'MADDPG_{time_data}_seed{self.manual_seed}')
        os.makedirs(self.output_dir,exist_ok=True)
        sys.stdout = open(os.path.join(self.output_dir,'log.txt'), 'w')
        with open(os.path.join(self.output_dir,'config.json'),'w') as f:
            json.dump(config_data,f)
        os.system(f'cp -r '+os.path.split(os.path.realpath(__file__))[0]+' '+os.path.join(self.output_dir,'Train_code'))

        # representation model
        self.represent_model=represent_model_dict[self.city][f'{self.year}']
        self.represent_lr=represent_lr
        sys.path.append(os.path.join('..','..',f'model_{self.city}_{self.year}',self.represent_model))
        from Pretrain_represent_model import Encoder,Decoder,input_size,encoder_hidden_size,decoder_hidden_size,top_k,representation_size,output_size

        self.represent_encoder = Encoder(input_size, encoder_hidden_size, representation_size).to(self.device)
        self.represent_encoder.load_state_dict(torch.load(os.path.join('..','..',f'model_{self.city}_{self.year}',self.represent_model,'encoder.pkl')))
        self.represent_encoder_optimizer = torch.optim.Adam(self.represent_encoder.parameters(), lr=self.represent_lr)

        self.represent_encoder_target=copy.deepcopy(self.represent_encoder)

        self.represent_decoder = Decoder(representation_size, decoder_hidden_size, output_size).to(self.device)
        self.represent_decoder.load_state_dict(torch.load(os.path.join('..','..',f'model_{self.city}_{self.year}',self.represent_model,'decoder.pkl')))
        self.represent_decoder_optimizer = torch.optim.Adam(self.represent_decoder.parameters(), lr=self.represent_lr)

        self.top_k=top_k
        self.obs_dim=representation_size

        # learning parameters
        self.episode_length=episode_length
        self.max_episode=max_episode
        self.episodes_before_train=episodes_before_train
        self.batch_size=batch_size
        self.buffer_capacity=buffer_capacity
        self.save_interval=save_interval
        self.actor_lr=actor_lr
        self.actor_lr_scheduler_step_size=actor_lr_scheduler_step_size
        self.actor_lr_scheduler_gamma=actor_lr_scheduler_gamma
        self.critic_lr=critic_lr
        self.update_batch=update_batch
        self.gamma=gamma
        self.tau=tau
        self.var=var
        self.var_min=var_min
        self.var_decay=var_decay
        self.penalty_error_kwh=penalty_error_kwh
        self.penalty_over_distort_smooth=eval(penalty_over_distort_smooth)
        self.penalty_over_distort=penalty_over_distort
        self.penalty_low_distort=penalty_low_distort
        self.penalty_NevVSp=penalty_NevVSp
        self.penalty_DiffEarlyLate=penalty_DiffEarlyLate

        # networks and optimizers
        self.actor=Actor(self.episode_length, self.num_region, self.obs_dim).to(self.device)
        self.critic=Critic(self.episode_length, self.num_region).to(self.device)

        self.actor_target=copy.deepcopy(self.actor)
        self.critic_target=copy.deepcopy(self.critic)

        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=self.actor_lr)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=self.critic_lr)

        self.actor_lr_scheduler=torch.optim.lr_scheduler.StepLR(self.actor_optimizer,step_size=self.actor_lr_scheduler_step_size,gamma=self.actor_lr_scheduler_gamma)

        # buffer
        self.buffer_capacity=buffer_capacity
        self.buffer_pointer=0
        self.buffer=[]

        # training trackors
        self.critic_loss_trackor=list()
        self.actor_loss_trackor=list()
        self.represent_loss_trackor=list()
        self.episode_return_trackor=list()
        self.spatial_cost_trackor=list()
        self.error_ratio_trackor=list()
        self.error_kwh_trackor=list()
        self.over_distort_trackor=list()
        self.num_move_EV_trackor=list()
        self.num_move_step_trackor=list()
        self.DiffEarlyLate_trackor=list()
        self.NevVSp_std_trackor=list()

        print(f'Training platform with {self.num_region} regions and {self.simulator.Nev} EVs initialized')


    def soft_update(self, target, source, tau):
        for target_param, source_param in zip(target.parameters(),source.parameters()):
            target_param.data.copy_((1 - tau) * target_param.data + tau * source_param.data)


    def update(self):
        self.GPU_holder=None
        for _ in range(self.update_batch):
            batch = random.sample(self.buffer,self.batch_size)
            state_batch = [trans.state for trans in batch]
            action_batch = [trans.action for trans in batch]
            reward_batch = [trans.reward for trans in batch]
            next_state_batch = [trans.next_state for trans in batch]

            CRITIC_step_index_batch=[torch.LongTensor([state[0]]) for state in state_batch]
            CRITIC_step_onehot_batch=torch.stack([F.one_hot(step_index,num_classes=self.episode_length).squeeze(0).float().to(self.device) for step_index in CRITIC_step_index_batch])# batch_size*episode_length
            CRITIC_power_need_batch=torch.stack([torch.FloatTensor([state[1]/1000000]).to(self.device) for state in state_batch])# batch_size*1
            CRITIC_num_move_batch=torch.stack([torch.FloatTensor(state[5]/100).to(self.device) for state in state_batch])# batch_size*n_grid
            CRITIC_maxmin_power_batch=torch.stack([torch.FloatTensor(np.hstack([state[4],state[5]])/10000).to(self.device) for state in state_batch])# batch_size*(2*n_grid)
            CRITIC_p_tensor_batch=torch.stack([torch.FloatTensor(state[2]/10000).to(self.device) for state in state_batch])# batch_size*n_grid
            CRITIC_od_tensor_batch=torch.stack([torch.FloatTensor(state[3]).to(self.device) for state in state_batch])# batch_size*n_grid*n_grid

            CRITIC_charge_order_batch=torch.stack([torch.FloatTensor(action[0]).to(self.device) for action in action_batch])# batch_size*n_grid
            CRITIC_move_value_batch=torch.stack([torch.FloatTensor(action[1]).to(self.device) for action in action_batch])# batch_size*n_grid

            CRITIC_next_step_index_batch=[torch.LongTensor([next_state[0]]) for next_state in next_state_batch]
            CRITIC_next_step_onehot_batch=torch.stack([F.one_hot(next_step_index,num_classes=self.episode_length).squeeze(0).float().to(self.device) for next_step_index in CRITIC_next_step_index_batch])# batch_size*episode_length
            CRITIC_next_power_need_batch=torch.stack([torch.FloatTensor([next_state[1]/1000000]).to(self.device) for next_state in next_state_batch])# batch_size*1
            CRITIC_next_num_move_batch=torch.stack([torch.FloatTensor(next_state[5]/100).to(self.device) for next_state in next_state_batch])# batch_size*n_grid
            CRITIC_next_maxmin_power_batch=torch.stack([torch.FloatTensor(np.hstack([next_state[4],next_state[5]])/10000).to(self.device) for next_state in next_state_batch])# batch_size*(2*n_grid)
            CRITIC_next_p_tensor_batch=torch.stack([torch.FloatTensor(next_state[2]/10000).to(self.device) for next_state in next_state_batch])# batch_size*n_grid
            CRITIC_next_od_tensor_batch=torch.stack([torch.FloatTensor(next_state[3]).to(self.device) for next_state in next_state_batch])# batch_size*n_grid*n_grid

            ACTOR_step_onehot_batch=CRITIC_step_onehot_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.episode_length)# batch_size*n_grid*episode_length
            ACTOR_grid_onehot_batch=torch.stack([torch.eye(self.num_region).to(self.device) for _ in range(self.batch_size)])# batch_size*n_grid*n_grid
            ACTOR_power_need_batch=CRITIC_power_need_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,1)# batch_size*n_grid*1
            ACTOR_num_move_batch=CRITIC_num_move_batch.unsqueeze(-1)# batch_size*n_grid*1
            ACTOR_maxmin_power_batch=CRITIC_maxmin_power_batch.reshape(self.batch_size,2,self.num_region).permute(0,2,1)# batch_size*n_grid*2
            ACTOR_p_tensor_batch=CRITIC_p_tensor_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.num_region)# batch_size*n_grid*n_grid
            ACTOR_od_tensor_batch=CRITIC_od_tensor_batch# batch_size*n_grid*n_grid

            ACTOR_next_step_onehot_batch=CRITIC_next_step_onehot_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.episode_length)# batch_size*n_grid*episode_length
            ACTOR_next_grid_onehot_batch=torch.stack([torch.eye(self.num_region).to(self.device) for _ in range(self.batch_size)])# batch_size*n_grid*n_grid
            ACTOR_next_power_need_batch=CRITIC_next_power_need_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,1)# batch_size*n_grid*1
            ACTOR_next_num_move_batch=CRITIC_next_num_move_batch.unsqueeze(-1)# batch_size*n_grid*1
            ACTOR_next_maxmin_power_batch=CRITIC_next_maxmin_power_batch.reshape(self.batch_size,2,self.num_region).permute(0,2,1)# batch_size*n_grid*2
            ACTOR_next_p_tensor_batch=CRITIC_next_p_tensor_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.num_region)# batch_size*n_grid*n_grid
            ACTOR_next_od_tensor_batch=CRITIC_next_od_tensor_batch# batch_size*n_grid*n_grid

            CRITIC_AGENT_step_onehot_batch=ACTOR_step_onehot_batch# batch_size*n_grid*episode_length
            CRITIC_AGENT_power_need_batch=ACTOR_power_need_batch# batch_size*n_grid*1
            CRITIC_AGENT_num_move_batch=CRITIC_num_move_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.num_region)# batch_size*n_grid*n_grid
            CRITIC_AGENT_maxmin_power_batch=CRITIC_maxmin_power_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,2*self.num_region)# batch_size*n_grid*(n_grid*2)
            CRITIC_AGENT_p_tensor_batch=ACTOR_p_tensor_batch# batch_size*n_grid*n_grid
            CRITIC_AGENT_od_tensor_batch=CRITIC_od_tensor_batch.repeat(1,self.num_region,1).reshape(self.batch_size,self.num_region,self.num_region,self.num_region)# batch_size*n_grid*n_grid*n_grid

            CRITIC_AGENT_charge_order_batch=CRITIC_charge_order_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.num_region)# batch_size*n_grid*n_grid
            CRITIC_AGENT_move_value_batch=CRITIC_move_value_batch.repeat(1,self.num_region).reshape(self.batch_size,self.num_region,self.num_region)# batch_size*n_grid*n_grid

            with torch.no_grad():
                next_obs_batch=self.represent_encoder_target(ACTOR_next_p_tensor_batch,ACTOR_next_od_tensor_batch)# batch_size*n_grid*representation_size

                next_action_batch=self.actor_target(ACTOR_next_step_onehot_batch,ACTOR_next_grid_onehot_batch,ACTOR_next_num_move_batch,ACTOR_next_power_need_batch,ACTOR_next_maxmin_power_batch,next_obs_batch)#(batch_size*n_grid*1,batch_size*n_grid*1)
                CRITIC_next_charge_order_batch=next_action_batch[0].squeeze(-1)# batch_size*n_grid
                CRITIC_next_move_value_batch=next_action_batch[1].squeeze(-1)# batch_size*n_grid

                y=torch.FloatTensor(reward_batch).to(self.device)+self.gamma*self.critic_target(CRITIC_next_step_onehot_batch,CRITIC_next_power_need_batch,CRITIC_next_p_tensor_batch,CRITIC_next_num_move_batch,CRITIC_next_maxmin_power_batch,CRITIC_next_od_tensor_batch,CRITIC_next_charge_order_batch,CRITIC_next_move_value_batch).squeeze(-1)# batch_size

            self.critic_optimizer.zero_grad()
            critic_loss=F.mse_loss(self.critic(CRITIC_step_onehot_batch,CRITIC_power_need_batch,CRITIC_p_tensor_batch,CRITIC_num_move_batch,CRITIC_maxmin_power_batch,CRITIC_od_tensor_batch,CRITIC_charge_order_batch,CRITIC_move_value_batch).squeeze(-1),y)
            critic_loss.backward()
            self.critic_optimizer.step()
            self.critic_loss_trackor.append(critic_loss.item())

            self.actor_optimizer.zero_grad()
            self.represent_encoder_optimizer.zero_grad()
            obs_batch_new=self.represent_encoder(ACTOR_p_tensor_batch,ACTOR_od_tensor_batch)# batch_size*n_grid*representation_size
            action_batch_new=self.actor(ACTOR_step_onehot_batch,ACTOR_grid_onehot_batch,ACTOR_num_move_batch,ACTOR_power_need_batch,ACTOR_maxmin_power_batch,obs_batch_new)# (batch_size*n_grid*1,batch_size*n_grid*1)
            charge_order_batch_new=action_batch_new[0].squeeze(-1)# batch_size*n_grid
            move_value_batch_new=action_batch_new[1].squeeze(-1)# batch_size*n_grid

            CRITIC_AGENT_charge_order_batch[:,torch.arange(self.num_region),torch.arange(self.num_region)]=charge_order_batch_new
            CRITIC_AGENT_move_value_batch[:,torch.arange(self.num_region),torch.arange(self.num_region)]=move_value_batch_new

            actor_loss=-self.critic(CRITIC_AGENT_step_onehot_batch,CRITIC_AGENT_power_need_batch,CRITIC_AGENT_p_tensor_batch,CRITIC_AGENT_num_move_batch,CRITIC_AGENT_maxmin_power_batch,CRITIC_AGENT_od_tensor_batch,CRITIC_AGENT_charge_order_batch,CRITIC_AGENT_move_value_batch)# batch_size*n_grid*1
            actor_loss=actor_loss.mean()
            actor_loss.backward()
            self.actor_optimizer.step()
            self.represent_encoder_optimizer.step()
            self.actor_loss_trackor.append(actor_loss.item())
            self.actor_lr_scheduler.step()

            predict_target_batch=torch.empty(self.batch_size*self.num_region,self.top_k+1).to(self.device)# (batch_size*n_grid)*(top_k+1)
            predict_target_batch[:,0]=CRITIC_next_p_tensor_batch.flatten()

            next_p_batch = torch.stack([torch.FloatTensor(trans.next_p/10000).to(self.device) for trans in batch]).to(self.device)# batch_size*n_grid
            next_p_batch = next_p_batch.repeat(1,self.num_region).reshape(self.batch_size*self.num_region,self.num_region)# (batch_size*n_grid)*n_grid
            top_k_index=torch.argsort(CRITIC_od_tensor_batch,dim=-1)[:,:,-self.top_k:].reshape(-1,self.top_k)# (batch_size*n_grid)*top_k
            predict_target_batch[:,1:]=next_p_batch[torch.arange(self.batch_size*self.num_region).unsqueeze(1),top_k_index]

            predict_target_batch=CRITIC_p_tensor_batch.flatten().unsqueeze(1)/predict_target_batch

            self.represent_encoder_optimizer.zero_grad()
            self.represent_decoder_optimizer.zero_grad()
            obs_batch_decode=self.represent_encoder(ACTOR_p_tensor_batch,ACTOR_od_tensor_batch)# batch_size*n_grid*representation_size
            predict_batch=self.represent_decoder(obs_batch_decode).reshape(-1,self.top_k+1)# (batch_size*n_grid)*(top_k+1)          

            represent_loss=F.mse_loss(predict_batch,predict_target_batch)
            represent_loss.backward()
            self.represent_encoder_optimizer.step()
            self.represent_decoder_optimizer.step()
            self.represent_loss_trackor.append(represent_loss.item())

        self.soft_update(self.critic_target, self.critic, self.tau)
        self.soft_update(self.actor_target, self.actor, self.tau)
        self.soft_update(self.represent_encoder_target, self.represent_encoder, self.tau)
        
        actor_loss_mean=np.mean(self.actor_loss_trackor[-self.update_batch:])
        critic_loss_mean=np.mean(self.critic_loss_trackor[-self.update_batch:])
        represent_loss_mean=np.mean(self.represent_loss_trackor[-self.update_batch:])
        tqdm.write(f'Update: Critic-Loss {critic_loss_mean} | Actor-Loss {actor_loss_mean} | Represent-Loss {represent_loss_mean}')

    def greedy_action(self,power_need,max_power_region,min_power_region):
        if power_need>0:
            charge_share=max_power_region/np.sum(max_power_region)
        else:
            charge_share=min_power_region/np.sum(min_power_region)

        return charge_share

    def train(self):
        for episode in tqdm(range(self.max_episode)):
            self.simulator.reset()
            current_state=self.simulator.get_state()
            arxiv_current_state=None
            reward_sum=0
            spatial_cost_sum=0
            error_ratio_sum=0
            error_kwh_sum=0
            over_distort_sum=0
            num_move_EV_sum=0
            num_move_step_sum=0
            DiffEarlyLate_sum=0
            NevVSp_std_sum=0

            for step in range(self.episode_length):
                t,power_need,p_region,od_mat,max_power_region,min_power_region,num_move_region,min_ev_power,max_ev_power=current_state
                with torch.no_grad():
                    step_index=torch.LongTensor([t]).repeat(self.num_region)
                    step_onehot=F.one_hot(step_index,num_classes=self.episode_length).float().to(self.device)# n_grid*episode_length
                    grid_onehot=torch.eye(self.num_region).to(self.device)# n_grid*n_grid

                    power_need_tensor=torch.FloatTensor([power_need/1000000]).to(self.device).repeat(self.num_region).unsqueeze(1)# n_grid*1
                    num_move=torch.FloatTensor(num_move_region/100).to(self.device).unsqueeze(1)# n_grid*1
                    maxmin_power=torch.FloatTensor(np.vstack([max_power_region,min_power_region]).T/10000).to(self.device)# n_grid*2

                    p_tensor=torch.FloatTensor(p_region/10000).to(self.device).repeat(self.num_region).reshape(self.num_region,self.num_region)# n_grid*n_grid
                    od_tensor=torch.FloatTensor(od_mat).to(self.device)# n_grid*n_grid
                    obs=self.represent_encoder(p_tensor,od_tensor)

                    action=self.actor(step_onehot,grid_onehot,power_need_tensor,num_move,maxmin_power,obs)
                    charge_order, move_value=action
                
                    charge_order = charge_order.squeeze(1).cpu().numpy()
                    move_value = move_value.squeeze(1).cpu().numpy()
                    action = (charge_order, move_value)
                    
                    charge_order = charge_order+np.random.randn(self.num_region) * self.var
                    move_value = move_value+np.random.randn(self.num_region) * self.var

                    charge_share=self.greedy_action(power_need,max_power_region,min_power_region)
                    charge_order = np.clip(charge_order,-1,1)
                    move_value = np.clip(move_value,-1,1)

                if episode > self.episodes_before_train and self.var > self.var_min:
                    self.var *= self.var_decay
                
                action_vector,num_move_EV,num_move_step,early,late,DiffEarlyLate=self.simulator.convert_action_region2ev(charge_share,charge_order,move_value,is_test=True)
                spatial_cost,error_ratio,error_kwh,over_distort,over_distort_regions,NevVSp_std,num_moving,L1,Pd1=self.simulator.step(action_vector,self.penalty_over_distort_smooth)
                

                reward=-self.penalty_error_kwh*error_kwh-self.penalty_over_distort*over_distort+self.penalty_low_distort*spatial_cost-self.penalty_NevVSp*NevVSp_std-self.penalty_DiffEarlyLate*DiffEarlyLate
                reward_sum+=reward
                spatial_cost_sum+=spatial_cost
                error_ratio_sum+=error_ratio
                error_kwh_sum+=error_kwh
                over_distort_sum+=over_distort
                num_move_EV_sum+=num_move_EV
                num_move_step_sum+=num_move_step
                DiffEarlyLate_sum+=DiffEarlyLate
                NevVSp_std_sum+=NevVSp_std

                next_state=self.simulator.get_state()
                next_p=next_state[2]

                if arxiv_current_state is not None:
                    trans = Transition(arxiv_current_state, arxiv_action, arxiv_reward, arxiv_next_state, next_p)
                    if self.buffer_pointer < self.buffer_capacity:
                        self.buffer.append(trans)
                    else:
                        self.buffer[self.buffer_pointer%self.buffer_capacity]=trans
                    
                    self.buffer_pointer += 1

                arxiv_current_state=current_state
                arxiv_action=action
                arxiv_reward=reward
                arxiv_next_state=next_state
                
                current_state=next_state

            episode_return=reward_sum/self.episode_length
            episode_spatial_cost=spatial_cost_sum/self.episode_length
            episode_error_ratio=error_ratio_sum/self.episode_length
            episode_error_kwh=error_kwh_sum*24/self.episode_length
            episode_over_distort=over_distort_sum/self.episode_length
            episode_num_move_EV=num_move_EV_sum/self.episode_length
            episode_num_move_step=num_move_step_sum/self.episode_length
            episode_DiffEarlyLate=DiffEarlyLate_sum/self.episode_length
            episode_NevVSp_std=NevVSp_std_sum/self.episode_length
            self.episode_return_trackor.append(episode_return)
            self.spatial_cost_trackor.append(episode_spatial_cost)
            self.error_ratio_trackor.append(episode_error_ratio)
            self.error_kwh_trackor.append(episode_error_kwh)
            self.over_distort_trackor.append(episode_over_distort)
            self.num_move_EV_trackor.append(episode_num_move_EV)
            self.num_move_step_trackor.append(episode_num_move_step)
            self.DiffEarlyLate_trackor.append(episode_DiffEarlyLate)
            self.NevVSp_std_trackor.append(episode_NevVSp_std)
            tqdm.write(f'Rollout {episode+1}: Return-Average {episode_return} | Spatial-Cost-Average {episode_spatial_cost} | Error-Ratio-Average {episode_error_ratio} | Error-kWh-Sum {episode_error_kwh} | Over-Distort-Average {episode_over_distort} | Num-Move-EV-Average {episode_num_move_EV} | Num-Move-Step-Average {episode_num_move_step} | DiffEarlyLate-Average {episode_DiffEarlyLate} | NevVSp_std-Average {episode_NevVSp_std}') 

            if episode >= self.episodes_before_train:
                self.update()

            # if episode >= self.episodes_before_train and (episode+1)%self.save_interval==0:
            #     self.test()
            #     self.save_models(episode+1)

            if (episode+1)%self.save_interval==0:
                self.test()
                self.save_models(episode+1)

            sys.stdout.flush()


    def test(self):
        self.simulator.reset()
        current_state=self.simulator.get_state()
        spatial_cost_sum=0
        error_ratio_sum=0
        error_kwh_sum=0
        num_move_EV_sum=0
        num_move_step_sum=0

        for step in tqdm(range(self.episode_length)):
            t,power_need,p_region,od_mat,max_power_region,min_power_region,num_move_region,min_ev_power,max_ev_power=current_state
            with torch.no_grad():
                step_index=torch.LongTensor([t]).repeat(self.num_region)
                step_onehot=F.one_hot(step_index,num_classes=self.episode_length).float().to(self.device)# n_grid*episode_length
                grid_onehot=torch.eye(self.num_region).to(self.device)# n_grid*n_grid

                power_need_tensor=torch.FloatTensor([power_need/1000000]).to(self.device).repeat(self.num_region).unsqueeze(1)# n_grid*1
                num_move=torch.FloatTensor(num_move_region/100).to(self.device).unsqueeze(1)# n_grid*1
                maxmin_power=torch.FloatTensor(np.vstack([max_power_region,min_power_region]).T/10000).to(self.device)# n_grid*2

                p_tensor=torch.FloatTensor(p_region/10000).to(self.device).repeat(self.num_region).reshape(self.num_region,self.num_region)# n_grid*n_grid
                od_tensor=torch.FloatTensor(od_mat).to(self.device)# n_grid*n_grid
                obs=self.represent_encoder(p_tensor,od_tensor)

                action=self.actor(step_onehot,grid_onehot,power_need_tensor,num_move,maxmin_power,obs)
                charge_order, move_value=action
            
                charge_order = charge_order.squeeze(1).cpu().numpy()
                move_value = move_value.squeeze(1).cpu().numpy()
                
                charge_order = charge_order+np.random.randn(self.num_region) * self.var
                move_value = move_value+np.random.randn(self.num_region) * self.var

                charge_share=self.greedy_action(power_need,max_power_region,min_power_region)
                charge_order = np.clip(charge_order,-1,1)
                move_value = np.clip(move_value,-1,1)
            
            action_vector,num_move_EV,num_move_step,early,late,DiffEarlyLate=self.simulator.convert_action_region2ev(charge_share,charge_order,move_value,is_test=True)
            spatial_cost,error_ratio,error_kwh,over_distort,over_distort_regions,NevVSp_std,num_moving,L1,Pd1=self.simulator.step(action_vector)
            spatial_cost_sum+=spatial_cost
            error_ratio_sum+=error_ratio
            error_kwh_sum+=error_kwh
            num_move_EV_sum+=num_move_EV
            num_move_step_sum+=num_move_step

            next_state=self.simulator.get_state()            
            current_state=next_state

        episode_spatial_cost=spatial_cost_sum/self.episode_length
        episode_error_ratio=error_ratio_sum/self.episode_length
        episode_error_kwh=error_kwh_sum*24/self.episode_length
        episode_num_move_EV=num_move_EV_sum/self.episode_length
        episode_num_move_step=num_move_step_sum/self.episode_length
        tqdm.write(f'Test: Spatial-Cost-Average {episode_spatial_cost} | Error-Ratio-Average {episode_error_ratio} | Error-kWh-Sum {episode_error_kwh} | Num-Move-EV-Average {episode_num_move_EV} | Num-Move-Step-Average {episode_num_move_step}')


    def save_models(self,episode):
        torch.save(self.actor.state_dict(),os.path.join(self.output_dir,f'actor_{episode}.pth'))
        torch.save(self.critic.state_dict(),os.path.join(self.output_dir,f'critic_{episode}.pth'))
        torch.save(self.represent_encoder.state_dict(),os.path.join(self.output_dir,f'represent_encoder_{episode}.pth'))
        torch.save(self.represent_decoder.state_dict(),os.path.join(self.output_dir,f'represent_decoder_{episode}.pth'))

        with open(os.path.join(self.output_dir,'critic_loss.json'),'w') as f:
            json.dump(str(self.critic_loss_trackor),f)
        with open(os.path.join(self.output_dir,'actor_loss.json'),'w') as f:
            json.dump(str(self.actor_loss_trackor),f)
        with open(os.path.join(self.output_dir,'represent_loss.json'),'w') as f:
            json.dump(str(self.represent_loss_trackor),f)
        with open(os.path.join(self.output_dir,'episode_return.json'),'w') as f:
            json.dump(str(self.episode_return_trackor),f)
        with open(os.path.join(self.output_dir,'spatial_cost.json'),'w') as f:
            json.dump(str(self.spatial_cost_trackor),f)
        with open(os.path.join(self.output_dir,'error_ratio.json'),'w') as f:
            json.dump(str(self.error_ratio_trackor),f)
        with open(os.path.join(self.output_dir,'error_kwh.json'),'w') as f:
            json.dump(str(self.error_kwh_trackor),f)
        with open(os.path.join(self.output_dir,'over_distort.json'),'w') as f:
            json.dump(str(self.over_distort_trackor),f)
        with open(os.path.join(self.output_dir,'num_move_EV.json'),'w') as f:
            json.dump(str(self.num_move_EV_trackor),f)
        with open(os.path.join(self.output_dir,'num_move_step.json'),'w') as f:
            json.dump(str(self.num_move_step_trackor),f)
        with open(os.path.join(self.output_dir,'DiffEarlyLate.json'),'w') as f:
            json.dump(str(self.DiffEarlyLate_trackor),f)
        with open(os.path.join(self.output_dir,'NevVSp_std.json'),'w') as f:
            json.dump(str(self.NevVSp_std_trackor),f)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--city', type=str, default='jinan')
    parser.add_argument('--year', type=int, default=2022)
    parser.add_argument('--max_region_distort', type=float, default=0.4)
    parser.add_argument('--episode_length', type=int, default=96)
    parser.add_argument('--max_episode', type=int, default=1500)
    parser.add_argument('--episodes_before_train', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=40)
    parser.add_argument('--buffer_capacity', type=int, default=10000)
    parser.add_argument('--save_interval', type=int, default=100)
    parser.add_argument('--actor_lr', type=float, default=0.0001)
    parser.add_argument('--actor_lr_scheduler_step_size', type=int, default=100)
    parser.add_argument('--actor_lr_scheduler_gamma', type=float, default=0.9)
    parser.add_argument('--critic_lr', type=float, default=0.001)
    parser.add_argument('--represent_lr', type=float, default=0.0001)
    parser.add_argument('--update_batch', type=int, default=10)
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--tau', type=float, default=0.01)
    parser.add_argument('--var', type=float, default=1.0)
    parser.add_argument('--var_min', type=float, default=0.05)
    parser.add_argument('--var_decay', type=float, default=0.99995)
    parser.add_argument('--penalty_error_kwh', type=float, default=2e-7)
    parser.add_argument('--penalty_over_distort_smooth', type=str, default='False')
    parser.add_argument('--penalty_over_distort', type=float, default=0.005)
    parser.add_argument('--penalty_low_distort', type=float, default=2.0)
    parser.add_argument('--penalty_NevVSp', type=float, default=0.1)
    parser.add_argument('--penalty_DiffEarlyLate', type=float, default=0.0001)
    args = parser.parse_args()

    train_platform=RL(manual_seed=args.seed,city=args.city,year=args.year,max_region_distort=args.max_region_distort,episode_length=args.episode_length,max_episode=args.max_episode,episodes_before_train=args.episodes_before_train,batch_size=args.batch_size,buffer_capacity=args.buffer_capacity,save_interval=args.save_interval,actor_lr=args.actor_lr,actor_lr_scheduler_step_size=args.actor_lr_scheduler_step_size,actor_lr_scheduler_gamma=args.actor_lr_scheduler_gamma,critic_lr=args.critic_lr,represent_lr=args.represent_lr,update_batch=args.update_batch,gamma=args.gamma,tau=args.tau,var=args.var,var_min=args.var_min,var_decay=args.var_decay,penalty_error_kwh=args.penalty_error_kwh,penalty_over_distort_smooth=args.penalty_over_distort_smooth,penalty_over_distort=args.penalty_over_distort,penalty_low_distort=args.penalty_low_distort,penalty_NevVSp=args.penalty_NevVSp,penalty_DiffEarlyLate=args.penalty_DiffEarlyLate)
    train_platform.train()

    #python train.py --seed 0 --city jinan --year 2022 --max_region_distort 0.4 --episode_length 96 --max_episode 1500 --episodes_before_train 100 --batch_size 40 --buffer_capacity 10000 --save_interval 100 --actor_lr 0.00005 --actor_lr_scheduler_step_size 200 --actor_lr_scheduler_gamma 0.9 --critic_lr 0.001 --represent_lr 0.0001 --update_batch 10 --gamma 0.95 --tau 0.01 --var 1.0 --var_min 0.05 --var_decay 0.99995 --penalty_error_kwh 2e-7 --penalty_over_distort_smooth False --penalty_over_distort 0.005 --penalty_low_distort 1.0 --penalty_NevVSp 0.1 --penalty_DiffEarlyLate 0.0001