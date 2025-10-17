import os
import pickle
import random
import numpy as np

class env():
    def __init__(self,city,year,episode_length=96,battery_size = 60,max_power=10,max_region_distort=0.4,F_rate=1,manual_seed=0):
        self.city = city
        self.year = year
        self.episode_length = episode_length
        
        self.L = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','L_new.npy'))
        self.ODmat = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','ODmat.npy'))
        self.Pd = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','P_d.npy'))
        # self.Pd_raw = self.Pd.copy()
        self.move_length = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','move_length.npy'))
        self.move_before = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','move_before.npy'))
        self.move_after = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','move_after.npy'))
        self.adjustable_late = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','adjustable_late.npy'))
        self.adjustable_early = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','adjustable_early.npy'))
        self.consumption = np.sum(self.Pd,axis=1)*0.25

        self.P_ori = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','P_ori.npy'))
        self.tgt = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','tgt.npy'))
        self.solar = self.tgt - self.tgt[0]
        self.F = np.ones((self.episode_length,)) * F_rate * self.tgt[0] 
        self.req = np.sum(self.P_ori,axis=0)

        assert np.sum(self.Pd) + np.sum(self.req) - np.sum(self.tgt) < 1e-5

        self.Nev = self.Pd.shape[0]
        self.ev_index=np.arange(0,self.Nev)
        self.ev_soc_init = np.ones((self.Nev)) * 0.3 * battery_size  ## 初始30%电，单位kwh
        self.ev_soc = self.ev_soc_init

        self.t = 0

        self.N_reg = self.P_ori.shape[0]
        self.battery_size = battery_size  ## 选择为60kwh
        self.max_power = max_power  ## 选择为10kw/h
        self.BASE = (400000000 if city=='beijing' else 0)
        self.max_region_distort = max_region_distort

        self.ev_ids_adjusted=dict()
        for region_id in range(self.N_reg):
            self.ev_ids_adjusted[region_id]=set()

        L_t1=self.L[:,0].astype(np.int64)
        self.L_index = {i:list() for i in range(self.N_reg)}
        for i in range(self.Nev):
            self.L_index[L_t1[i]].append(i)

        random.seed(manual_seed)


    def reset(self):
        self.L = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','L_new.npy'))
        self.Pd = np.load(os.path.join('..','..',f'data_{self.city}_{self.year}','P_d.npy'))
        self.Pd = self.Pd[:self.Nev,:]

        self.t = 0
        self.ev_soc = self.ev_soc_init

        self.ev_ids_adjusted=dict()
        for region_id in range(self.N_reg):
            self.ev_ids_adjusted[region_id]=set()

        L_t1=self.L[:,0].astype(np.int64)
        self.L_index = {i:list() for i in range(self.N_reg)}
        for i in range(self.Nev):
            self.L_index[L_t1[i]].append(i)

    
    def get_power_ev(self):
        # 不考虑一天过后电量恢复初始值，最小电量为cousumption
        t = (self.t) % self.episode_length

        min_soc = self.consumption
        max_soc = self.battery_size

        self.max_power_ev_raw = np.clip(max_soc - self.ev_soc, -self.max_power * 0.25, self.max_power * 0.25)
        self.min_power_ev_raw = np.clip(min_soc - self.ev_soc, -self.max_power * 0.25, self.max_power * 0.25)

        self.move_mask = (self.Pd[:,t]== 0)
        self.max_power_ev = 4*self.move_mask*self.max_power_ev_raw
        self.min_power_ev = 4*self.move_mask*self.min_power_ev_raw
    
    
    def get_power_region(self):
        t = (self.t) % self.episode_length

        max_power_region=np.zeros(self.N_reg)
        min_power_region=np.zeros(self.N_reg)
        num_move_region=np.zeros(self.N_reg)

        for region_id in range(self.N_reg):
            ev_ids = np.array(self.L_index[region_id])
            if len(ev_ids)==0:
                continue

            max_power_region[region_id]=np.sum(self.max_power_ev[ev_ids])
            min_power_region[region_id]=np.sum(self.min_power_ev[ev_ids])
            num_move_region[region_id]=np.sum(self.move_mask[ev_ids]==0)

        self.max_power_region=np.minimum(max_power_region,self.P_ori[:,t]*self.max_region_distort)
        self.min_power_region=np.maximum(min_power_region,-self.P_ori[:,t]*self.max_region_distort)
        self.num_move_region=num_move_region

        return min_power_region,max_power_region
    

    def get_state(self):
        t = (self.t) % self.episode_length
        
        power_need=self.tgt[t]-self.req[t]
        p_region=self.P_ori[:,t]
        od_mat=self.ODmat[t,:,:]
        self.get_power_ev()
        min_ev_power,max_ev_power=self.get_power_region()

        return t,power_need,p_region,od_mat,self.max_power_region,self.min_power_region,self.num_move_region,min_ev_power,max_ev_power


    def convert_action_region2ev(self,charge_share_region,charge_order_region,move_value_region,is_test=False):
        def custom_sort(sequence,param):
            """
            Sorts the given sequence based on the provided parameter.
            -1: Ascending order
            1: Descending order
            0: Random order
            -1 to 0: Mix of ascending and random
            0 to 1: Mix of descending and random
            """
            sequence = np.array(sequence)
            if param == 1:
                # Sort in descending order
                return np.argsort(-sequence)
            elif param == -1:
                # Sort in ascending order
                return np.argsort(sequence)
            elif param == 0:
                # Random order
                index = np.arange(len(sequence))
                random.shuffle(index)
                return index
            else:
                if param > 0:
                    sorted_index = np.argsort(-sequence)
                else:
                    sorted_index = np.argsort(sequence)
                
                # Determine the number of elements to shuffle based on the absolute value of the parameter
                num_to_shuffle = int(len(sequence) * (1-abs(param)))
                if num_to_shuffle > 0:
                    indices_to_shuffle = np.array(random.sample(range(len(sequence)), num_to_shuffle))
                    data_to_shuffle = sorted_index[indices_to_shuffle]
                    random.shuffle(data_to_shuffle)
                    sorted_index[indices_to_shuffle]=data_to_shuffle

                return sorted_index
            
        def map_x_to_y(x):
            if -1 <= x < -0.7778:
                return -4
            elif -0.7778 <= x < -0.5556:
                return -3
            elif -0.5556 <= x < -0.3333:
                return -2
            elif -0.3333 <= x < -0.1111:
                return -1
            elif -0.1111 <= x <= 0.1111:
                return 0
            elif 0.1111 < x <= 0.3333:
                return 1
            elif 0.3333 < x <= 0.5556:
                return 2
            elif 0.5556 < x <= 0.7778:
                return 3
            elif 0.7778 < x <= 1:
                return 4
            
        def circular_slice(row, start, end):
            if start < end:
                return self.Pd[row,start:end].copy()
            else:
                return np.hstack((self.Pd[row,start:].copy(), self.Pd[row,:end].copy()))
            
        def circular_assign_scalar(row, start, end, value):
            if start < end:
                self.Pd[row,start:end] = value
            else:
                self.Pd[row,start:] = value
                self.Pd[row,:end] = value

        def circular_assign_matrix(row, start, end, value_matrix):
            n_cols = self.Pd[row].shape[1]

            if start < end:
                self.Pd[row, start:end] = value_matrix
            else:
                self.Pd[row, start:n_cols] = value_matrix[:, :n_cols-start]
                self.Pd[row, :end] = value_matrix[:, n_cols-start:]
                    
        t = (self.t) % self.episode_length

        early=np.zeros((self.Nev))
        late=np.zeros((self.Nev))

        num_move_EV=0
        num_move_step=0

        L_t4=self.L[:,(t+4)%self.episode_length].astype(np.int64)
        self.L_index_4 = {i:list() for i in range(self.N_reg)}
        for i in range(self.Nev):
            self.L_index_4[L_t4[i]].append(i)

        for region_id in range(self.N_reg):
            ev_ids = np.array(self.L_index_4[region_id])
            if len(ev_ids)==0:
                continue

            soc_ev=self.ev_soc[ev_ids]

            adjust_steps=map_x_to_y(move_value_region[region_id])
            if adjust_steps>0:
                ev_ids_adjust=ev_ids[self.adjustable_late[ev_ids,(t+4)%self.episode_length]>=adjust_steps]
                if len(ev_ids_adjust)==0:
                    continue

                moving_len=self.move_length[ev_ids_adjust,(t+4)%self.episode_length]
                max_moving_len=np.max(moving_len)

                for length in range(1,max_moving_len+1):
                    ev_ids_thislength=ev_ids_adjust[moving_len==length]

                    Pd_memory=circular_slice(ev_ids_thislength,(t+4)%self.episode_length,(t+4+length)%self.episode_length)
                    circular_assign_scalar(ev_ids_thislength,(t+4)%self.episode_length,(t+4+length)%self.episode_length,0)
                    circular_assign_matrix(ev_ids_thislength,(t+4+adjust_steps)%self.episode_length,(t+4+adjust_steps+length)%self.episode_length,Pd_memory)

                for index in range(adjust_steps):
                    self.L[ev_ids_adjust,(t+4+moving_len+index)%self.episode_length]=region_id

                former_move=self.move_before[ev_ids_adjust,(t+4)%self.episode_length]
                with_former_move_index=(former_move!=-1)
                self.adjustable_late[ev_ids_adjust[with_former_move_index],former_move[with_former_move_index]]+=adjust_steps

                next_move=self.move_after[ev_ids_adjust,(t+4)%self.episode_length]
                with_next_move_index=(next_move!=-1)
                self.adjustable_early[ev_ids_adjust[with_next_move_index],next_move[with_next_move_index]]-=adjust_steps

                num_move_EV+=len(ev_ids_adjust)
                num_move_step+=(len(ev_ids_adjust)*adjust_steps)

                late[ev_ids_adjust]=adjust_steps

            elif adjust_steps<0:
                ev_ids_adjust=ev_ids[self.adjustable_early[ev_ids,(t+4)%self.episode_length]>=(-adjust_steps)]
                if len(ev_ids_adjust)==0:
                    continue

                moving_len=self.move_length[ev_ids_adjust,(t+4)%self.episode_length]
                max_moving_len=np.max(moving_len)

                for length in range(1,max_moving_len+1):
                    ev_ids_thislength=ev_ids_adjust[moving_len==length]

                    Pd_memory=circular_slice(ev_ids_thislength,(t+4)%self.episode_length,(t+4+length)%self.episode_length)
                    circular_assign_scalar(ev_ids_thislength,(t+4)%self.episode_length,(t+4+length)%self.episode_length,0)
                    circular_assign_matrix(ev_ids_thislength,(t+4+adjust_steps)%self.episode_length,(t+4+adjust_steps+length)%self.episode_length,Pd_memory)

                next_region_id=self.L[ev_ids_adjust,(t+4+moving_len)%self.episode_length]
                for index in range(-adjust_steps):
                    self.L[ev_ids_adjust,(t+4+moving_len-index-1)%self.episode_length]=next_region_id

                num_move_EV+=len(ev_ids_adjust)
                num_move_step+=(len(ev_ids_adjust)*adjust_steps)

                former_move=self.move_before[ev_ids_adjust,(t+4)%self.episode_length]
                with_former_move_index=(former_move!=-1)
                self.adjustable_late[ev_ids_adjust[with_former_move_index],former_move[with_former_move_index]]+=adjust_steps

                next_move=self.move_after[ev_ids_adjust,(t+4)%self.episode_length]
                with_next_move_index=(next_move!=-1)
                self.adjustable_early[ev_ids_adjust[with_next_move_index],next_move[with_next_move_index]]-=adjust_steps

                num_move_EV+=len(ev_ids_adjust)
                num_move_step+=(len(ev_ids_adjust)*adjust_steps)

                early[ev_ids_adjust]=adjust_steps

            else:
                pass

        self.get_power_ev()
        self.get_power_region()

        power_need=self.tgt[t]-self.req[t]
        charge_share_region=charge_share_region/np.sum(charge_share_region)
        power_need_region=power_need*charge_share_region

        if is_test:
            power_need_region=np.clip(power_need_region,self.min_power_region,self.max_power_region)
        
        action=np.zeros((self.Nev))
        for region_id in range(self.N_reg):
            ev_ids = np.array(self.L_index[region_id])
            if len(ev_ids)==0:
                continue

            soc_ev=self.ev_soc[ev_ids]
            order=custom_sort(soc_ev,charge_order_region[region_id])
            ev_ids=np.array(ev_ids)[order]

            power_evs=np.clip(power_need_region[region_id],self.min_power_ev[ev_ids],self.max_power_ev[ev_ids])
            power_sum=np.cumsum(power_evs)

            try:
                k=np.where(np.abs(power_sum)>np.abs(power_need_region[region_id]))[0][0]
            except:
                k=len(power_evs)

            action[ev_ids[:k]]=power_evs[:k]

        DiffEarlyLate=np.abs(np.sum(early)-np.sum(late))

        return action,num_move_EV,num_move_step,early,late,DiffEarlyLate
    

    def step(self,action,is_smooth=False):
        t = (self.t) % self.episode_length

        self.t += 1
        self.ev_soc = self.ev_soc - self.Pd[:,t] * 0.25 + action * 0.25

        spatial_cost = 0
        P_region = np.zeros((self.N_reg))
        for region_id in range(self.N_reg):
            ev_ids = np.array(self.L_index[region_id])
            if len(ev_ids)==0:
                continue

            P_region[region_id] = np.sum(action[ev_ids])

        over_distort = 0
        over_distort_regions=list()
        for region_id in range(self.N_reg):
            spatial_distort = np.abs(P_region[region_id] / self.P_ori[region_id,t])
            spatial_cost += spatial_distort
            if spatial_distort > self.max_region_distort:
                if is_smooth:
                    over_distort += (spatial_distort - self.max_region_distort)
                else:
                    over_distort += 1
                over_distort_regions.append(region_id)

        spatial_cost = spatial_cost / self.N_reg

        error=np.sum(action)+self.req[t]-self.tgt[t]
        error_ratio=np.abs(error/self.tgt[t])

        if error<0:
            error_kwh=0
        else:
            error_kwh=error

        L_t1=self.L[:,self.t % self.episode_length].astype(np.int64)
        self.L_index = {i:list() for i in range(self.N_reg)}
        for i in range(self.Nev):
            self.L_index[L_t1[i]].append(i)

        num_moving=np.sum(self.Pd[:,t]>0)

        moving_ev=set(np.where(self.Pd[:,self.t % self.episode_length]>0)[0])
        num_ev=np.array([len(set(self.L_index[j])-moving_ev) for j in range(self.N_reg)])
        NevVSp=np.log2(num_ev/self.P_ori[:,self.t % self.episode_length])
        NevVSp[NevVSp==-np.inf] = -10
        NevVSp_std=np.std(NevVSp)

        return spatial_cost,error_ratio,error_kwh,over_distort,over_distort_regions,NevVSp_std,num_moving,self.L_index,self.Pd[:,self.t % self.episode_length]


if __name__ == "__main__":
    my_env=env()
    my_env.reset()
    print(my_env.get_state())