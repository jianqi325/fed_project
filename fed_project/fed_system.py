import torch
import torch.nn.functional as F
import torch.optim as optim
import copy

class FederatedClient:
    def __init__(self, client_id, meta_data, model_cls, args):
        self.id = client_id
        self.meta_data = meta_data
        self.args = args
        self.device = args['device']
        # 初始化本地模型
        self.model = model_cls(args).to(self.device)

    def train_epoch(self, global_state_dict, adj_tensor, text_embs):
        """MAML + DP 本地更新流程"""
        self.model.load_state_dict(global_state_dict)
        
        # 1. Inner Loop (Support Set)
        for _ in range(self.args['inner_steps']):
            opt_inner = optim.SGD(self.model.parameters(), lr=self.args['inner_lr'])
            self.model.train()
            loss = 0
            # 简单的 Batch 处理
            for item_id, rating in self.meta_data['support']:
                u_e, i_e, _ = self.model(adj_tensor, text_embs)
                pred = self.model.predict_score(u_e, i_e, self.id, item_id)
                loss += F.mse_loss(pred, torch.tensor(float(rating)).to(self.device))
            
            if len(self.meta_data['support']) > 0:
                loss /= len(self.meta_data['support'])
                opt_inner.zero_grad()
                loss.backward()
                opt_inner.step()

        # 2. Outer Loop (Query Set) - 计算需要上传的梯度
        opt_outer = optim.SGD(self.model.parameters(), lr=self.args['outer_lr'])
        self.model.train()
        loss_query = 0
        valid_cnt = 0
        
        for item_id, rating in self.meta_data['query']:
            u_e, i_e, _ = self.model(adj_tensor, text_embs)
            pred = self.model.predict_score(u_e, i_e, self.id, item_id)
            loss_query += F.mse_loss(pred, torch.tensor(float(rating)).to(self.device))
            valid_cnt += 1
            
        grads_to_upload = {}
        if valid_cnt > 0:
            loss_query /= valid_cnt
            opt_outer.zero_grad()
            loss_query.backward()
            
            # 3. 差分隐私 (DP): 裁剪 + 加噪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args['dp_clip'])
            noise_std = self.args['dp_sigma'] * self.args['dp_clip']
            
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    noise = torch.normal(0, noise_std, size=param.grad.shape).to(self.device)
                    grads_to_upload[name] = param.grad + noise
                    
            return grads_to_upload, loss_query.item()
        return None, 0.0

class FederatedServer:
    def __init__(self, model_cls, args):
        self.global_model = model_cls(args).to(args['device'])
        self.optimizer = optim.SGD(self.global_model.parameters(), lr=args['server_lr'])

    def aggregate(self, client_grads_list):
        if not client_grads_list: return
        
        # 平均梯度
        avg_grads = {}
        for k in client_grads_list[0].keys():
            avg_grads[k] = torch.stack([g[k] for g in client_grads_list]).mean(dim=0)
            
        # 更新全局模型
        self.optimizer.zero_grad()
        for name, param in self.global_model.named_parameters():
            if name in avg_grads:
                param.grad = avg_grads[name]
        self.optimizer.step()