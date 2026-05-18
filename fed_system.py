import torch
import torch.nn.functional as F
import torch.optim as optim


class FederatedClient:
    def __init__(self, client_id, meta_data, model_cls, args):
        self.id = client_id
        self.meta_data = meta_data
        self.args = args
        self.device = args["device"]
        self.model = model_cls(args).to(self.device)

    def _batch(self, interactions):
        item_ids = torch.tensor(
            [item_id for item_id, _ in interactions],
            dtype=torch.long,
            device=self.device,
        )
        ratings = torch.tensor(
            [float(rating) for _, rating in interactions],
            dtype=torch.float32,
            device=self.device,
        )
        user_ids = torch.full_like(item_ids, self.id)
        return user_ids, item_ids, ratings

    def train_epoch(self, global_state_dict, adj_tensor, text_embs):
        """Run a local MAML-style support/query update and upload DP gradients."""
        self.model.load_state_dict(global_state_dict)
        self.model.train()

        support = self.meta_data.get("support", [])
        for _ in range(self.args["inner_steps"]):
            if not support:
                break

            user_ids, item_ids, ratings = self._batch(support)
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.args["inner_lr"],
                weight_decay=self.args.get("weight_decay", 0.0),
            )
            optimizer.zero_grad(set_to_none=True)
            user_embs, item_embs, _ = self.model(adj_tensor, text_embs)
            preds = self.model.predict_score(user_embs, item_embs, user_ids, item_ids)
            loss = F.mse_loss(preds, ratings)
            loss.backward()
            optimizer.step()

        query = self.meta_data.get("query", [])
        if not query:
            return None, 0.0

        user_ids, item_ids, ratings = self._batch(query)
        self.model.zero_grad(set_to_none=True)
        user_embs, item_embs, _ = self.model(adj_tensor, text_embs)
        preds = self.model.predict_score(user_embs, item_embs, user_ids, item_ids)
        loss_query = F.mse_loss(preds, ratings)
        loss_query.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args["dp_clip"])
        noise_std = self.args["dp_sigma"] * self.args["dp_clip"]

        grads_to_upload = {}
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            if noise_std > 0:
                grad = grad + torch.normal(
                    mean=0.0,
                    std=noise_std,
                    size=grad.shape,
                    device=self.device,
                )
            grads_to_upload[name] = grad.clone()

        return grads_to_upload, float(loss_query.detach().cpu())


class FederatedServer:
    def __init__(self, model_cls, args):
        self.global_model = model_cls(args).to(args["device"])
        self.optimizer = optim.SGD(
            self.global_model.parameters(),
            lr=args["server_lr"],
            weight_decay=args.get("weight_decay", 0.0),
        )

    def aggregate(self, client_grads_list):
        if not client_grads_list:
            return 0

        shared_keys = set(client_grads_list[0].keys())
        for client_grads in client_grads_list[1:]:
            shared_keys &= set(client_grads.keys())

        avg_grads = {
            key: torch.stack([client_grads[key] for client_grads in client_grads_list]).mean(dim=0)
            for key in shared_keys
        }

        self.optimizer.zero_grad(set_to_none=True)
        for name, param in self.global_model.named_parameters():
            if name in avg_grads:
                param.grad = avg_grads[name].to(param.device).clone()
        self.optimizer.step()

        return len(client_grads_list)
