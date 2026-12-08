import torch
from torch.autograd import Variable
from tensorboardX import SummaryWriter

from utils.myfunction import *
from utils.metrics import *
import random
import copy
from torch.utils.data import DataLoader
from collections import OrderedDict
import gc


class Engine(object):


    def __init__(self, args, clients):
        self.args = args
        self.device = args.device
        self.clients = clients
        self.n_clients = len(clients)
        self.cate_num = args.cate_num

        self.server_model_param = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}


        self.client_model_params = {}     # {user_id: {layer_name: cpu_tensor}}

        self.client_cate_count = {}

        self.sampling_rate = args.sampling_rate
        self.sample_with_replacement = False
        self.n_clients_per_round = max(1, int(self.sampling_rate * self.n_clients))
        self.rng = random.Random(42)


        self.c_round = 0
        self.hr = 0.0
        self.ndcg = 0.0

    def sample_clients(self):
        if self.sample_with_replacement:
            self.sampled_clients = self.rng.choices(self.clients, k=self.n_clients_per_round)
        else:
            self.sampled_clients = self.rng.sample(self.clients, k=self.n_clients_per_round)

    def _mix_server_and_client_params(self, user_id):


        mixed_state = {k: v.clone() for k, v in self.server_model_param.items()}


        if user_id in self.client_model_params:
            local_state = self.client_model_params[user_id]
            for key in local_state:

                if "mlp4logfeats" in key or \
                    key in ("s1", "s2", "s3", "s4") or \
                    "time_mlp" in key or \
                    "item_proj" in key:
                    mixed_state[key] = local_state[key].clone()

        return mixed_state

    def fed_train_a_round(self, round_id):

        self.sample_clients()


        round_participant_params = {}
        all_loss = {}


        worker_model = self.model
        worker_model.to(self.device)

        for user in self.sampled_clients:
            print(f"--- Training Client {user.user_id} ---")


            current_params = self._mix_server_and_client_params(user.user_id)
            worker_model.load_state_dict({k: v.to(self.device) for k, v in current_params.items()})

            u, seq, pos, neg, cate = user.sampler.nextbatch(*user.sampler.get_nextsession(user.user_id))


            u_np = np.array(u)
            seq_np = np.array(seq)
            pos_np = np.array(pos)
            neg_np = np.array(neg)
            cate_np = np.array(cate)


            flat_cate = cate_np.flatten()
            flat_cate = flat_cate[flat_cate != 0]
            if flat_cate.size > 0:

                local_counts = torch.bincount(torch.from_numpy(flat_cate).long(), minlength=self.cate_num)[:self.cate_num].float().cpu()
            else:
                local_counts = torch.zeros(self.cate_num).float().cpu()


            worker_model.train()
            optimizer = torch.optim.Adam(worker_model.parameters(), lr=self.args.lr, betas=(0.9, 0.98))

            for epoch in range(1, self.args.num_epochs + 1):
                optimizer.zero_grad()


                pos_embs, neg_embs, new_feats, cls_token = worker_model(u_np, seq_np, pos_np, neg_np, cate_np)


                mrl_loss, _, _, mrl_new_feats, time_feats = worker_model.create_mrl_loss(
                    pos_embs, neg_embs, new_feats, self.args.nesting_list, pos_np, cls_token
                )
                total_loss = mrl_loss


                total_loss.backward()
                optimizer.step()

                if epoch in [1, self.args.num_epochs]:
                    print(f"[Client {user.user_id}] Epoch {epoch} - MRL Loss: {mrl_loss.item():.4f}")

                if epoch == self.args.num_epochs:

                    if hasattr(user, 'history_old') and user.history_old is not None:
                        user.history_new = 0.5 * time_feats.detach().cpu() + 0.5 * user.history_old.cpu()
                    else:
                        user.history_new = time_feats.detach().cpu()


            latest_params_cpu = {k: v.cpu().clone() for k, v in worker_model.state_dict().items()}


            self.client_model_params[user.user_id] = latest_params_cpu
            round_participant_params[user.user_id] = latest_params_cpu
            self.client_cate_count[user.user_id] = local_counts


            del optimizer, total_loss, mrl_loss, pos_embs, neg_embs, new_feats, time_feats
            del seq_np, pos_np, neg_np, cate_np, u_np
            torch.cuda.empty_cache()
        gc.collect()


        print("Aggregating client parameters...")
        self.aggregate_clients_params(round_participant_params)

        return all_loss

    def aggregate_clients_params(self, round_user_params):


        client_params_list = list(round_user_params.values())
        client_cate_list = list(self.client_cate_count.values())
        num_clients = len(client_params_list)

        if num_clients == 0:
            return


        new_server_param = {k: torch.zeros_like(v) for k, v in self.server_model_param.items() if v.dtype.is_floating_point}


        for key in new_server_param.keys():
            if key == 'Ec.weight' or key == 'category_proto':
                continue

            for cp in client_params_list:
                new_server_param[key] += cp[key]
            new_server_param[key] /= num_clients


        Ec_server = self.server_model_param['Ec.weight'].clone()
        Ec_clients = [cp['Ec.weight'] for cp in client_params_list]

        Ec_new = self.consensus_update_Ec_with_counts(
            Ec_server=Ec_server,
            Ec_clients=Ec_clients,
            Ec_counts=client_cate_list
        )
        new_server_param['Ec.weight'] = Ec_new


        Proto_server = self.server_model_param['category_proto'].clone()
        Query_clients = [cp['category_query.weight'] for cp in client_params_list]

        Proto_new = self.build_prototypes_from_queries(
            Proto_server=Proto_server,
            Query_clients=Query_clients,
            Ec_counts=client_cate_list
        )
        new_server_param['category_proto'] = Proto_new


        for key in new_server_param.keys():
            self.server_model_param[key].copy_(new_server_param[key])


    def consensus_update_Ec_with_counts(self, Ec_server, Ec_clients, Ec_counts):
        C, D = Ec_server.shape
        Ec_clients = torch.stack(Ec_clients, dim=0)   # [N, C, D]
        Ec_counts = torch.stack(Ec_counts, dim=0).float()  # [N, C]
        Ec_new = Ec_server.clone()
        for c in range(1, C-1):
            total_counts = Ec_counts[:, c].sum()
            if total_counts == 0: continue
            w_c = Ec_counts[:, c] / (total_counts + 1e-8)
            weighted_Ec = (Ec_clients[:, c, :] * w_c.unsqueeze(-1)).sum(dim=0)
            Ec_new[c] = weighted_Ec
        return Ec_new

    def build_prototypes_from_queries(self, Proto_server, Query_clients, Ec_counts, iters=3):
        C, K, D = Proto_server.shape
        Query_clients = torch.stack(Query_clients, dim=0) # [N,C,D]
        Ec_counts = torch.stack(Ec_counts, dim=0).float() # [N,C]
        Proto_new = Proto_server.clone()

        for c in range(1, C - 1):
            Q_c = Query_clients[:, c, :]
            w_c = Ec_counts[:, c]
            total = w_c.sum()
            if total == 0: continue

            Q_c_norm = torch.nn.functional.normalize(Q_c, p=2, dim=-1)
            centroids = torch.nn.functional.normalize(Proto_server[c].clone(), p=2, dim=-1)

            for _ in range(iters):
                sim = torch.matmul(Q_c_norm, centroids.T)
                assign = sim.argmax(dim=1)
                new_centroids = []
                for k in range(K):
                    mask = (assign == k)
                    if mask.sum() == 0:
                        new_centroids.append(centroids[k])
                        continue
                    x = Q_c[mask]
                    w = w_c[mask]
                    proto_k = (x * w.unsqueeze(-1)).sum(0) / (w.sum() + 1e-8)
                    new_centroids.append(proto_k)
                centroids = torch.stack(new_centroids, dim=0)
            Proto_new[c] = centroids
        return Proto_new


    def fed_evaluate_valid(self, sampler, u, args, history):

        seq, item_index, cate = sampler.get_valid()
        if cate.ndim == 1:
            cate = cate.reshape(1, -1)


        worker_model = self.model
        worker_model.to(self.device)
        worker_model.eval()


        current_params = self.client_model_params[u]
        worker_model.load_state_dict({k: v.to(self.device) for k, v in current_params.items()})


        if isinstance(history, torch.Tensor):
            history_t = history.to(self.device)
        else:
            history_t = history


        with torch.no_grad():
            predictions = -worker_model.predict(
                user_ids=u,
                log_seqs=seq,
                item_indices=item_index,
                nesting_list=args.nesting_list,
                cate=cate,
                history_feats=history_t
            )


        predictions = predictions[0]
        rank = predictions.argsort().argsort()[0].item()

        NDCG = 0.0
        HT = 0.0

        if rank < 10:
            NDCG = 1 / np.log2(rank + 2)
            HT = 1


        del predictions
        if isinstance(history_t, torch.Tensor):
            del history_t
        torch.cuda.empty_cache()

        return NDCG, HT


    def fed_evaluate_test(self, sampler, u, args, history):

        seq, item_index, cate = sampler.get_test()
        if cate.ndim == 1:
            cate = cate.reshape(1, -1)


        worker_model = self.model
        worker_model.to(self.device)
        worker_model.eval()


        current_params = self.client_model_params[u]
        worker_model.load_state_dict({k: v.to(self.device) for k, v in current_params.items()})


        if isinstance(history, torch.Tensor):
            history_t = history.to(self.device)
        else:
            history_t = history


        with torch.no_grad():
            predictions = -worker_model.predict(
                user_ids=u,
                log_seqs=seq,
                item_indices=item_index,
                nesting_list=args.nesting_list,
                cate=cate,
                history_feats=history_t
            )


        predictions = predictions[0]
        rank = predictions.argsort().argsort()[0].item()

        NDCG = 0.0
        HT = 0.0

        if rank < 10:
            NDCG = 1 / np.log2(rank + 2)
            HT = 1


        del predictions
        if isinstance(history_t, torch.Tensor):
            del history_t
        torch.cuda.empty_cache()

        return NDCG, HT
