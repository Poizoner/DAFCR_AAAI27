import torch
import time
import numpy as np
from copy import deepcopy
from utils.myfunction import *
from sklearn.metrics.pairwise import cosine_similarity

class client():
    def __init__(
            self,
            user_id,
            data,
            all_item_ts,
            local_steps,
            args,
            KB_global=False,
            Distillation=False


    ):


        self.user_id = user_id
        self.local_steps = local_steps
        self.args = args
        self.nesting_list = args.nesting_list
        self.train_session_count = data['train']['session_id'].nunique()
        self.all_item_ts = all_item_ts
        self.sampler = mysampler(data, all_item_ts, args)
        self.model_params = None
        self.history_new = torch.zeros(1, 1, 8).to(args.device)
        self.history_old = torch.zeros(1, 1, 8).to(args.device)
        self.KB = {}
        self.user_session = set(data['train']['session_id'].unique())
        self.session_id = None
        self.pos = None
        self.neg = None
        self.seq = None
        self.com_feats = None
        self.test_hr = 0.0
        self.test_ndcg = 0.0
        self.other_feats = None


        if data['test'].empty:
            self.have_test = False
        else:
            self.have_test = True

        if data['valid'].empty:
            self.have_valid = False
        else:
            self.have_valid = True


    def store_params(self):
        self.model_params = self.feature_extractor.state_dict()
        print(f"The feature parameters for client {self.user_id} have been stored for this round")

        return


    def step(self):

        self.feature_extractor.to(self.args.device)


        epoch_start_idx = 1
        bce_criterion = torch.nn.BCEWithLogitsLoss()

        mse_criterion = torch.nn.MSELoss()
        adam_optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=self.args.lr, betas=(0.9, 0.98))
        transformer_params = []
        mlp_params = []

        for name, param in self.feature_extractor.named_parameters():
            if 'mlp4logfeats' in name:
                mlp_params.append(param)
            else:
                transformer_params.append(param)

        num_batch = (len(self.sampler.train['session_id'].unique()) - 1) // self.args.batch_size + 1


        self.session_id, seq, pos, neg = self.sampler.nextbatch(*self.sampler.get_nextsession(self.user_id))


        u = self.user_id
        u, seq, pos, neg = np.array(u), np.array(seq), np.array(pos), np.array(neg)


        model_params_temple = self.feature_extractor.state_dict()
        if self.model_params != None:
            self.feature_extractor.load_state_dict(self.model_params)

            with torch.no_grad():
                old_log_feats = self.feature_extractor.log2feats(seq)
                old_feats = self.feature_extractor.mlp4logfeats(old_log_feats)
                old_feats = torch.nn.functional.normalize(old_feats, dim=-1)

            self.feature_extractor.load_state_dict(model_params_temple)


            self.feature_extractor.train()  # enable model training
            for epoch in range(epoch_start_idx, self.args.num_epochs + 1):


                pos_embs, neg_embs, new_feats = self.feature_extractor(u, seq, pos, neg)

                mrl_loss, _, _ = self.feature_extractor.create_mrl_loss(pos_embs, neg_embs, new_feats, self.nesting_list, pos)
                print(f"mrl_loss:{mrl_loss}")

                for param in self.feature_extractor.item_emb.parameters(): mrl_loss += self.args.l2_emb * torch.norm(
                    param)
                distillation_loss = 0
                distill_dims = self.args.nesting_list[:2]
                for dim in distill_dims:
                    distillation_loss += mse_criterion(
                        new_feats[:, :dim],
                        old_feats[:, :dim].detach()
                    )

                distillation_loss = mse_criterion(new_feats, old_feats.detach())

                with torch.no_grad():
                    ratio = mrl_loss.item() / (distillation_loss.item() + 1e-8)


                scaled_distill_loss = min(ratio, self.args.distil_para) * distillation_loss

                total_loss = mrl_loss + self.args.distillation_weight * scaled_distill_loss


                total_loss.backward()

                adam_optimizer.step()

                if epoch == 1 or epoch ==self.args.num_epochs:
                    print("loss in client{}, epoch {} session {}: {},{}".format(self.user_id, epoch, self.train_session_count,
                                                                         mrl_loss.item(), distillation_loss))

                if epoch == self.args.num_epochs:
                    self.com_feats = new_feats

        else:
            self.feature_extractor.train()  # enable model training
            for epoch in range(epoch_start_idx, self.args.num_epochs + 1):

                pos_embs, neg_embs, new_feats = self.feature_extractor(u, seq, pos, neg)

                mrl_loss, _, _ =self.feature_extractor.create_mrl_loss(pos_embs, neg_embs, new_feats, self.nesting_list,pos)
                print(f"mrl_loss:{mrl_loss}")

                adam_optimizer.zero_grad()
                indices = np.where(pos != 0)

                for param in self.feature_extractor.item_emb.parameters(): mrl_loss += self.args.l2_emb * torch.norm(
                    param)
                mrl_loss.backward()
                adam_optimizer.step()
                if epoch == 1 or epoch == self.args.num_epochs:
                    print("loss in client{}, epoch {} session {}: {}".format(self.user_id, epoch,
                                                                         self.train_session_count,
                                                                         mrl_loss.item()))
                if epoch == self.args.num_epochs:
                    with torch.no_grad():
                        self.com_feats = self.feature_extractor.log2feats(seq)

        self.feature_extractor.to("cpu")


        return

    def step_nom(self):
        self.feature_extractor.to(self.args.device)


        epoch_start_idx = 1
        bce_criterion = torch.nn.BCEWithLogitsLoss()
        adam_optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=self.args.lr, betas=(0.9, 0.98))

        best_val_ndcg, best_val_hr = 0.0, 0.0
        best_test_ndcg, best_test_hr = 0.0, 0.0
        num_batch = (len(self.sampler.train['session_id'].unique()) - 1) // self.args.batch_size + 1


        T = 0.0
        t0 = time.time()
        self.session_id, seq, pos, neg = self.sampler.nextbatch(*self.sampler.get_nextsession(self.user_id))

        u = self.user_id
        u, seq, pos, neg = np.array(u), np.array(seq), np.array(pos), np.array(neg)
        self.feature_extractor.train()  # enable model training
        for epoch in range(epoch_start_idx, self.args.num_epochs + 1):

            pos_logits, neg_logits, _ = self.feature_extractor(u, seq, pos, neg)
            pos_labels, neg_labels = (torch.ones(pos_logits.shape, device=self.args.device),
                                      torch.zeros(neg_logits.shape, device=self.args.device))

            assert not torch.isnan(pos_labels).any(), "pos_labels contains NaN!"
            assert not torch.isinf(pos_labels).any(), "pos_labels contains Inf!"
            assert (pos_labels >= 0).all() and (pos_labels <= 1).all(), "Invalid pos_labels!"
            adam_optimizer.zero_grad()
            indices = np.where(pos != 0)

            loss = bce_criterion(pos_logits[indices], pos_labels[indices])
            loss += bce_criterion(neg_logits[indices], neg_labels[indices])
            for param in self.feature_extractor.item_emb.parameters(): loss += self.args.l2_emb * torch.norm(param)


            loss.backward()
            adam_optimizer.step()


            if epoch % 1 == 0:
                print("loss in client{}, epoch {} session {}: {}".format(self.user_id, epoch, self.train_session_count,
                                                                     loss.item()))


    def write_logs(self):
        return
