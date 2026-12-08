from abc import ABC, abstractmethod
import copy
import os
import time
import random
from collections import OrderedDict

from copy import deepcopy
import torch
import numpy as np
import numpy.linalg as LA
import logging
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering

from utils.args import *
from utils.myfunction import *

class Aggregator(ABC):
    def __init__(
            self,
            clients,
            log_freq,
            global_model,
            args,
            sampling_rate=1.,
            sample_with_replacement=False,

            verbose=0,
            seed=None,

            **kwargs
    ):

        rng_seed = (seed if (seed is not None and seed >= 0) else int(time.time()))
        self.rng = random.Random(rng_seed)
        self.np_rng = np.random.default_rng(rng_seed)
        self.args = args


        self.clients = clients

        self.device = args.device

        self.log_freq = log_freq
        self.verbose = verbose
        self.global_model = global_model

        self.n_clients = len(clients)


        self.sampling_rate = sampling_rate
        self.sample_with_replacement = sample_with_replacement
        self.n_clients_per_round = max(1, int(self.sampling_rate * self.n_clients))
        self.sampled_clients = list()

        self.c_round = 0
        self.hr = 0.0
        self.ndcg = 0.0
        self.whether_end = 0

    @abstractmethod
    def mix(self):
        pass

    @abstractmethod
    def update_clients(self):
        pass

    def update_test_clients(self):
        for client in self.test_clients:
            copy_model(target=client.feature_extractor, source=self.global_model)

        for client in self.test_clients:
            client.update_sample_weights()
            client.update_learners_weights()


    def write_logs(self):
        for global_logger, clients in [
            (self.global_train_logger, self.clients),
            (self.global_test_logger, self.test_clients)
        ]:
            if len(clients) == 0 :
                continue

            global_train_loss = 0.
            global_train_acc = 0.
            global_test_loss = 0.
            global_test_acc = 0.

            total_n_samples = 0
            total_n_test_samples = 0
            for client_id, client in enumerate(clients):
                train_loss, train_acc, test_loss, test_acc = client.write_logs()
                if self.verbose > 1:
                    print("Single client information * " * 30)
                    print(f"Client {client_id}..")

                    with np.printoptions(precision=3, suppress=True):
                        print("Pi: ", client.learners_weights.numpy())

                    print(f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc * 100:.3f}%|", end="")
                    print(f"Test Loss: {test_loss:.3f} | Test Acc: {test_acc * 100:.3f}% |")

                global_train_loss += train_loss * client.n_train_samples
                global_train_acc += train_acc * client.n_train_samples
                global_test_loss += test_loss * client.n_test_samples
                global_test_acc += test_acc * client.n_test_samples

                total_n_samples += client.n_train_samples
                total_n_test_samples += client.n_test_samples

            global_train_loss /= total_n_samples
            global_test_loss /= total_n_test_samples
            global_train_acc /= total_n_samples
            global_test_acc /= total_n_test_samples

            if self.verbose > 0:
                print("Global information + " * 30)
                print("Global..")
                print(f"Train Loss: {global_train_loss:.3f} | Train Acc: {global_train_acc * 100:.3f}% |", end="")
                print(f"Test Loss: {global_test_loss:.3f} | Test Acc: {global_test_acc * 100:.3f}% |")
                print("+" * 50)

            global_logger.add_scalar("Train/Loss", global_train_loss, self.c_round)
            global_logger.add_scalar("Train/Metric", global_train_acc, self.c_round)
            global_logger.add_scalar("Test/Loss", global_test_loss, self.c_round)
            global_logger.add_scalar("Test/Metric", global_test_acc, self.c_round)

            if self.verbose > 0:
                print("#" * 80)

    def sample_clients(self):
        """
        sample a list of clients without repetition

        """
        if self.sample_with_replacement:
            self.sampled_clients = \
                self.rng.choices(
                    population=self.clients,
                    k=self.n_clients_per_round,
                )
        else:
            self.sampled_clients = self.rng.sample(self.clients, k=self.n_clients_per_round)


class CentralizedAggregator(Aggregator):


    def mix(self):


        self.sample_clients()

        for client in self.sampled_clients:
            print(f"this client id is {client.user_id}")
            if self.args.method == 'my':
                client.step()
            else:
                client.step_nom()

        average_model(self.sampled_clients, target_model=self.global_model)


        self.update_clients()

        self.c_round += 1


    def update_clients(self):
        feats_dict = {}
        feats_vectors = []
        client_vectors = []
        session_dict = {}


        for idx, client in enumerate(self.clients):
            client.store_params()
            if self.args.method == "my" and self.c_round % self.args.update_round == 0:

                partial_copy_model(target=client.feature_extractor, source=self.global_model)


            elif self.args.method == "base":

                copy_model(target=client.feature_extractor, source=self.global_model)


            print("Distribution complete")

    def cosine_similarity(self, param1, param2):

        return torch.nn.functional.cosine_similarity(param1.unsqueeze(0), param2.unsqueeze(0)).item()
