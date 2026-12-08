import copy
from tqdm import tqdm
import time
import torch
import pandas as pd
import numpy as np
import datetime
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4"
from utils.args import *
from client import *
from aggreator import *
from mlp import *
import os
import logging


def init_client(args_):


    print("===> Building data iterators..")
    log, purchases, test = None, None, None


    test = pd.read_hdf("session_data/MovieLens/MovieLens32M.hdf", key="test")
    train = pd.read_hdf("session_data/MovieLens/MovieLens32M.hdf", key="train")
    valid = pd.read_hdf("session_data/MovieLens/MovieLens32M.hdf", key="valid")

    train_item = set(train['item_id'].unique())
    valid_item = set(valid['item_id'].unique())
    test_item = set(test['item_id'].unique())

    all_item_ts = set(train_item | valid_item | test_item)
    print(len(all_item_ts))
    print(len(train))


    print("Dataset loaded")

    print("======> Initializing clients..")
    clients = []
    for client_id in list(train.user_id.unique()):


        train_data = train[train["user_id"] == client_id]
        valid_data = valid[valid["user_id"] == client_id]
        test_data = test[test["user_id"] == client_id]

        data = {
        "train": train_data,
        "valid": valid_data,
        "test": test_data
        }


        client_ = \
            client(
                data=data,
                all_item_ts= all_item_ts,
                user_id=client_id,

                local_steps=args_.local_steps,
                args= args_

            )


        clients.append(client_)
        print(f"Client {client_id} has been created" )
    print(f"A total of {train.user_id.nunique()} clients have been created")


    return clients

def run(args_):
    torch.manual_seed(args_.seed)


    print("==> Clients initialization..")

    clients = init_client(args_)

    print("==> Test Clients initialization..")
    print("==> Engine start..")
    engine = SASRecEngine(args_, clients)


    print("training now,,,,,,,,,")
    Pro_bar = tqdm(total=args_.n_rounds)
    valid_hr = 0.0
    valid_ndcg = 0.0
    test_hr = 0.0
    test_ndcg = 0.0
    logging.basicConfig(filename=args_.output, level=logging.INFO, format="%(asctime)s - %(message)s")

    whether_end = 0
    hit_ratio_list = []
    ndcg_list = []
    val_hr_list = []
    val_ndcg_list = []
    train_loss_list = []
    test_loss_list = []
    val_loss_list = []
    best_val_hr = 0
    final_test_round = 0
    valid_clients, test_clients = [], []

    for client in clients:
        if client.have_valid:
            valid_clients.append(client)
        if client.have_test:
            test_clients.append(client)
    for round in range(args_.n_rounds):
        logging.info('-' * 80)
        logging.info('Round {} starts !'.format(round))
        logging.info('-' * 80)
        logging.info('Training phase!')
        tr_loss = engine.fed_train_a_round(round_id=round)
        train_loss_list.append(tr_loss)


        cur_hr, cur_ndcg, cur_user = 0.0, 0.0, 0
        res_hr, res_ndcg, test_user = 0.0, 0.0, 0
        if round % 1 == 0:

            for idx, client in enumerate(clients):


                if client in valid_clients:
                    res = engine.fed_evaluate_valid(client.sampler, client.user_id, client.args, client.history_old)
                    print(f"Valid: client{client.user_id}, NDCG@10: {res[0]:.4f}, HR@10: {res[1]:.4f}")
                    cur_ndcg += res[0]
                    cur_hr += res[1]
                    cur_user += 1
                if client in test_clients:
                    res = engine.fed_evaluate_test(client.sampler, client.user_id, client.args, client.history_old)
                    print(f"Test: client{client.user_id}, NDCG@10: {res[0]:.4f}, HR@10: {res[1]:.4f}")
                    res_ndcg += res[0]
                    res_hr += res[1]
                    test_user += 1

                client.history_old = client.history_new


            cur_ndcg = cur_ndcg / cur_user if cur_user else 0.0
            cur_hr = cur_hr / cur_user if cur_user else 0.0
            res_ndcg = res_ndcg / test_user if test_user else 0.0
            res_hr = res_hr / test_user if test_user else 0.0

            # Early stopping
            if cur_hr > valid_hr or cur_ndcg > valid_ndcg:
                valid_hr, valid_ndcg = max(valid_hr, cur_hr), max(valid_ndcg, cur_ndcg)
                whether_end = 0
            else:
                whether_end += 1


            print(f"Valid AVG: NDCG@10:{cur_ndcg:.4f}, HR@10:{cur_hr:.4f}")
            print(f"Final test result: NDCG@10:{res_ndcg:.4f}, HR@10:{res_hr:.4f}")
            logging.info(f"Current round: {round}; no improvement for {whether_end} rounds")
            logging.info(f"Valid AVG: NDCG@10:{cur_ndcg}, HR@10:{cur_hr}")
            logging.info(f"Test AVG: NDCG@10:{res_ndcg}, HR@10:{res_hr}")
            logging.info(f"Parameters: {args_to_string(args_)}")


        Pro_bar.update(1)


    logging.info(f"Parameters: {args_to_string(args_)}")


if __name__ == "__main__":
    args = parse_args()
    run(args)
