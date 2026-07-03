from servers import ServerSolver, GMIServer

import argparse
import os

METHOD = 'FedGMI'


def run_classification_exp(args):
    server_solver = ServerSolver.from_args(args)
    server = GMIServer(server_solver=server_solver)
    server.run()


def main(args):
    title = f"{METHOD}_{args.dataset}_{args.mix_mode}_n{args.n_clients}_m{args.n_clusters}_l{args.local_epochs}_s{args.selection_size}_t{args.total_epochs}"
    if args.warm_up > 0:
        title += f"_w{args.warm_up}"
    if args.info:
        title += args.info

    args.path = os.path.join(args.path, title)
    os.makedirs(args.path, exist_ok=True)
    run_classification_exp(args)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="FedGMI: Generative Model-Driven Federated Learning for Probabilistic Mixture Inference")

    # experiment settings
    parser.add_argument('-d', '--dataset', type=str, default='MNIST', help='dataset to train: MNIST / EMNIST / cifar10')
    parser.add_argument('-x', '--mix-mode', type=str, default='random', help='data mixture mode: linear / random')
    parser.add_argument('-n', '--n-clients', type=int, default=30, help='number of clients')
    parser.add_argument('-m', '--n-clusters', type=int, default=2, help='number of mixture components (clusters)')
    parser.add_argument('-g', '--gpu-ids', type=str, default='0,1,2,3', help='devices, e.g. "0,1,2"')
    parser.add_argument('-i', '--info', type=str, default=None, help='extra information appended to the result dir name')
    parser.add_argument('-p', '--path', type=str, default='./result/', help='root path to save results')

    # local learning
    parser.add_argument('--skip-local-training', action='store_true', help='skip local learning and load saved checkpoints')
    parser.add_argument('-l', '--local-epochs', type=int, default=40, help='number of local learning epochs')
    parser.add_argument('-b', '--batch-size', type=int, default=256, help='batch size')

    # global communication
    parser.add_argument('-t', '--total-epochs', type=int, default=12, help='number of global communication epochs')
    parser.add_argument('-w', '--warm-up', type=int, default=20, help='number of generative warm-up epochs')
    parser.add_argument('-s', '--selection-size', type=int, default=5, help='number of clients selected per round')

    # result process
    parser.add_argument('--skip-result-process', action='store_true', help='skip result processing')

    args = parser.parse_args()

    main(args)
