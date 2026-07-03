import copy
import os
import torch
import numpy as np
import logging
import json
import abc
from dataclasses import dataclass
from utils import setup_logger, parse_devices, client_task_wrapper, task_initializer, generate_zero_weights
from models import set_model_fn
from clients_preparation import get_client_preparation_fn
from clients import ClientSolver, GMIClient
from typing import Type, Callable, List, Dict, Iterable, Any
from cluster_initializer import cluster_initialize
import torch.multiprocessing as mp
import evaluation as eva
from collections import defaultdict

mp.set_sharing_strategy('file_system')


@dataclass
class ServerSolver:
    """Holds all server-side configuration, derived from CLI args via from_args."""
    gpus: List = None
    global_epoch: int = 200
    n_clusters: int = 2
    n_clients: int = 50
    estimation_interval: int = 2
    evaluation_interval: int = 1
    selection_size: int = 30
    do_local_train: bool = True
    warm_up: int = 0
    gen_model_fn: Type[torch.nn.Module] = None
    tar_model_fn: Type[torch.nn.Module] = None
    dataset_prepare_fn: Callable = None
    distance_metric: str = None
    cluster_initializer: str = None
    log_path: str = None
    args = None

    @classmethod
    def from_args(cls, args):
        default_cls = cls()
        default_cls.gpus = parse_devices(getattr(args, 'gpu_ids', None))
        default_cls.n_clients = getattr(args, 'n_clients', 50)
        default_cls.n_clusters = getattr(args, 'n_clusters', 2)
        default_cls.global_epoch = getattr(args, 'total_epochs', 200)
        default_cls.warm_up = getattr(args, 'warm_up', 0)
        default_cls.do_local_train = not getattr(args, 'skip_local_training', False)
        default_cls.selection_size = getattr(args, 'selection_size', 10)
        default_cls.gen_model_fn, default_cls.tar_model_fn = set_model_fn(args.dataset)
        default_cls.dataset_prepare_fn = get_client_preparation_fn(args.dataset, args.n_clusters, args.mix_mode)
        default_cls.distance_metric = getattr(args, 'distance_metric', 'sample')
        default_cls.cluster_initializer = getattr(args, 'cluster_initializer', 'greedy')
        default_cls.log_path = os.path.join(getattr(args, 'path'), 'log.log')
        default_cls.args = args
        return default_cls


class BaseServer(abc.ABC):
    """Abstract server: prepares datasets, builds clients, and owns the multi-GPU pool."""
    def __init__(self, solver: ServerSolver):
        self.solver = solver
        setup_logger(self.solver.log_path)
        self.logger = logging.getLogger('Server')
        self.client_vec: List[GMIClient] = []
        local_ds_vec, test_ds_vec, preparation_dict = self.solver.dataset_prepare_fn(self.solver.n_clients)
        self.num_classes = preparation_dict['num_classes']
        self.client_solver = ClientSolver.from_args(self.solver.args)
        for i, ds in enumerate(local_ds_vec):
            self.client_vec.append(
                GMIClient(ID=i, ds=ds, solver=self.client_solver, num_classes=self.num_classes)
            )

        self.num_clients = self.solver.n_clients
        self.num_clusters = self.solver.n_clusters
        self.test_ds_vec = test_ds_vec

        self.num_gpus = len(self.solver.gpus)

        self.manager = None
        self.pool = None

    def _aggregate_parameters(self, model_dicts: Iterable[Dict], weights: Iterable, model_fn: Callable):
        """Weighted average of a list of state dicts into a zero-initialised template."""
        with torch.no_grad():
            new_weights = copy.deepcopy(generate_zero_weights(model_fn))

            for k, model_dict in enumerate(model_dicts):
                for key in new_weights.keys():
                    new_weights[key] += weights[k] * model_dict[key]

            return new_weights

    def save_details_to_jsonl(self, data_dict: Dict[str, Any], mode: str = 'a'):
        """Append (or write) a dict as a single JSON line to details.jsonl under args.path."""
        try:
            base_path = getattr(self.solver.args, 'path')
            file_path = os.path.join(base_path, 'details.jsonl')
            json_string = json.dumps(data_dict, ensure_ascii=False)
            with open(file_path, mode, encoding='utf-8') as f:
                f.write(json_string + '\n')
        except AttributeError:
            self.logger.error("Cannot find 'self.solver.args.path'. Make sure the solver is configured.")
        except TypeError as e:
            self.logger.error(f"Dict is not JSON-serializable: {e}")
        except IOError as e:
            self.logger.error(f"I/O error writing {file_path}: {e}")
        except Exception as e:
            self.logger.error(f"Unknown error: {e}")

    def run(self):
        """Boot the multi-GPU pool (if any) and announce the run."""
        if self.num_gpus > 1:
            mp.set_start_method('spawn', force=True)
            self._init_pool()

        self.logger.info("Start Running, results in " + self.solver.log_path)

    def _init_pool(self):
        self.manager = mp.Manager()
        gpu_queue = self.manager.Queue()
        for gpu in self.solver.gpus:
            gpu_queue.put(gpu)

        self.pool = mp.Pool(processes=self.num_gpus, initializer=task_initializer, initargs=(gpu_queue, self.solver.log_path))

    def _close_pool(self):
        """Close the Pool."""
        if self.pool:
            self.pool.close()
            self.pool.join()
            self.pool = None
        if self.manager:
            self.manager = None

    def _checkpoint(self, models: List, **kwargs) -> Dict[Any, Any]:
        """Serialize a list of models' state dicts plus arbitrary metadata into one dict."""
        checkpoint = {**kwargs}

        for i, model in enumerate(models):
            if not hasattr(model, 'state_dict'):
                self.logger.warning(f"Item {i} has no 'state_dict' method and will be skipped.")
                continue
            checkpoint[i] = model.state_dict()

        return checkpoint


class GMIServer(BaseServer):
    """FedGMI server.

    Maintains a set of mixture-component models, each consisting of a generative
    (conditional VAE) model and a target (classifier) model. The workflow is:
      1. Local learning: each client trains a personal generative model.
      2. Cluster init: pick representative clients to seed the component models.
      3. Global rounds: clients estimate mixture weights, update the component
         models on their assigned data, and the server aggregates the updates.
    """
    def __init__(self, server_solver: ServerSolver):
        super().__init__(server_solver)

        self.cluster_gen_vec = []
        self.cluster_tar_vec = []
        for _ in range(self.num_clusters):
            self.cluster_gen_vec.append(self.solver.gen_model_fn())
            self.cluster_tar_vec.append(self.solver.tar_model_fn())

        self.importance_weights_matrix = None

        self.num_samples_vec = np.array([client.num_samples for client in self.client_vec])
        self.num_samples = np.sum(self.num_samples_vec)
        for client in self.client_vec:
            client.attach_to_server(server=self)

        # If warm-up is not configured, keep refining the generative models for the whole run.
        if self.solver.warm_up < 1 or self.solver.warm_up > self.solver.global_epoch:
            self.solver.warm_up = self.solver.global_epoch

    def run(self):
        super().run()
        validation_dict = {
            'N': self.num_clusters,
            'M': self.num_clients,
            'Local Learning Epochs': self.client_solver.local_epochs,
            'distance_metric': self.solver.distance_metric
        }
        try:
            # STEP 1: Local learning for the initial generative models.
            self.logger.info("##############  Start local learning  ##############")
            if self.solver.do_local_train:
                init_gen_models = self._run_local_learning()
                for model in init_gen_models:
                    model.to(self.solver.gpus[0])

            # STEP 2: Initialize cluster generative models from the local models.
            initial_indices = self._run_cluster_init(init_gen_models)
            validation_dict['Initialization'] = [int(idx) for idx in initial_indices]
            torch.save(self._checkpoint(self.cluster_gen_vec), os.path.join(self.solver.args.path, 'init_gen_models.pth'))

            self.save_details_to_jsonl(validation_dict, 'w')

            # STEP 3: Global communication rounds.
            self.logger.info("##############  Start Global Communication  ##############")
            for epoch in range(self.solver.global_epoch):

                # Re-estimate each client's mixture weights during the warm-up phase.
                if epoch % self.solver.estimation_interval == 0 and epoch < self.solver.warm_up:
                    self._run_update_weights()
                    self.logger.info(f'''Epoch [{epoch}]: Updated weights: {','.join(map(str, self.importance_weights_matrix.tolist()[:3]))} .... {','.join(map(str, self.importance_weights_matrix.tolist()[-3:]))}''')

                # Client selection.
                selected_client_ids = np.random.choice(np.arange(self.num_clients), self.solver.selection_size, replace=False)
                self.logger.info(f"Epoch [{epoch}]: Selected Client {selected_client_ids}")

                # Mix updates.
                updated_gen_models, updated_tar_models = self._run_mix_update(selected_client_ids, epoch)

                # Aggregate model parameters.
                if updated_gen_models:
                    for s, params in enumerate(updated_gen_models):
                        aggregated_param = self._aggregate_cluster_models(s, params, selected_client_ids, self.solver.gen_model_fn)
                        self.cluster_gen_vec[s].load_state_dict(aggregated_param)
                        self.logger.info(f"Epoch [{epoch}]: Aggregated Gen Model for Cluster {s}")

                if updated_tar_models:
                    for s, params in enumerate(updated_tar_models):
                        aggregated_param = self._aggregate_cluster_models(s, params, selected_client_ids, self.solver.tar_model_fn)
                        self.cluster_tar_vec[s].load_state_dict(aggregated_param)
                        self.logger.info(f"Epoch [{epoch}]: Aggregated Tar Model for Cluster {s}")

                # Evaluate.
                if epoch % self.solver.evaluation_interval == 0 or epoch == self.solver.global_epoch - 1:
                    if epoch == self.solver.global_epoch - 1:
                        validation_dict = self._eval_vis(epoch, np.arange(self.num_clients))
                        self.save_details_to_jsonl(validation_dict)
                    else:
                        validation_dict = self._eval_vis(epoch, selected_client_ids)
                        self.save_details_to_jsonl(validation_dict)
        except KeyboardInterrupt:
            self.logger.error("KeyboardInterrupt")
        except Exception as e:
            import traceback
            self.logger.error("[Error] Exception occurred during run():")
            self.logger.error(traceback.format_exc())
            self.logger.error(e)
        finally:
            self._close_pool()
            return None

    def _run_local_learning(self):
        if self.num_gpus > 1:
            task_args = [(client, 'local', {'global_weights': self.cluster_gen_vec[0]}) for client in self.client_vec]
            updated_gen_models = self.pool.starmap(client_task_wrapper, task_args)
        else:
            updated_gen_models = []
            for k in range(self.num_clients):
                updated_gen_model = client_task_wrapper(self.client_vec[k], 'local', {'global_weights': self.cluster_gen_vec[0]})
                updated_gen_models.append(updated_gen_model)

        return updated_gen_models

    def _run_cluster_init(self, models):
        initial_indices = cluster_initialize(
            models, self.num_clusters, self.solver.gpus[0],
            criterion=self.client_solver.lossfunc_gen, distance_metric=self.solver.distance_metric,
            cluster_initializer=self.solver.cluster_initializer
        )

        self.cluster_gen_vec = []
        for idx in initial_indices:
            self.cluster_gen_vec.append(models[idx])

        self.logger.info(f"##############  Initialized Clusters with client {initial_indices}  ##############")
        return initial_indices

    def _run_update_weights(self):
        if self.num_gpus > 1:
            task_args = [(client, 'divide', {'cluster_gen_vec': self.cluster_gen_vec}) for client in self.client_vec]
            results = self.pool.starmap(client_task_wrapper, task_args)

            self.importance_weights_matrix = []
            for i, (assignment, weights) in enumerate(results):
                self.client_vec[i].assignment = assignment
                self.client_vec[i].importance_estimated = weights
                self.importance_weights_matrix.append(weights)
            self.importance_weights_matrix = np.stack(self.importance_weights_matrix, axis=0)
        else:
            self.importance_weights_matrix = []
            for client in self.client_vec:
                assignment, weights = client_task_wrapper(client, 'divide', {'cluster_gen_vec': self.cluster_gen_vec})
                client.assignment = assignment
                client.importance_estimated = weights
                self.importance_weights_matrix.append(weights)
            self.importance_weights_matrix = np.stack(self.importance_weights_matrix, axis=0)

    def _run_mix_update(self, selected_client_ids, epoch):
        if self.num_gpus > 1:
            if epoch < self.solver.warm_up:
                task_args = [(self.client_vec[idx], 'update_gen', {'cluster_gen_vec': self.cluster_gen_vec}) for idx in selected_client_ids]
                updated_gen_models = self.pool.starmap(client_task_wrapper, task_args)
                updated_gen_models = list(zip(*updated_gen_models))
            else:
                updated_gen_models = []

            task_args = [(self.client_vec[idx], 'update_tar', {'cluster_tar_vec': self.cluster_tar_vec}) for idx in selected_client_ids]
            updated_tar_models = self.pool.starmap(client_task_wrapper, task_args)
            updated_tar_models = list(zip(*updated_tar_models))

            return updated_gen_models, updated_tar_models

        else:
            updated_gen_models = []
            updated_tar_models = []
            for idx in selected_client_ids:
                if epoch < self.solver.warm_up:
                    updated_gen_models.append(client_task_wrapper(self.client_vec[idx], 'update_gen', {'cluster_gen_vec': self.cluster_gen_vec}))
                updated_tar_models.append(client_task_wrapper(self.client_vec[idx], 'update_tar', {'cluster_tar_vec': self.cluster_tar_vec}))

            if updated_gen_models:
                updated_gen_models = list(zip(*updated_gen_models))
            if updated_tar_models:
                updated_tar_models = list(zip(*updated_tar_models))
            return updated_gen_models, updated_tar_models

    def _aggregate_cluster_models(self, cluster_id: int, models: Iterable, selection: Iterable[int], model_fn: Callable):
        """Aggregate one cluster's updates, weighted by each client's sample count in that cluster."""
        real_weight = self.importance_weights_matrix * np.expand_dims(self.num_samples_vec, axis=1)
        real_weight = real_weight[:, cluster_id]
        selected_real_weight = real_weight[selection]
        selected_real_weight = selected_real_weight / np.sum(selected_real_weight)

        new_weight = self._aggregate_parameters(models, selected_real_weight, model_fn)
        return new_weight

    def _eval_vis(self, epoch, selected_client_ids: np.ndarray):
        """Evaluate every component model and the per-client specialization, returning a metrics dict."""
        evaluation_dict = {
            'Epoch': epoch,
            'Selected Clients': selected_client_ids.tolist(),
            'Cluster Eval': defaultdict(lambda: defaultdict(list)),
            'Client Eval': {}
        }
        if self.num_gpus > 1:
            task_args = []
            indexs = []
            for i, model in enumerate(self.cluster_tar_vec):
                for j, ds in enumerate(self.test_ds_vec):
                    task_args.append((model, ds, None, self.client_solver.lossfunc_tar))
                    indexs.append((i, j))

            tar_results = self.pool.starmap(eva.evaluate_classfication, task_args)

            task_args = []
            for i, model in enumerate(self.cluster_gen_vec):
                for j, ds in enumerate(self.test_ds_vec):
                    task_args.append((model, ds, None, self.client_solver.lossfunc_gen))
            gen_results = self.pool.starmap(eva.evaluate_recons, task_args)

            task_args = []
            for i in selected_client_ids:
                client = self.client_vec[i]
                task_args.append((self.cluster_tar_vec, client.ds, client.assignment, None, self.client_solver.lossfunc_tar))
            cli_results = self.pool.starmap(eva.evaluate_client, task_args)

            for (i, j), (tloss, acc, acc_c), gloss in zip(indexs, tar_results, gen_results):
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['accuracy'].append(acc)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['accuracy per class'].append(acc_c)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['classfication loss'].append(tloss)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['recons loss'].append(gloss)

            acc_cli, loss_cli = tuple(zip(*cli_results))
            evaluation_dict['Client Eval']['accuracy'] = acc_cli
            evaluation_dict['Client Eval']['loss'] = loss_cli
            evaluation_dict['Client Eval']['avgacc'] = sum(acc_cli) / len(acc_cli)
            evaluation_dict['Client Eval']['avgloss'] = sum(loss_cli) / len(loss_cli)

            evaluation_dict['partition'] = (np.round(1000 * self.importance_weights_matrix).astype(np.float16) / 1000).tolist()
            return evaluation_dict
        else:
            # Single-GPU case: run each evaluation directly on the device.
            device = self.solver.gpus[0]

            # Evaluate classification models.
            tar_results = []
            indexs = []
            for i, model in enumerate(self.cluster_tar_vec):
                for j, ds in enumerate(self.test_ds_vec):
                    result = eva.evaluate_classfication(model, ds, device, self.client_solver.lossfunc_tar)
                    tar_results.append(result)
                    indexs.append((i, j))

            # Evaluate reconstruction models.
            gen_results = []
            for i, model in enumerate(self.cluster_gen_vec):
                for j, ds in enumerate(self.test_ds_vec):
                    result = eva.evaluate_recons(model, ds, device, self.client_solver.lossfunc_gen)
                    gen_results.append(result)

            # Evaluate per-client assignments.
            cli_results = []
            for i in selected_client_ids:
                client = self.client_vec[i]
                result = eva.evaluate_client(self.cluster_tar_vec, client.ds, client.assignment, device, self.client_solver.lossfunc_tar)
                cli_results.append(result)

            for (i, j), (tloss, acc, acc_c), gloss in zip(indexs, tar_results, gen_results):
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['accuracy'].append(acc)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['accuracy per class'].append(acc_c)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['classfication loss'].append(tloss)
                evaluation_dict['Cluster Eval'][f"cluster-{i}"]['recons loss'].append(gloss)

            if cli_results:
                acc_cli, loss_cli = tuple(zip(*cli_results))
                evaluation_dict['Client Eval']['accuracy'] = list(acc_cli)
                evaluation_dict['Client Eval']['loss'] = list(loss_cli)
                evaluation_dict['Client Eval']['avgacc'] = sum(acc_cli) / len(acc_cli)
                evaluation_dict['Client Eval']['avgloss'] = sum(loss_cli) / len(loss_cli)

            evaluation_dict['partition'] = (np.round(1000 * self.importance_weights_matrix).astype(np.float16) / 1000).tolist()
            return evaluation_dict
