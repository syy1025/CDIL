import logging
import math
import numpy as np
import torch
import random
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import EaseNet
from models.base import BaseLearner
from backbone.vit_ease import Adapter
from utils.toolkit import tensor2numpy
from sklearn.cluster import KMeans
from copy import deepcopy

num_workers = 8

class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = EaseNet(args, True)
        
        self.args = args
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        #self.init_cls = args["init_cls"]
        #self.inc = args["increment"]
        self.init_cls = None
        self.inc = [30, 45, 35, 21]
        #self.inc = [45, 35, 30, 21]
        #self.inc = [21, 30, 35, 45]
        #self.inc = [35, 21, 45, 30]
        #self.inc = [15, 15, 23, 22, 18, 17, 11, 10]
        #self.inc = [10, 10, 10, 15, 15, 15, 12, 12, 11, 7, 7, 7]
        #self.inc = [6, 6, 6, 6, 6, 9, 9, 9, 9, 9, 7, 7, 7, 7, 7, 5, 4, 4, 4, 4]
        self._total_mixed_classes = [30, 54, 79, 80]
        #self._total_mixed_classes = [44, 70, 79, 80]
        #self._total_mixed_classes = [21, 42, 66, 80]
        #self._total_mixed_classes = [35, 50, 71, 80]
        #self._total_mixed_classes = [15, 30, 41, 54, 66, 79, 80, 80]
        #self._total_mixed_classes = [10, 20, 30, 36, 45, 54, 62, 70, 79, 80, 80, 80]
        #self._total_mixed_classes = [6, 12, 18, 24, 30, 34, 38, 43, 48, 54, 58, 63, 68, 73, 79, 80, 80, 80, 80, 80]
        self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29], 
                [30, 0, 31, 32, 3, 4 ,33, 6, 10, 34, 7, 8, 9, 11, 35, 36, 37, 20, 12, 38, 39, 40, 13, 14, 41, 15, 42, 43, 17, 44, 21, 10, 23, 45, 46, 47, 48, 49, 25, 27, 28, 50, 51, 52, 53], 
                [30, 54, 55, 56, 1, 4, 57, 58, 59, 60, 61, 9, 62, 11, 10, 63, 64, 65, 66, 67, 15, 17, 68, 69, 23, 70, 71, 72, 73, 74, 75, 76, 28, 77, 78], 
                [79, 30, 31, 3, 57, 33, 8, 11, 35, 36, 20, 38, 14, 41, 42, 17, 23, 46, 25, 28, 50]]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 8, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
        #        [0, 44, 45, 46, 47, 5, 48, 49, 50, 51, 52, 12, 53, 13, 8, 54, 55, 56, 57, 58, 25, 28, 59, 60, 32, 61, 62, 63, 64, 65, 66, 67, 40, 68, 69],
        #        [1, 48, 70, 4, 5, 71, 7, 10, 11, 12, 8, 13, 18, 22, 23, 25, 72, 28, 73, 74, 17, 30, 75, 32, 76, 38, 77, 39, 40, 78],
        #        [79, 0, 2, 4, 48, 6, 11, 13, 14, 15, 17, 19, 23, 24, 26, 28, 31, 33, 37, 39, 40]
        #        ]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        #        [21, 22, 23, 3, 24, 25, 26, 27, 6, 28, 29, 7, 30, 31, 12, 32, 33, 15, 34, 35, 10, 36, 37, 16, 38, 18, 39, 40, 19, 41],
        #        [1, 42, 43, 44, 22, 24, 4, 45, 46, 47, 48, 28, 49, 7, 29, 50, 51, 52, 53, 54, 32, 15, 55, 56, 16, 57, 58, 59, 60, 61, 62, 63, 19, 64, 65],
        #        [1, 21, 2, 66, 3, 24, 5, 26, 29, 67, 27, 6, 28, 7, 8, 9, 68, 10, 30, 11, 69, 70, 31, 12, 13, 32, 14, 71, 15, 72, 36, 29, 16, 73, 17, 74, 75, 76, 18, 40, 19, 20, 77, 78, 79]
        #        ]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34],
        #        [35, 0, 36, 37, 6, 38, 39, 13, 40, 41, 42, 43, 44, 45, 46, 21, 24, 47, 48, 32, 49],
        #        [0, 50, 36, 51, 37, 5, 38, 52, 14, 53, 54, 39, 11, 13, 40, 41, 55, 42, 56, 43, 57, 58, 59, 44, 45, 20, 46, 60, 21, 61, 62, 14, 24, 63, 47, 64, 65, 66, 48, 67, 32, 49, 68, 60, 70],
        #        [50, 4, 71, 37, 5, 72, 52, 54, 39, 11, 14, 13, 56, 59, 44, 20, 73, 21, 74, 75, 42, 62, 76, 24, 77, 48, 78, 67, 32, 79]
        #        ]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29], 
        #        [30, 0, 31, 32, 3, 4 ,33, 6, 10, 34, 7, 8, 9, 11, 35, 36, 37, 20, 12, 38, 39, 40, 13], [14, 41, 15, 42, 43, 17, 44, 21, 10, 23, 45, 46, 47, 48, 49, 25, 27, 28, 50, 51, 52, 53], 
        #        [30, 54, 55, 56, 1, 4, 57, 58, 59, 60, 61, 9, 62, 11, 10, 63, 64, 65], [66, 67, 15, 17, 68, 69, 23, 70, 71, 72, 73, 74, 75, 76, 28, 77, 78], 
        #        [79, 30, 31, 3, 57, 33, 8, 11, 35, 36, 20], [38, 14, 41, 42, 17, 23, 46, 25, 28, 50]]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15, 16, 17, 18, 19], [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        #        [30, 0, 31, 32, 3, 4 ,33, 6, 10, 34, 7, 8, 9, 11, 35], [36, 37, 20, 12, 38, 39, 40, 13, 14, 41, 15, 42, 43, 17, 44], [21, 10, 23, 45, 46, 47, 48, 49, 25, 27, 28, 50, 51, 52, 53],
        #        [30, 54, 55, 56, 1, 4, 57, 58, 59, 60, 61, 9], [62, 11, 10, 63, 64, 65, 66, 67, 15, 17, 68, 69], [23, 70, 71, 72, 73, 74, 75, 76, 28, 77, 78],
        #        [79, 30, 31, 3, 57, 33, 8], [11, 35, 36, 20, 38, 14, 41], [42, 17, 23, 46, 25, 28, 50]]
        #self.mixed_cls = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17], [18, 19, 20, 21, 22, 23], [24, 25, 26, 27, 28, 29],
        #        [30, 0, 31, 32, 3, 4 ,33, 6, 10], [34, 7, 8, 9, 11, 35, 36, 37, 20], [12, 38, 39, 40, 13, 14, 41, 15, 42], [43, 17, 44, 21, 10, 23, 45, 46, 47], [48, 49, 25, 27, 28, 50, 51, 52, 53],
        #        [30, 54, 55, 56, 1, 4, 57], [58, 59, 60, 61, 9, 62, 11], [10, 63, 64, 65, 66, 67, 15], [17, 68, 69, 23, 70, 71, 72], [73, 74, 75, 76, 28, 77, 78],
        #        [79, 30, 31, 3, 57], [33, 8, 11, 35], [36, 20, 38, 14], [41, 42, 17, 23], [46, 25, 28, 50]]
        split = 1
        self.mixed_prototypes = torch.zeros(4 * split, 4 * split, 80, 768) # adapter, dataset, class
        self.mixed_covs = torch.zeros(4 * split, 4 * split, 768, 768)
        self.mixed_count = torch.zeros(4 * split, 4 * split, 80)
        self.mixed_prototype_clusters = torch.zeros(4 * split, 4 * split, 80, 5, 768)
        self.cluster_idxs = {}

        self.feature_list = []
        for i in range(4):
            self.feature_list.append([])
        self.project_type = []
        for i in range(4):
            self.project_type.append([])

        self.use_exemplars = args["use_old_data"]
        self.use_init_ptm = args["use_init_ptm"]
        self.use_diagonal = args["use_diagonal"]
        
        self.recalc_sim = args["recalc_sim"]
        self.alpha = args["alpha"] # forward_reweight is divide by _cur_task
        self.beta = args["beta"]

        self.moni_adam = args["moni_adam"]
        self.adapter_num = args["adapter_num"]
        
        if self.moni_adam:
            self.use_init_ptm = True
            self.alpha = 1 
            self.beta = 1

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.freeze()
        self._network.backbone.add_adapter_to_list()
    
    def get_cls_range(self, task_id):
        #if task_id == 0:
        #    start_cls = 0
        #    end_cls = self.init_cls
        #else:
        #    start_cls = self.init_cls + (task_id - 1) * self.inc
        #    end_cls = start_cls + self.inc
        if task_id == 0:
            start_cls = 0
            end_cls = self.inc[0]
        else:
            start_cls = sum(self.inc[:task_id])
            end_cls = start_cls + self.inc[task_id]

        return start_cls, end_cls
        
    # (proxy_fc = cls * dim)
    def replace_fc(self, train_loader):
        model = self._network
        model = model.eval()
        
        with torch.no_grad():           
            # replace proto for each adapter in the current task
            if self.use_init_ptm:
                start_idx = -1
            else:
                start_idx = 0
            
            for index in range(start_idx, self._cur_task + 1):
                embedding_list, label_list = [], []
                for i, batch in enumerate(train_loader):
                    (_, data, _, label) = batch
                    data = data.to(self._device)
                    label = label.to(self._device)
                    embedding = model.backbone.forward_proto(data, adapt_index=index)
                    embedding_list.append(embedding.cpu())
                    label_list.append(label.cpu())

                embedding_list = torch.cat(embedding_list, dim=0)
                label_list = torch.cat(label_list, dim=0)

                class_list = np.unique(self.train_dataset_for_protonet.labels)
                for class_index in class_list:
                    class_mixed_index = self.mapping[class_index]
                    data_index = (label_list == class_index).nonzero().squeeze(-1)
                    embedding = embedding_list[data_index]

                    if self.mixed_count[index, self._cur_task, class_mixed_index] == 0:
                        self.mixed_prototypes[index, self._cur_task, class_mixed_index, :] = embedding.mean(0)
                    else:
                        self.mixed_prototypes[index, self._cur_task, class_mixed_index, :] = (embedding.sum(0) + self.mixed_prototypes[index, self._cur_task, class_mixed_index] * self.mixed_count[index, self._cur_task, class_mixed_index]) / (embedding.shape[0] + self.mixed_count[index, self._cur_task, class_mixed_index])
                    self.mixed_count[index, self._cur_task, class_mixed_index] += embedding.shape[0]
                    if index == self._cur_task or (index < self._cur_task and class_mixed_index >= self._total_mixed_classes[self._cur_task - 1]):
                        proto = self.mixed_prototypes[index, self._cur_task, class_mixed_index]
                    else:
                        continue
                    if self.use_init_ptm:
                        model.fc.weight.data[class_mixed_index, (index+1)*self._network.out_dim:(index+2)*self._network.out_dim] = proto
                    else:
                        model.fc.weight.data[class_mixed_index, index*self._network.out_dim:(index+1)*self._network.out_dim] = proto
                
                center_embedding_list = embedding_list - embedding_list.mean(0)
                self.mixed_covs[index, self._cur_task, :, :] = center_embedding_list.T @ center_embedding_list / embedding_list.shape[0]
                '''
                class_mixed_list = np.unique(np.array(self.mapping)[class_list])
                for class_mixed_index in class_mixed_list:
                    data_index = (torch.tensor(self.mapping)[label_list] == class_mixed_index).nonzero().squeeze(-1)
                    embedding = embedding_list[data_index]
                    proto_c = torch.from_numpy(KMeans(n_clusters=5, n_init='auto').fit_predict(embedding))
                    for i in range(5):
                        cluster_idx = '{}_{}_{}'.format(self._cur_task, class_mixed_index, i)
                        if cluster_idx not in self.cluster_idxs.keys():
                            self.cluster_idxs[cluster_idx] = (proto_c == i).nonzero().squeeze(-1)
                            self.mixed_prototype_clusters[index, self._cur_task, class_mixed_index, i, :] = embedding[self.cluster_idxs[cluster_idx]].mean(0)
                        else:
                            self.mixed_prototype_clusters[index, self._cur_task, class_mixed_index, i, :] = embedding[self.cluster_idxs[cluster_idx]].mean(0)
                '''
        self.solve_mixed_similarity()
        logging.info("-------------------------------------------")
    
    def solve_mixed_similarity(self):
        for task_id in range(self._cur_task):
            if self.use_init_ptm:
                range_dim = range(task_id + 2, self._cur_task + 2)
            else:
                range_dim = range(task_id + 1, self._cur_task + 1)
            for dim_id in range_dim:
                cls_old = self.mixed_cls[task_id]
                start_dim_old = dim_id * self._network.out_dim
                end_dim_old = (dim_id + 1) * self._network.out_dim
            
                if self.use_init_ptm:
                    new_task_id = dim_id - 1
                    cls = self.mixed_cls[new_task_id]
                    start_dim = (task_id + 1) * self._network.out_dim
                    end_dim = (task_id + 2) * self._network.out_dim
                else:
                    new_task_id = dim_id
                    cls = self.mixed_cls[new_task_id]
                    start_dim = task_id * self._network.out_dim
                    end_dim = (task_id + 1) * self._network.out_dim

                old_class_id = set(self.mixed_cls[task_id])
                new_class_id = set(self.mixed_cls[new_task_id])
                cls_overlap = sorted(list(old_class_id & new_class_id))
                #cls_overlap = sorted(random.sample(cls_overlap_all, math.ceil(len(cls_overlap_all) * 0.1))) 
                cls_hat = sorted(list(old_class_id - new_class_id))
                if task_id > 0:
                    known_cls = self.mixed_cls[:task_id]
                    known_set = []
                    for cls_list in known_cls:
                        known_set.extend(cls_list)
                    cls_hat = sorted(list(set(cls_hat) - set(known_set)))
                #if task_id == 0 and new_task_id == 1:
                #    cls_overlap = [0, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 21, 23, 25, 27, 28]
                #    cls_hat = [1, 2, 5, 16, 18, 19, 22, 24, 26, 29]
                #    cls_diff = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50 ,51, 52, 53]
                #elif task_id == 0 and new_task_id == 2:
                #    cls_overlap = [1, 4, 9, 10, 11, 15, 17, 23, 28]
                #    cls_hat = [0, 2, 3, 5, 6, 7, 8, 12, 13, 14, 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 29]
                #    cls_diff = [54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]
                #elif task_id == 0 and new_task_id == 3:
                #    cls_overlap = [3, 8, 11, 14, 17, 20, 23, 25, 28]
                #    cls_hat = [0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24, 26, 27, 29]
                #    cls_diff = [79]
                #elif task_id == 1 and new_task_id == 2:
                #    cls_overlap = [4, 9, 10, 11, 15, 17, 23, 28, 30]
                #    cls_hat = [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53]
                #    cls_diff = [54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]
                #elif task_id == 1 and new_task_id == 3:
                #    cls_overlap = [3, 8, 11, 14, 17, 20, 23, 25, 28, 30, 31, 33, 35, 36, 38, 41, 42, 46, 50]
                #    cls_hat = [32, 34, 37, 39, 40, 43, 44, 45, 47, 48, 49, 51, 52, 53]
                #    cls_diff = [79]
                #elif task_id == 2 and new_task_id == 3:
                #    cls_overlap = [11, 17, 23, 28, 30, 57]
                #    cls_hat = [54, 55, 56, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]
                #    cls_diff = [79]
                A = self.mixed_prototypes[task_id, new_task_id, cls_overlap, :] # cls_overlap, self.mixed_cls[new_task_id], cls_diff
                B = self.mixed_prototypes[new_task_id, new_task_id, cls_overlap, :]
                A_hat = self.mixed_prototypes[task_id, task_id, cls_hat, :]
                A_trans = self.mixed_prototypes[task_id, task_id, cls_overlap, :]
                #A = self.mixed_prototype_clusters[task_id, new_task_id, cls_overlap, :].reshape(-1, 768) # cls_overlap, self.mixed_cls[new_task_id], cls_diff
                #B = self.mixed_prototype_clusters[new_task_id, new_task_id, cls_overlap, :].reshape(-1, 768)
                #A_hat = self.mixed_prototype_clusters[task_id, task_id, cls_hat, :].reshape(-1, 768)
                #A_trans = self.mixed_prototype_clusters[task_id, task_id, cls_overlap, :].reshape(-1, 768)

                '''
                similarity = torch.zeros(len(A_hat), len(A))
                for i in range(len(A_hat)):
                    for j in range(len(A)):
                        similarity[i][j] = torch.cosine_similarity(A_hat[i], A[j], dim=0)
                similarity = F.softmax(similarity, dim=1)

                B_hat = torch.zeros(A_hat.shape[0], B.shape[1])
                for i in range(len(A_hat)):
                    for j in range(len(A)):
                        B_hat[i] += similarity[i][j] * B[j]
                '''
                #'''
                similarity_1 = torch.zeros(len(A_trans), len(A))
                similarity_2 = torch.zeros(len(A_hat), len(A_trans))
                for i in range(len(A_trans)):
                    for j in range(len(A)):
                        similarity_1[i][j] = torch.cosine_similarity(A_trans[i], A[j], dim=0)
                similarity_1 = F.softmax(similarity_1, dim=1)
                for i in range(len(A_hat)):
                    for j in range(len(A_trans)):
                        similarity_2[i][j] = torch.cosine_similarity(A_hat[i], A_trans[j], dim=0)
                similarity_2 = F.softmax(similarity_2, dim=1)

                B_trans = torch.zeros(A_trans.shape[0], B.shape[1])
                for i in range(len(A_trans)):
                    for j in range(len(A)):
                        B_trans[i] += similarity_1[i][j] * B[j]
                B_hat = torch.zeros(A_hat.shape[0], B.shape[1])
                for i in range(len(A_hat)):
                    for j in range(len(A_trans)):
                        B_hat[i] += similarity_2[i][j] * B_trans[j]
                #'''

                #B_hat = B_hat.reshape(-1, 5, 768)
                #B_hat_fusion = torch.zeros(B_hat.shape[0], 768)
                #for i in range(len(cls_hat)):
                #    idx_cnt = []
                #    for j in range(5):
                #        cluster_idx = '{}_{}_{}'.format(task_id, cls_hat[i], j)
                #        idx_cnt.append(self.cluster_idxs[cluster_idx].shape[0])
                #    for j in range(5):
                #        B_hat_fusion += B_hat[i][j] * (idx_cnt[j] / sum(idx_cnt))

                self.mixed_prototypes[new_task_id, task_id, cls_overlap, :] = B_trans
                self.mixed_prototypes[new_task_id, task_id, cls_hat, :] = B_hat
                self._network.fc.weight.data[cls_hat, start_dim_old:end_dim_old] = B_hat.cuda()

                A_cov = self.mixed_covs[task_id, new_task_id, :, :]
                B_cov = self.mixed_covs[new_task_id, new_task_id, :, :]
                A_cov_hat = self.mixed_covs[task_id, task_id, :, :]
                L, Q = torch.linalg.eigh(A_cov)
                L_inv_sqrt = 1.0 / torch.sqrt(torch.clamp(L, min=1e-6))
                A_cov_inv_sqrt = Q @ torch.diag_embed(L_inv_sqrt) @ Q.mT
                L, Q = torch.linalg.eigh(A_cov_hat)
                L_sqrt = torch.sqrt(torch.clamp(L, min=1e-6))
                A_cov_hat_sqrt= Q @ torch.diag_embed(L_sqrt) @ Q.mT
                M = A_cov_hat_sqrt @ A_cov_inv_sqrt
                B_cov_hat = M @ B_cov @ M.mT
                self.mixed_covs[new_task_id, task_id, :, :] = B_cov_hat

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_mixed_classes[self._cur_task])
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
        # self._network.show_trainable_params()
        
        self.data_manager = data_manager
        self.train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train", )
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)
        
        self.test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        
        self.train_dataset_for_protonet = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),source="train", mode="test", )
        self.train_loader_for_protonet = DataLoader(self.train_dataset_for_protonet, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        self.replace_fc(self.train_loader_for_protonet)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        '''
        # Projection Matrix Precomputation
        self.feature_mat = []
        for p in range(len(self.feature_list[self._cur_task])):
            Uf=torch.Tensor(np.dot(self.feature_list[self._cur_task][p],self.feature_list[self._cur_task][p].transpose()))
            self.feature_mat.append(Uf)
        '''
        '''
        for name, param in self._network.named_parameters():
            if "down_proj" in name:
                param.requires_grad_(False)

        with torch.no_grad():
            for i, (_, inputs, _, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                self._network(inputs, get_cur_feat=True, test=True)

            if self._cur_task == 0:
                for module in self._network.modules():
                    if isinstance(module, Adapter):
                        cur_matrix = module.cur_matrix
                        U, S, V = torch.linalg.svd(cur_matrix)
                        module.down_proj.weight.data.copy_(U[:,:module.down_size].T)#/math.sqrt(3))
                        module.cur_matrix.zero_()
                        module.n_cur_matrix = 0
            else:
                kk = 0
                for module in self._network.modules():
                    if isinstance(module, Adapter):
                        cur_matrix = module.cur_matrix
                        if self.project_type[self._cur_task][kk] == 'remove':
                            cur_matrix = cur_matrix - torch.mm(self.feature_mat[kk],cur_matrix)
                        else:
                            assert self.project_type[self._cur_task][kk] == 'retain'
                            cur_matrix = torch.mm(self.feature_mat[self._cur_task][kk],cur_matrix)
                        cU, cS, cV = torch.linalg.svd(cur_matrix, full_matrices=False)
                        module.down_proj.weight.data.copy_(cU[:,:module.down_size].T)#/math.sqrt(3))
                        module.cur_matrix.zero_()
                        module.n_cur_matrix = 0
                        kk += 1
        '''
        #if self._cur_task > 0:
        #    for name, param in self._network.backbone.cur_adapter.named_parameters():
        #        if "proj" in name and "proj_d" not in name:
        #            param.requires_grad_(False)
        #            for name_, param_ in self._network.backbone.adapter_list[-1].named_parameters():
        #                if name_ == name:
        #                    param = deepcopy(param_)

        total_params = sum(p.numel() for p in self._network.parameters())
        print(f'{total_params:,} total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        print(f'{total_trainable_params:,} training parameters.')
        if total_params != total_trainable_params:
            for name, param in self._network.named_parameters():
                if param.requires_grad:
                    print(name, param.numel())
        if self._cur_task == 0 or self.init_cls == self.inc:
            optimizer = self.get_optimizer(lr=self.args["init_lr"])
            scheduler = self.get_scheduler(optimizer, self.args["init_epochs"])
        else:
            # for base 0 setting, the later_lr and later_epochs are not used
            # for base N setting, the later_lr and later_epochs are used
            if "later_lr" not in self.args or self.args["later_lr"] == 0:
                self.args["later_lr"] = self.args["init_lr"]
            if "later_epochs" not in self.args or self.args["later_epochs"] == 0:
                self.args["later_epochs"] = self.args["init_epochs"]

            optimizer = self.get_optimizer(lr=self.args["later_lr"])
            scheduler = self.get_scheduler(optimizer, self.args["later_epochs"])

        self._init_train(train_loader, test_loader, optimizer, scheduler)
        
        #if self._cur_task > 0:
        #    for name, param in self._network.backbone.cur_adapter.named_parameters():
        #        if "proj" in name and "proj_d" not in name:
        #            for i in range(self._cur_task):
        #                for name_, param_ in self._network.backbone.adapter_list[i].named_parameters():
        #                    if name_ == name:
        #                        param_ = deepcopy(param)

        '''
        with torch.no_grad():
            for i, (_, inputs, _, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                self._network(inputs, get_cur_feat=True, test=True)

            mat_list = []
            for module in self._network.modules():
                if isinstance(module, Adapter):
                    mat_list.append(deepcopy(module.cur_matrix))
                    module.cur_matrix.zero_()
                    module.n_cur_matrix = 0
            self.update_DualGPM(mat_list)

            # Projection Matrix Precomputation
            self.feature_mat = []
            for p in range(len(self.feature_list)):
                Uf=torch.Tensor(np.dot(self.feature_list[p],self.feature_list[p].transpose()))
                self.feature_mat.append(Uf)
        '''
        '''
        with torch.no_grad():
            for j in range(self._cur_task + 1, 4):
                if self._cur_task == 0 and j == 1:
                    cls_hat = [1, 2, 5, 16, 18, 19, 22, 24, 26, 29]
                elif self._cur_task == 0 and j == 2:
                    cls_hat = [0, 2, 3, 5, 6, 7, 8, 12, 13, 14, 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 29]
                elif self._cur_task == 0 and j == 3:
                    cls_hat = [0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24, 26, 27, 29]
                elif self._cur_task == 1 and j == 2:
                    cls_hat = [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53]
                elif self._cur_task == 1 and j == 3:
                    cls_hat = [32, 34, 37, 39, 40, 43, 44, 45, 47, 48, 49, 51, 52, 53]
                elif self._cur_task == 2 and j == 3:
                    cls_hat = [55, 56, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]
                for i, (_, inputs, _, targets) in enumerate(train_loader):
                    inputs, targets = inputs.to(self._device), targets.to(self._device)
                    idxs = torch.isin(targets, torch.tensor(cls_hat).to(self._device))
                    if sum(idxs) == 0:
                        continue
                    self._network(inputs[idxs], get_cur_feat=True, test=True)

                mat_list = []
                for module in self._network.modules():
                    if isinstance(module, Adapter):
                        mat_list.append(deepcopy(module.cur_matrix))
                        module.cur_matrix.zero_()
                        module.n_cur_matrix = 0
                self.update_DualGPM(mat_list, task_id=j)
        '''

    def get_optimizer(self, lr):
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, self._network.parameters()), 
                momentum=0.9, 
                lr=lr,
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=lr, 
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=lr, 
                weight_decay=self.weight_decay
            )

        return optimizer
    
    def get_scheduler(self, optimizer, epoch):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epoch, eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None

        return scheduler

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        if self.moni_adam:
            if self._cur_task > self.adapter_num - 1:
                return
        
        if self._cur_task == 0 or self.init_cls == self.inc:
            epochs = self.args['init_epochs']
        else:
            epochs = self.args['later_epochs']
        
        prog_bar = tqdm(range(epochs))
        self.ema_prototypes = torch.zeros(self.inc[self._cur_task], 768).cuda()
        self.ema_covs = torch.zeros(768, 768).cuda()
        self.ema_aug_covs = torch.zeros(768, 768).cuda()
        self.ema_cross_covs = torch.zeros(768, 768).cuda()
        sc_loss = SupConLoss()
        cd_loss = SupConLoss2()
        cdp_loss = SupConLoss2()
        klcd_loss = KLSupConLoss()
        for _, epoch in enumerate(prog_bar):
            self._network.train()

            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, inputs_aug, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                inputs_aug = inputs_aug.to(self._device)

                aux_targets = targets.clone()
                aux_targets = torch.where(
                    aux_targets - self._known_classes >= 0,
                    aux_targets - self._known_classes,
                    -1,
                )
                
                output = self._network(inputs, test=False)
                output_aug = self._network(inputs_aug, test=False)
                logits = output["logits"]
                features = output["features"]
                aug_features = output_aug["features"]
                features_old = output["features_old"]
                aug_features_old = output_aug["features_old"]
                
                unique_labels = torch.unique(targets)
                grouped_features = []
                for label in unique_labels:
                    mask = (targets == label)
                    group = features[mask]
                    aggregated = group.mean(dim=0)
                    grouped_features.append(aggregated)
                grouped_features = torch.stack(grouped_features)

                loss = F.cross_entropy(logits, aux_targets) + 10.0 * sc_loss(F.normalize(torch.stack([features, aug_features], dim=1), p=2, dim=-1), targets)# + 0.1 * self.decov(grouped_features)
                #if self._cur_task > 0:
                #    loss += 10.0 * sc_loss(F.normalize(torch.stack([features_old.reshape(-1, 768), aug_features_old.reshape(-1, 768)], dim=1), p=2, dim=-1), targets.repeat(int(self._cur_task)))

                '''
                center_x = features - features.mean(0)
                center_y = aug_features - aug_features.mean(0)
                std_x = torch.sqrt(center_x.var(0) + 0.0001)
                std_y = torch.sqrt(center_y.var(0) + 0.0001)
                std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2
                cov_x = (center_x.T @ center_x) / features.shape[0]
                cov_y = (center_y.T @ center_y) / features.shape[0]
                cov_loss = off_diagonal(cov_x).pow_(2).sum().div(features.shape[1]) + off_diagonal(cov_y).pow_(2).sum().div(features.shape[1])
                loss += 100.0 * std_loss
                loss += 100.0 * cov_loss
                '''

                '''
                center_x = features - features.mean(0, keepdim=True)
                center_y = aug_features - aug_features.mean(0, keepdim=True)
                cov_x = (center_x.T @ center_x) / features.shape[0] + 0.0001 * torch.eye(features.shape[1]).cuda()
                cov_y = (center_y.T @ center_y) / features.shape[0] + 0.0001 * torch.eye(features.shape[1]).cuda()
                cov_xy = (center_x.T @ center_y) / features.shape[0] + 0.0001 * torch.eye(features.shape[1]).cuda()
                with torch.no_grad():
                    if epoch == 0 and i == 0:
                        self.ema_covs = cov_x
                        self.ema_aug_covs = cov_y
                        self.ema_cross_covs = cov_xy
                    else:
                        self.ema_covs = 0.99 * self.ema_covs + 0.01 * cov_x
                        self.ema_aug_covs = 0.99 * self.ema_aug_covs + 0.01 * cov_y
                        self.ema_cross_covs = 0.99 * self.ema_cross_covs + 0.01 * cov_xy
                ema_covs = 0.99 * self.ema_covs.detach() + 0.01 * cov_x
                ema_aug_covs = 0.99 * self.ema_aug_covs.detach() + 0.01 * cov_y
                ema_cross_covs = 0.99 * self.ema_cross_covs.detach() + 0.01 * cov_xy
                if epoch > 0:    
                    u1, s1, _ = torch.svd(ema_covs)
                    c1_inv_sqrt = u1 @ torch.diag(1.0 / torch.sqrt(s1)) @ u1.T
                    u2, s2, _ = torch.svd(ema_aug_covs)
                    c2_inv_sqrt = u2 @ torch.diag(1.0 / torch.sqrt(s2)) @ u2.T
                    #L1 = torch.linalg.cholesky(self.ema_covs)
                    #L1_inv = torch.inverse(L1)
                    #c1_inv_sqrt = L1_inv.T @ L1_inv
                    #L2 = torch.linalg.cholesky(self.ema_aug_covs)
                    #L2_inv = torch.inverse(L2)
                    #c2_inv_sqrt = L2_inv.T @ L2_inv
                    t = c1_inv_sqrt @ ema_cross_covs @ c2_inv_sqrt
                    #loss -= 0.001 * torch.sum(torch.svd(t)[1])
                '''

                if self._cur_task > 0:
                    protos = []
                    proto_covs = []
                    proto_targets = []
                    merged_targets = torch.tensor(self.mapping).cuda()[targets.int()]
                    for task_id in range(self._cur_task):
                        #protos.append(self.mixed_prototypes[task_id, task_id, self.mixed_cls[task_id]].reshape(-1, 768))
                        #proto_targets.append(torch.tensor(self.mixed_cls[task_id]))
                        protos.append(self.mixed_prototypes[task_id, :int(self._cur_task), self.mixed_cls[task_id]].reshape(-1, 768))
                        proto_covs.append(self.mixed_covs[task_id, :int(self._cur_task)].reshape(-1, 1, 768, 768).repeat(1, len(self.mixed_cls[task_id]), 1, 1).reshape(-1, 768, 768))
                        proto_targets.append(torch.tensor(self.mixed_cls[task_id]).repeat(int(self._cur_task)))
                    protos = torch.cat(protos, dim=0).cuda()
                    proto_covs = torch.cat(proto_covs, dim=0).cuda()
                    proto_targets = torch.cat(proto_targets, dim=0).cuda()
                    loss += 10.0 * cd_loss(features, protos, merged_targets, proto_targets, proto_covs)

                    #'''
                    alpha = 0.99
                    sum_features = torch.zeros_like(self.ema_prototypes).cuda()
                    counts = torch.zeros(self.inc[self._cur_task], 1).cuda()
                    sum_features.index_add_(0, aux_targets, features)
                    counts.index_add_(0, aux_targets, torch.ones_like(aux_targets).unsqueeze(1).float().cuda())
                    valid_classes = counts.squeeze(1) > 0
                    current_prototypes = sum_features[valid_classes] / counts[valid_classes]
                    ema_prototypes = alpha * self.ema_prototypes[valid_classes].detach() + (1 - alpha) * current_prototypes
                    center_features = features - features.mean(0)
                    current_covs = center_features.T @ center_features / features.shape[0]
                    ema_covs = alpha * self.ema_covs.detach() + (1 - alpha) * current_covs
                    with torch.no_grad():
                        self.ema_prototypes[valid_classes] = alpha * self.ema_prototypes[valid_classes] + (1 - alpha) * current_prototypes
                        self.ema_covs = alpha * self.ema_covs + (1 - alpha) * current_covs
                    #loss += 10.0 * cdp_loss(ema_prototypes, protos, torch.tensor(self.mixed_cls[self._cur_task]).cuda()[valid_classes], proto_targets)
                    loss += 10.0 * klcd_loss(ema_prototypes, protos, ema_covs, proto_covs, torch.tensor(self.mixed_cls[self._cur_task]).cuda()[valid_classes], proto_targets)
                    #'''

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)

                correct += preds.eq(aux_targets.expand_as(preds)).cpu().sum()
                total += len(aux_targets)

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model.forward(inputs, test=True)["logits"]
            predicts = torch.max(outputs, dim=1)[1]          
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)

    def _eval_cnn(self, loader):
        calc_task_acc = False
        
        if calc_task_acc:
            task_correct, task_acc, total = 0, 0, 0
            
        self._network.eval()
        y_pred, y_true = [], []
        task_ids = []
        features = []
        for _, (_, inputs, _, targets_o) in enumerate(loader):
            inputs = inputs.to(self._device)

            with torch.no_grad():
                out = self._network.forward(inputs, test=True)
                outputs = out["logits"]
            
            ids = torch.zeros_like(targets_o)
            ids[(30 <= targets_o) & (targets_o <= 74)] = 1
            ids[(75 <= targets_o) & (targets_o <= 109)] = 2
            ids[(110 <= targets_o) & (targets_o <= 130)] = 3
            task_ids.append(ids.cpu().numpy())

            targets = torch.tensor(self.mapping)[targets_o.int()]

            predicts = torch.topk(
                outputs, k=self.topk, dim=1, largest=True, sorted=True
            )[
                1
            ]  # [bs, topk]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())
            features.append(out["features"].cpu().numpy())

            # calculate the accuracy by using task_id
            if calc_task_acc:
                #task_ids = (targets - self.init_cls) // self.inc + 1
                task_ids = targets_o.clone()
                task_ids[targets_o < 30] = 0
                task_ids[(targets_o >= 30) & (targets_o < 75)] = 1
                task_ids[(targets_o >= 75) & (targets_o < 110)] = 2
                task_ids[targets_o >= 110] = 3
                task_logits = torch.zeros(out["logits"].shape).to(self._device)
                for i, task_id in enumerate(task_ids):
                    #if task_id == 0:
                    #    start_cls = 0
                    #    end_cls = self.init_cls
                    #else:
                    #    start_cls = self.init_cls + (task_id-1)*self.inc
                    #    end_cls = self.init_cls + task_id*self.inc
                    task_logits[i, self.mixed_cls[task_id]] += out["logits"][i, self.mixed_cls[task_id]]
                # calculate the accuracy of task_id
                #pred_task_ids = (torch.max(outputs, dim=1)[1] - self.init_cls) // self.inc + 1
                pred_task_ids = torch.max(torch.max(out["logits_o"].reshape(self._cur_task+1, -1), dim=1)[1])[1]
                #pred_task_ids[pred_task_ids < 30] = 0
                #pred_task_ids[(pred_task_ids >= 30) & (pred_task_ids < 75)] = 1
                #pred_task_ids[(pred_task_ids >= 75) & (pred_task_ids < 110)] = 2
                #pred_task_ids[pred_task_ids >= 110] = 3
                task_correct += (pred_task_ids.cpu() == task_ids).sum()
                
                pred_task_y = torch.max(task_logits, dim=1)[1]
                task_acc += (pred_task_y.cpu() == targets_o).sum()
                total += len(targets)

        if calc_task_acc:
            logging.info("Task correct: {}".format(tensor2numpy(task_correct) * 100 / total))
            logging.info("Task acc: {}".format(tensor2numpy(task_acc) * 100 / total))
        
        #np.save('./visualization/domain_preds.npy', np.concatenate(y_pred))
        #np.save('./visualization/domain_targets.npy', np.concatenate(y_true))
        #np.save('./visualization/domain_feats.npy', np.concatenate(features))
        #np.save('./domain_protos_{}_nocon_lo.npy'.format(self._cur_task), self._network.fc.weight.data.cpu().numpy())
        #np.save('./visualization/domain_feats_{}.npy'.format(self._cur_task), np.concatenate(features))

        return np.concatenate(y_pred), np.concatenate(y_true), np.concatenate(task_ids)  # [N, topk]

    def decov(self, h):
        C = torch.cov(h)
        C_diag = torch.diag(C, 0)
        return 0.5 * (torch.norm(C, 'fro')**2 - torch.norm(C_diag, 2)**2)

    def update_DualGPM (self, mat_list, task_id):
        threshold = (1.0 - 0.95) * self._cur_task / 4 + 0.95
        print ('Threshold: ', threshold)
        if len(self.feature_list[task_id]) == 0:
            # After First Task
            for i in range(len(mat_list)):
                activation = mat_list[i]
                U,S,Vh = np.linalg.svd(activation, full_matrices=False)
                # criteria (Eq-5)
                sval_total = (S**2).sum()
                sval_ratio = (S**2)/sval_total
                r = np.sum(np.cumsum(sval_ratio)<threshold) #+1
                if r < (activation.shape[0]/2):
                    self.feature_list[task_id].append(U[:,0:max(r,1)])
                    self.project_type[task_id].append('remove')
                else:
                    self.feature_list[task_id].append(U[:,0:max(r,1)])
                    self.project_type[task_id].append('retain')
        else:
            for i in range(len(mat_list)):
                if self.project_type[task_id][i] == 'remove':
                    activation = mat_list[i]
                    U1,S1,Vh1=np.linalg.svd(activation, full_matrices=False)
                    sval_total = (S1**2).sum()
                    # Projected Representation (Eq-8)
                    act_hat = activation - np.dot(np.dot(self.feature_list[task_id][i],self.feature_list[task_id][i].transpose()),activation)
                    U,S,Vh = np.linalg.svd(act_hat, full_matrices=False)
                    # criteria (Eq-9)
                    sval_hat = (S**2).sum()
                    sval_ratio = (S**2)/sval_total
                    accumulated_sval = (sval_total-sval_hat)/sval_total

                    r = 0
                    for ii in range (sval_ratio.shape[0]):
                        if accumulated_sval < threshold:
                            accumulated_sval += sval_ratio[ii]
                            r += 1
                        else:
                            break
                    if r == 0:
                        print ('Skip Updating DualGPM for layer: {}'.format(i+1))
                        continue
                    # update GPM
                    Ui=np.hstack((self.feature_list[task_id][i],U[:,0:r]))
                    if Ui.shape[1] > Ui.shape[0] :
                        self.feature_list[task_id][i]=Ui[:,0:Ui.shape[0]]
                    else:
                        self.feature_list[task_id][i]=Ui
                else:
                    assert self.project_type[task_id][i] == 'retain'
                    activation = mat_list[i]
                    U1,S1,Vh1=np.linalg.svd(activation, full_matrices=False)
                    sval_total = (S1**2).sum()
                    # Projected Representation (Eq-8)
                    act_hat = np.dot(np.dot(self.feature_list[task_id][i],self.feature_list[task_id][i].transpose()),activation)
                    U,S,Vh = np.linalg.svd(act_hat, full_matrices=False)
                    # criteria (Eq-9)
                    sval_hat = (S**2).sum()
                    sval_ratio = (S**2)/sval_total
                    accumulated_sval = sval_hat/sval_total

                    r = 0
                    for ii in range (sval_ratio.shape[0]):
                        if accumulated_sval >= (1-threshold):
                            accumulated_sval -= sval_ratio[ii]
                            r += 1
                        else:
                            break
                    if r == 0:
                        print ('Skip Updating DualGPM for layer: {}'.format(i+1))
                        continue

                    # update GPM by Projected Representation (Eq-8)
                    act_feature = self.feature_list[task_id][i] - np.dot(np.dot(U[:,0:r],U[:,0:r].transpose()),self.feature_list[task_id][i])
                    Ui, Si, Vi = np.linalg.svd(act_feature)
                    self.feature_list[task_id][i]=Ui[:,:self.feature_list[task_id][i].shape[1]-r]

        print('-'*40)
        print('Gradient Constraints Summary')
        print('-'*40)
        for i in range(len(self.feature_list[task_id])):
            if self.project_type[task_id][i]=='remove' and (self.feature_list[task_id][i].shape[1] > (self.feature_list[task_id][i].shape[0]/2)):
                feature = self.feature_list[task_id][i]
                # ipdb.set_trace()
                U, S, V = np.linalg.svd(feature)
                new_feature = U[:,feature.shape[1]:]
                self.feature_list[task_id][i] = new_feature
                self.project_type[task_id][i] = 'retain'
            elif self.project_type[task_id][i]=='retain':
                assert self.feature_list[task_id][i].shape[1] <= (self.feature_list[task_id][i].shape[0]/2)
            print ('Layer {} : {}/{} type {}'.format(i+1,self.feature_list[task_id][i].shape[1], self.feature_list[task_id][i].shape[0], self.project_type[task_id][i]))
        print('-'*40)


class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point.
        # Edge case e.g.:-
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan]
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

class SupConLoss2(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss2, self).__init__()
        self.temperature = temperature

    def forward(self, output1, output2, labels1, labels2, covs=None):
        output1 = F.normalize(output1, p=2, dim=1)
        output2 = F.normalize(output2, p=2, dim=1)

        if covs is None:
            sim_matrix = torch.matmul(output1, output2.T) / self.temperature
            max_sim = sim_matrix.max(dim=1, keepdim=True).values
            sim_matrix = sim_matrix - max_sim
        else:
            cov_inv = torch.linalg.inv(covs + 0.0001 * torch.eye(covs.shape[-1]).cuda().unsqueeze(0))
            delta = output1.unsqueeze(1) - output2.unsqueeze(0)
            tmp = torch.einsum('bcd, cdk, bck->bc', delta, cov_inv, delta)
            dist = torch.sqrt(tmp.clamp(min=0))
            max_dist = dist.max(dim=1, keepdim=True).values
            sim_matrix = dist - max_dist

        label_mask = torch.eq(labels1.unsqueeze(1), labels2.unsqueeze(0))
        
        exp_sim = torch.exp(sim_matrix)
        sum_pos = (exp_sim * label_mask).sum(dim=1, keepdim=True)
        sum_all = exp_sim.sum(dim=1, keepdim=True)
        sum_pos = sum_pos + 1e-8

        loss = -torch.log(sum_pos / sum_all)
        
        return loss.mean()

class KLSupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(KLSupConLoss, self).__init__()
        self.temperature = temperature

    def kl_divergence(self, mu1, mu2, cov1, cov2, eps=1e-3):
        dim = cov1.shape[0]

        cov1_reg = cov1 + eps * torch.eye(dim).cuda()
        inv_cov1 = torch.inverse(cov1_reg)
        logdet_cov1 = torch.logdet(cov1_reg)

        I = torch.eye(dim).cuda().unsqueeze(0)
        cov2_reg = cov2 + eps * I
        inv_cov2 = torch.inverse(cov2_reg)
        logdet_cov2 = torch.logdet(cov2_reg)
        
        tr_term = torch.einsum('bij, ji->b', inv_cov2, cov1_reg)
        tr_term = tr_term.unsqueeze(0)

        diff = mu2.unsqueeze(0) - mu1.unsqueeze(1)
        mahalanobis = torch.einsum('nbd, bde, nbe->nb', diff, inv_cov2, diff)

        logdet_term = logdet_cov2.unsqueeze(0) - logdet_cov1

        kl = 0.5 * (tr_term + mahalanobis - dim + logdet_term)
        return kl

    def forward(self, mu1, mu2, cov1, cov2, label1, label2):
        valid_mask = torch.isin(label2, torch.unique(label1))
        valid_label2 = label2[valid_mask]

        kl_matrix = self.kl_divergence(mu1, mu2[valid_mask], cov1, cov2[valid_mask])
        
        similarity = torch.exp(-kl_matrix / self.temperature)

        total_loss = 0.0
        valid_count = 0
        for i in range(mu1.size(0)):
            label_i = label1[i]
            pos_mask = (valid_label2 == label_i)
            neg_mask = ~pos_mask

            pos_sim = similarity[i][pos_mask]
            neg_sim = similarity[i][neg_mask]

            pos_sum = pos_sim.sum()
            neg_sum = neg_sim.sum()
            loss_i = -torch.log(pos_sum + neg_sum + 1e-8)

            total_loss += loss_i
            valid_count += 1

        return total_loss / valid_count

def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
