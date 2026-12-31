"""PyTorch port of ``train/BiteNet_mh_DX.py``: future diagnosis prediction."""

import numpy as np
import torch

from dataset.dataset_full import VisitDataset
from BiteNet.model_mh import BiteNet as Model
from train import trainer
from utils import configs
from utils.evaluation import ConceptEvaluation as CodeEval, \
    EvaluationTemplate as Evaluation
from utils.record_log import RecordLog


def train(cfg, log):

    data_set = VisitDataset(cfg)
    data_set.prepare_data(cfg.visit_threshold)
    data_set.build_dictionary()
    data_set.load_data()
    code_eval = CodeEval(data_set, log, cfg)
    print(data_set.train_context_codes.shape)
    print(data_set.train_intervals.shape)
    print(data_set.train_labels_1.shape)

    model = Model.from_dataset(data_set, cfg).to(cfg.device)
    loss_fn = trainer.build_loss(cfg.predict_type)
    optimizer = trainer.build_optimizer(model, cfg.predict_type)

    device = cfg.device
    train_data = trainer.make_loader(data_set.train_context_codes, data_set.train_intervals,
                                     data_set.train_labels_1, cfg.predict_type,
                                     cfg.train_batch_size, shuffle=True, device=device)
    dev_data = trainer.make_loader(data_set.dev_context_codes, data_set.dev_intervals,
                                   data_set.dev_labels_1, cfg.predict_type,
                                   cfg.train_batch_size, shuffle=False, device=device)
    trainer.fit(model, train_data, dev_data, cfg.predict_type, loss_fn, optimizer, cfg, log)

    test_data = trainer.make_loader(data_set.test_context_codes, data_set.test_intervals,
                                    data_set.test_labels_1, cfg.predict_type,
                                    cfg.eval_batch_size, shuffle=False, device=device)
    metrics = trainer.evaluate(model, test_data, cfg.predict_type, loss_fn)
    log_str = 'Single fold accuracy is {}'.format(metrics[1])
    log.add(log_str)

    trues = data_set.test_labels_1
    predicts = trainer.predict_proba(model, test_data, cfg)
    np.save(cfg.model_dir + '/dx_true_labels', data_set.test_labels_1)
    np.save(cfg.model_dir + '/dx_predict_labels', predicts)

    import heapq
    import operator
    preVecs = []
    trueVecs = []
    for i in range(predicts.shape[0]):
        preVec = [rk[0] for rk in heapq.nlargest(30, enumerate(predicts[i]), key=operator.itemgetter(1))]
        preVecs.append(preVec)
        trueVec = [rk[0] for rk in
                   heapq.nlargest(np.count_nonzero(trues[i]), enumerate(trues[i]), key=operator.itemgetter(1))]
        trueVecs.append(trueVec)
    recalls = Evaluation.recall_top(trueVecs, preVecs)
    log.add(recalls)

    log.done()

    embedding_weights = model.embedding.shared_weights
    embedding_values = embedding_weights.detach().cpu().numpy()

    icd__nmi = code_eval.get_clustering_nmi(embedding_values, 'ICD')
    log.add('ICD, NMI Score: ' + str(icd__nmi))
    ccs__nmi = code_eval.get_clustering_nmi(embedding_values, 'CCS')
    log.add('CCS, NMI Score: ' + str(ccs__nmi))

    for k in [1, 5, 10]:
        icd__nns = code_eval.get_nns_p_at_top_k(embedding_values, 'ICD', k)
        log.add('ICD, nns Score: ' + str(icd__nns))
        ccs__nns = code_eval.get_nns_p_at_top_k(embedding_values, 'CCS', k)
        log.add('CCS, nns Score: ' + str(ccs__nns))


def test(cfg, log):
    pass


def main(cfg, log):
    if cfg.train:
        train(cfg, log)
    else:
        test(cfg, log)


def output_model_params(cfg, log):
    log.add()
    log.add('==>model_title: ' + cfg.log_name)
    log.add()
    for key, value in cfg.args.__dict__.items():
        if key not in ['test', 'shuffle']:
            log.add('%s: %s' % (key, value))


if __name__ == '__main__':
    cfg = configs.cfg
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    log = RecordLog(cfg)
    main(cfg, log)
