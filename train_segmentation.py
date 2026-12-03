import numpy
from torch.utils.data import DataLoader
from tqdm import tqdm


from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj
from utils.visualiser import Visualiser
from utils.error_logger import ErrorLogger

from models import get_model
from native_run import claim_training_config
from utils.topn_selection import TopN
from utils.native_volume_evaluation import evaluate_native, save_weights
from utils.readonly_evaluation import readonly_evaluation

def train(arguments):

    # Parse input arguments
    json_filename = arguments.config
    network_debug = arguments.debug

    # 新建原生3D分割实验时，将真实生效的配置和保存目录绑定；诊断入口保持原始行为。
    if not network_debug:
        json_filename = str(claim_training_config(json_filename))
        print('[INFO] effective config:', json_filename, flush=True)
    # Load options
    json_opts = json_file_to_pyobj(json_filename)
    train_opts = json_opts.training

    # Architecture type
    arch_type = train_opts.arch_type

    # Setup Dataset and Augmentation
    ds_class = get_dataset(arch_type)
    ds_path  = get_dataset_path(arch_type, json_opts.data_path)
    ds_transform = get_dataset_transformation(arch_type, opts=json_opts.augmentation)

    # Setup the NN Model
    model = get_model(json_opts.model)
    if network_debug:
        print('# of pars: ', model.get_number_parameters())
        print('fp time: {0:.3f} sec\tbp time: {1:.3f} sec per sample'.format(*model.get_fp_bp_time()))
        exit()

    # Setup Data Loader
    train_dataset = ds_class(ds_path, split='train',      transform=ds_transform['train'], preload_data=train_opts.preloadData)
    valid_dataset = ds_class(ds_path, split='validation', transform=ds_transform['valid'], preload_data=train_opts.preloadData)
    train_loader = DataLoader(dataset=train_dataset, num_workers=16, batch_size=train_opts.batchSize, shuffle=True)
    valid_loader = DataLoader(dataset=valid_dataset, num_workers=16, batch_size=train_opts.batchSize, shuffle=False)

    # Visualisation Parameters
    visualizer = Visualiser(json_opts.visualisation, save_dir=model.save_dir)
    error_logger = ErrorLogger()

    # TopN 排名只读取独立 validation 病例；原生 test 仅在入榜后完整评价，绝不反馈给优化器或 scheduler。
    topn = TopN(model.save_dir, train_opts.topn_enabled, train_opts.topn_size, train_opts.topn_dice_threshold)
    aug = getattr(json_opts.augmentation, arch_type)
    def evaluate(split, full=False):
        return evaluate_native(model.net, ds_path, split, aug.patch_size, aug.scale_size,
                               json_opts.model.output_nc, full=full)

    # Training Function
    model.set_scheduler(train_opts)
    for epoch in range(model.which_epoch, train_opts.n_epochs):
        print('(epoch: %d, total # iters: %d)' % (epoch, len(train_loader)))

        # Training Iterations
        for epoch_iter, (images, labels) in tqdm(enumerate(train_loader, 1), total=len(train_loader)):
            # Make a training update
            model.set_input(images, labels)
            model.optimize_parameters()
            #model.optimize_parameters_accumulate_grd(epoch_iter)

            # Error visualisation
            errors = model.get_current_errors()
            error_logger.update(errors, split='train')

        # 保留作者原生验证损失与可视化，同时用只读防护确保参数和 BN 状态不变。
        with readonly_evaluation(model.net):
            # 本段历史验证只读独立 validation；后续 TopN 入榜后允许只读 test，test 不参与排名。
            for loader, split in [(valid_loader, 'validation')]:
                for epoch_iter, (images, labels) in tqdm(enumerate(loader, 1), total=len(loader)):
                    # Make a forward pass with the model
                    model.set_input(images, labels)
                    model.validate()
                    # Error visualisation
                    errors = model.get_current_errors()
                    stats = model.get_segmentation_stats()
                    error_logger.update({**errors, **stats}, split=split)
                    # Visualise predictions
                    visuals = model.get_current_visuals()
                    visualizer.display_current_results(visuals, epoch=epoch, save_result=False)

        # Update the plots
        for split in ['train', 'validation']:
            visualizer.plot_current_errors(epoch, error_logger.get_errors(split), split_name=split)
            visualizer.print_current_errors(epoch, error_logger.get_errors(split), split_name=split)
        error_logger.reset()

        # 每轮只在完整 validation 上计算 Dice；若达门槛且入榜，才完整评价 test。
        rank = evaluate('validation')['mean_dice']
        print('[TOPN RANK] epoch=', epoch + 1, 'validation_dice=', rank, flush=True)
        topn.observe(epoch + 1, rank, lambda: evaluate('test', full=True),
                     lambda path: save_weights(model.net, path))
        # 不再额外保存周期 pth：启用时仅保留动态前 N，关闭时只保存 best.pth。

        # Update the model learning rate
        model.update_learning_rate()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CNN Seg Training Function')

    parser.add_argument('-c', '--config',  help='training config file', required=True)
    parser.add_argument('-d', '--debug',   help='returns number of parameters and bp/fp runtime', action='store_true')
    args = parser.parse_args()

    train(args)
