import numpy
import json
from pathlib import Path
import torch
from project_paths import PROJECT_ROOT
from utils.run_metadata import collect_runtime, model_info, sha256_file, write_metadata
from torch.utils.data import DataLoader
from tqdm import tqdm


from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj
from utils.visualiser import Visualiser
from utils.error_logger import ErrorLogger

from models import get_model
from native_run import claim_training_config
from utils.readonly_evaluation import readonly_evaluation

def train(arguments):

    # Parse input arguments
    json_filename = arguments.config
    network_debug = arguments.debug

    # 新建原生3D分割实验时，将真实生效的配置和保存目录绑定；诊断入口保持原始行为。
    if not network_debug:
        json_filename = str(claim_training_config(json_filename))
        print('[INFO] effective config:', json_filename, flush=True)
        print('[STARTUP_CONFIG]', Path(json_filename).read_text(encoding='utf-8'), flush=True)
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

    # Training Function
    model.set_scheduler(train_opts)
    # 仅对本分支已预留的原生 fresh run 补足运行元数据，不改历史 resume/其他入口。
    effective_path = Path(json_filename).resolve()
    if effective_path.name == 'config.json' and (effective_path.parent / 'preflight.json').is_file():
        write_metadata(effective_path.parent / 'run_metadata.json', {
            'stage':'native_train', 'effective_config':json.loads(effective_path.read_text(encoding='utf-8')),
            'config_sha256':sha256_file(effective_path), 'data_path':str(ds_path),
            'model':model_info(model.net), 'train_samples':len(train_dataset),
            'validation_samples':len(valid_dataset), 'train_batches':len(train_loader),
            'validation_batches':len(valid_loader), 'num_workers':train_loader.num_workers,
            'runtime':collect_runtime(PROJECT_ROOT,torch)
        },'RUN_METADATA')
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

        with readonly_evaluation(model.net):
            # 只读取独立验证集，测试集不得在训练循环内参与评价或模型选择。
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

        # Save the model parameters
        if epoch % train_opts.save_epoch_freq == 0:
            model.save(epoch)

        # Update the model learning rate
        model.update_learning_rate()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CNN Seg Training Function')

    parser.add_argument('-c', '--config',  help='training config file', required=True)
    parser.add_argument('-d', '--debug',   help='returns number of parameters and bp/fp runtime', action='store_true')
    args = parser.parse_args()

    train(args)
