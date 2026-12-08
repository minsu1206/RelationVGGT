# Copyright (C) 2025-present Naver Corporation. All rights reserved.
import torch
from pathlib import Path
import torch.distributed as dist

def _move_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_cpu(v) for v in obj)
    return obj

def save_model(args, epoch, model: torch.nn.Module, optimizer, loss_scaler, fname=None, scheduler=None):
    output_dir = Path(args.output_dir)
    if fname is None:
        fname = str(epoch)
    checkpoint_path = output_dir / ('checkpoint-%s.pth' % fname)
    optim_state_dict = optimizer.state_dict()
    to_save = {
        'weights': _move_to_cpu(model.state_dict()),
        'optimizer': _move_to_cpu(optim_state_dict),
        'scaler': _move_to_cpu(loss_scaler.state_dict()),
        'args': args,
        'epoch': epoch,
    }
    if scheduler is not None:
        to_save['scheduler'] = _move_to_cpu(scheduler.state_dict())
    print(f'>> Saving model to {checkpoint_path} ...')
    save_on_master(to_save, checkpoint_path)

def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True

def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()

def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()

def is_main_process():
    return get_rank() == 0

def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)

def load_model(args, chkpt_path, model: torch.nn.Module, optimizer, loss_scaler, scheduler=None):
    # Do not reset start_epoch here when chkpt_path is None: train_custom_mv.py may have
    # already set it from args.chkpt (pretrained weights only, no optimizer state).
    if chkpt_path is not None:
        checkpoint = torch.load(chkpt_path, map_location='cpu', weights_only=False)

        print("Resume checkpoint %s" % chkpt_path)
        model.load_state_dict(checkpoint['weights'], strict=False)
        args.start_epoch = checkpoint['epoch'] + 1
        optim_state_dict = checkpoint['optimizer']
        optimizer.load_state_dict(optim_state_dict)
        if 'scaler' in checkpoint:
            loss_scaler.load_state_dict(checkpoint['scaler'])
        else:
            print("")
        if scheduler is not None and 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        print("With optim & sched! start_epoch={:d}".format(args.start_epoch), end='')
    elif not hasattr(args, 'start_epoch'):
        args.start_epoch = 0


def save_final_model(args, epoch, model: torch.nn.Module):
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / 'checkpoint-final.pth'

    to_save = {
        'args': args,
        'weights': model.state_dict(),
        'epoch': epoch
    }
    print(f'>> Saving model to {checkpoint_path} ...')
    save_on_master(to_save, checkpoint_path)
