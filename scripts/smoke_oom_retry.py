"""Exercise real Gemma DDP training with one rank's injected OOM and recovery."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
import run_gradmemgpt_on_squad_ext as runner

instances=[]
class InjectedTrainer(runner.PassageTrainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.injected=False
        instances.append(self)
    def compute_loss(self,model,inputs,**kwargs):
        n=inputs['input_ids']['context_input_ids'].shape[0]
        if self._oom_stepper is not None and not self.injected and n==8 and self.accelerator.process_index==0:
            self.injected=True
            print('INJECTED_ONE_RANK_OOM_FOR_SMOKE',flush=True)
            raise torch.OutOfMemoryError('Injected smoke OOM on rank zero')
        return super().compute_loss(model,inputs,**kwargs)
runner.PassageTrainer=InjectedTrainer
runner.main()
trainer=instances[-1]
assert trainer.state.global_step==2
assert trainer._oom_stepper.retry_count>=1
model=trainer.accelerator.unwrap_model(trainer.model_wrapped)
values=torch.stack([p.detach().float().sum() for p in model.parameters() if p.requires_grad])
if dist.is_initialized():
    other=[torch.empty_like(values) for _ in range(dist.get_world_size())]
    dist.all_gather(other,values)
    for value in other:torch.testing.assert_close(values,value)
print('ADAPTIVE_OOM_DDP_SMOKE_OK',trainer.accelerator.process_index,flush=True)
