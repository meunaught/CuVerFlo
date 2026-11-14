"""Explicit CUDA double formula diagnostic for a zero-seeded contraction.

The unchanged float32 Model forward remains the fidelity oracle. This diagnostic
extends the declared arithmetic formula to double, rather than adopting a double
backend's different accumulator initialization. No zero-sign comparison is waived.
"""
import ast
import inspect
import textwrap
from .config import ConfigError


def require_direct_forward(source, module_name):
    tree=ast.parse(textwrap.dedent(source))
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise ConfigError('formula requires a single direct forward')
    fn=tree.body[0];body=list(fn.body)
    if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
        body.pop(0)
    call=body[0].value if len(body)==1 and isinstance(body[0],ast.Return) else None
    if not isinstance(call,ast.Call) or len(fn.args.args)!=2 or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
        raise ConfigError('formula requires one direct convolution call')
    if (ast.unparse(call.func)!='self.'+module_name or len(call.args)!=1 or call.keywords
            or not isinstance(call.args[0],ast.Name) or call.args[0].id!=fn.args.args[1].arg):
        raise ConfigError('formula rejects a composed or altered convolution forward')


def zero_seeded_convolution64(entry_dir,case):
    import numpy as np
    from . import adapters as A
    from .framework_memory import case_math_settings
    torch=A.require_cuda()
    if len(case.inputs)!=1 or case.inputs[0].dtype!=np.float64:
        raise ConfigError('zero-seeded formula requires one promoted double input')
    with case_math_settings(torch,case.cudnn_tf32,getattr(case,'cudnn_deterministic',False)),torch.no_grad():
        model,args=A._cuda_model_inputs(torch,entry_dir,case)
        kinds=(torch.nn.Conv1d,torch.nn.Conv2d,torch.nn.Conv3d,
               torch.nn.ConvTranspose1d,torch.nn.ConvTranspose2d,torch.nn.ConvTranspose3d)
        convs=[(name,m) for name,m in model.named_modules() if name and isinstance(m,kinds)]
        if len(convs)!=1:
            raise ConfigError('formula requires exactly one convolution module')
        name,conv=convs[0]
        require_direct_forward(inspect.getsource(type(model).forward),name)
        if conv.padding_mode!='zeros':
            raise ConfigError('formula requires zero padding')
        native=(isinstance(conv,(torch.nn.Conv2d,torch.nn.Conv3d)) and conv.in_channels>1
                and conv.groups==conv.in_channels and args[0].numel()<2147483647
                and conv.weight.numel()<2147483647)
        # The native depthwise graph has its own accumulator/bias association;
        # preserve the existing double forward diagnostic for that graph.
        if native:
            out=model(*args)
        else:
            x=args[0];weight=conv.weight
            if case.cudnn_tf32:
                x=A.tf32_operand_cuda64(torch,x)
                weight=A.tf32_operand_cuda64(torch,weight)
            rank=x.ndim-2
            functional=torch.nn.functional
            if isinstance(conv,(torch.nn.ConvTranspose1d,torch.nn.ConvTranspose2d,torch.nn.ConvTranspose3d)):
                op=getattr(functional,f'conv_transpose{rank}d')
                contraction=op(x,weight,None,conv.stride,conv.padding,conv.output_padding,conv.groups,conv.dilation)
            else:
                op=getattr(functional,f'conv{rank}d')
                contraction=op(x,weight,None,conv.stride,conv.padding,conv.dilation,conv.groups)
            out=torch.zeros_like(contraction)+contraction
            if conv.bias is not None:
                out=out+conv.bias.reshape(1,-1,*([1]*rank))
        return [out.detach().cpu().contiguous().numpy()]
