"""Signed-zero controls for the independent double formula diagnostic."""
from pathlib import Path
import numpy as np
import pytest
from kbv import adapters as A
from kbv.convolution_formula import zero_seeded_convolution64


@pytest.mark.parametrize('native',[False,True])
def test_zero_seed_is_explicit_and_native_bias_seed_is_preserved(tmp_path,native):
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    kind='Conv2d' if native else 'Conv3d'
    channels=2 if native else 1
    groups=channels
    (tmp_path/'provenance').mkdir()
    (tmp_path/'provenance/reference.py').write_text(f'''
import torch
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=torch.nn.{kind}({channels},{channels},1,groups={groups},bias={native})
    def forward(self,x):
        return self.conv(x)
''',encoding='utf-8')
    shape=(1,channels,1,2) if native else (1,channels,1,1,2)
    weights=(channels,1,1,1) if native else (channels,1,1,1,1)
    state={'conv.weight':np.ones(weights,np.float64)}
    if native:
        state['conv.bias']=np.full(channels,-0.,np.float64)
    case=A.Case('zero-seed',[np.full(shape,-0.,np.float64)],state=state)
    (got,)=zero_seeded_convolution64(tmp_path,case)
    assert np.equal(got,0).all()
    # A blanket +0 normalization would fail the native depthwise control.
    assert np.equal(np.signbit(got),native).all()
