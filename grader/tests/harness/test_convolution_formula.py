import pytest
from kbv.convolution_formula import require_direct_forward
from kbv.config import ConfigError


def test_direct_convolution_accepted():
    require_direct_forward('def forward(self, x):\n return self.conv(x)\n','conv')


@pytest.mark.parametrize('body',[
    'return self.conv(x) + 1', 'return self.conv(x + 1)',
    'return self.conv(x, bias=None)', 'return self.other(x)',
    'y = self.conv(x)\n return y', 'return self.conv(self.conv(x))',
    'return x', 'return self.conv()',
])
def test_composed_or_changed_formula_rejected(body):
    with pytest.raises(ConfigError):
        require_direct_forward('def forward(self, x):\n '+body+'\n','conv')
