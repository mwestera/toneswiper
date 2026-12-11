import pytest

from toneswiper import todi


@pytest.mark.parametrize('symbols, label', [
    ('H', 'H*'), ('L', 'L*'), ('HL', 'H*L'), ('LH', 'L*H'),
    ('HL>', 'H*L L%'), ('LH>', 'L*H H%'), ('H>', 'H%'), ('L>', 'L%'), ('>', '%'),
    ('<H', '%H'), ('<L', '%L'), ('<HL', '%HL'),
    ('LHL', 'L*HL'), ('HLL', 'L*HL'), ('HLH', 'H*LH'), ('LHH', 'H*LH'),
    ('H\\', 'H*!H'),
    ('HLH>', 'H*L H%'), ('LHH>', 'H*L H%'),
    ('>H', 'H%'),  # order of boundary and tone keys doesn't matter
])
def test_labels(symbols, label):
    assert todi.transcribe(list(symbols)) == label


@pytest.mark.parametrize('symbols, label', [
    ('!H', '!H*'), ('H!', '!H*'), ('!HL', '!H*L'), ('!LHL', 'L*!HL'), ('!LHL>', 'L*!HL L%'), ('!HLH>', '!H*L H%'),
    ('!L', 'L*'),
    ('?H', 'H*?'), ('!?HL', '!H*L?'),
])
def test_modifiers(symbols, label):
    assert todi.transcribe(list(symbols)) == label


@pytest.mark.parametrize('symbols', ['', 'HHHH', '<>', '!', '?', 'L\\'])
def test_invalid(symbols):
    with pytest.raises(ValueError):
        todi.transcribe(list(symbols))


def test_key_symbols_are_known():
    assert set(todi.KEY_SYMBOLS.values()) == set('HL<>\\!?')
    assert todi.MODIFIER_SYMBOLS <= set(todi.KEY_SYMBOLS.values())
